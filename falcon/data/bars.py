"""Builds 5-minute bars from live trades."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from pydantic import ValidationError

from falcon.contracts import Candle, Timeframe
from falcon.data.quality import Issue, QualityLog
from falcon.data.sessions import FIVE_MINUTES, in_session, slot
from falcon.data.upstox import FEED


@dataclass(frozen=True)
class Trade:
    """The last trade as the feed reports it, with the day's volume so far."""

    price: float
    at: datetime
    day_volume: float
    oi: float | None = None


@dataclass(frozen=True)
class Minute:
    """The feed's own one-minute bar. It catches highs and lows between two messages."""

    start: datetime
    open: float
    high: float
    low: float


@dataclass
class _Bar:
    start: datetime
    open: float
    high: float
    low: float
    close: float
    volume_before: float
    volume: float
    oi: float | None
    whole: bool


class _Instrument:
    def __init__(self, since: datetime) -> None:
        self.since = since
        self.volume: float | None = None
        self.day: date | None = None  # of the newest trade that counted
        self.bar: _Bar | None = None
        self.done: datetime | None = None


class BarBuilder:
    """Only bars that were watched from start to end are returned.

    A bar that was already running when the connection opened is dropped, and so is one that
    the feed's own prices contradict. The gap is filled from the exchange's history instead.
    `dropped` lists those instruments.
    """

    def __init__(self, log: QualityLog, grace_seconds: float) -> None:
        self._log = log
        self._grace = timedelta(seconds=grace_seconds)
        self._state: dict[str, _Instrument] = {}
        self.dropped: set[str] = set()

    def reset(self) -> None:
        """Call when the connection is lost: bars that were running are no longer whole."""
        self._state.clear()

    def add(
        self, key: str, trade: Trade, seen_at: datetime, minutes: Sequence[Minute] = ()
    ) -> Candle | None:
        """Returns the previous bar when this trade starts a new one."""
        state = self._state.get(key)
        if state is None:
            state = self._state[key] = _Instrument(seen_at)
        if trade.at.date() < seen_at.date():
            # The feed repeats the last trade of an earlier day, with that day's volume, until
            # the first one of today. Today's volume starts at zero.
            if state.day != seen_at.date():
                state.volume = 0.0
            return None
        state.day = trade.at.date()
        before = state.volume if state.volume is not None else trade.day_volume
        state.volume = max(before, trade.day_volume)
        if not in_session(key, trade.at):
            return None
        start = slot(trade.at)
        bar = state.bar
        if (bar and start < bar.start) or (state.done and start <= state.done):
            if trade.day_volume > before:
                self._log.add(Issue.LATE_TICK, FEED, key, trade_time=trade.at.isoformat())
            return None
        finished = None
        if bar is None or start > bar.start:
            finished = self._finish(key, state)
            bar = state.bar = _Bar(
                start, trade.price, trade.price, trade.price, trade.price,
                volume_before=before, volume=state.volume, oi=trade.oi,
                whole=state.since <= start,
            )  # fmt: skip
        bar.high = max(bar.high, trade.price)
        bar.low = min(bar.low, trade.price)
        bar.close = trade.price
        bar.volume = state.volume
        bar.oi = trade.oi if trade.oi is not None else bar.oi
        for minute in minutes:
            if bar.start <= minute.start < bar.start + FIVE_MINUTES:
                bar.high = max(bar.high, minute.high)
                bar.low = min(bar.low, minute.low)
                if minute.start == bar.start:
                    self._open(key, bar, minute)
        return finished

    def _open(self, key: str, bar: _Bar, minute: Minute) -> None:
        """The feed sometimes opens a minute at a price outside the minute's own range, mostly
        for futures that hardly trade. The real first price is then not known here."""
        if minute.low <= minute.open <= minute.high:
            bar.open = minute.open
        elif bar.whole:
            bar.whole = False
            self._log.add(
                Issue.INVALID, FEED, key, why="open outside the minute's range",
                start=minute.start.isoformat(), open=minute.open, high=minute.high, low=minute.low,
            )  # fmt: skip

    def flush(self, moment: datetime) -> list[tuple[str, Candle]]:
        """Bars whose time is over, for instruments that have not traded since."""
        out = []
        for key, state in self._state.items():
            if state.bar and state.bar.start + FIVE_MINUTES + self._grace <= moment:
                candle = self._finish(key, state)
                if candle:
                    out.append((key, candle))
        return out

    def _finish(self, key: str, state: _Instrument) -> Candle | None:
        bar, state.bar = state.bar, None
        if bar is None:
            return None
        state.done = bar.start
        if not bar.whole:
            self.dropped.add(key)
            return None
        try:
            return Candle(
                start=bar.start, timeframe=Timeframe.M5, open=bar.open, high=bar.high,
                low=bar.low, close=bar.close, volume=bar.volume - bar.volume_before, oi=bar.oi,
            )  # fmt: skip
        except ValidationError:  # One bad bar must not cost the others theirs.
            self.dropped.add(key)
            self._log.add(Issue.INVALID, FEED, key, why="bad bar", start=bar.start.isoformat())
            return None
