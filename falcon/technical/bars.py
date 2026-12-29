"""Loads candles and decides whether they can be trusted.

`MarketData.candles` has no status of its own, so age, gaps and duplicates are checked here.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np

from falcon.contracts import Candle, DataStatus, MarketData, Provenance, Timeframe
from falcon.core.clock import IST, SESSION_CLOSE, SESSION_OPEN, bar_close
from falcon.technical.indicators import Array


def bar_starts(day: date, timeframe: Timeframe) -> list[datetime]:
    first = datetime.combine(day, SESSION_OPEN, IST)
    return [first + timedelta(minutes=m) for m in range(0, 375, timeframe.minutes)]


@dataclass(frozen=True)
class Bars:
    timeframe: Timeframe
    start: tuple[datetime, ...]
    open: Array
    high: Array
    low: Array
    close: Array
    volume: Array

    @classmethod
    def of(cls, timeframe: Timeframe, candles: Sequence[Candle]) -> Bars:
        columns = (
            np.array([getattr(c, name) for c in candles], dtype=float)
            for name in ("open", "high", "low", "close", "volume")
        )
        return cls(timeframe, tuple(c.start.astimezone(IST) for c in candles), *columns)

    def __len__(self) -> int:
        return len(self.start)

    @property
    def end(self) -> datetime:
        return bar_close(self.start[-1], self.timeframe)

    @property
    def last_session(self) -> date:
        return self.start[-1].date()

    def sessions(self) -> list[date]:
        return sorted({s.date() for s in self.start})

    def take(self, keep: Sequence[int] | slice) -> Bars:
        index = np.arange(len(self))[keep]
        return Bars(
            self.timeframe, tuple(self.start[i] for i in index), self.open[index],
            self.high[index], self.low[index], self.close[index], self.volume[index],
        )  # fmt: skip

    def between(self, first: date, last: date) -> Bars:
        return self.take([i for i, s in enumerate(self.start) if first <= s.date() <= last])


@dataclass(frozen=True)
class Loaded:
    """`bars` is None unless `status` is VALID."""

    timeframe: Timeframe
    bars: Bars | None
    status: DataStatus
    warnings: tuple[str, ...] = ()
    quality: float = 0.0

    def provenance(self, as_of: datetime) -> Provenance:
        assert self.bars is not None
        # Candles do not say when they were received, only that it was by as_of.
        return Provenance(
            source=f"candles:{self.timeframe}", data_ts=self.bars.end, received_ts=as_of,
            status=self.status, quality=self.quality,
        )  # fmt: skip


def _expected_start(
    timeframe: Timeframe, as_of: datetime, grace: timedelta, previous_session: date | None
) -> datetime | None:
    """The newest bar that should exist by now, or None if that needs a holiday calendar."""
    today = as_of.astimezone(IST).date()
    if today.weekday() < 5:
        due = [s for s in bar_starts(today, timeframe) if bar_close(s, timeframe) <= as_of - grace]
        if due:
            return due[-1]
    return bar_starts(previous_session, timeframe)[-1] if previous_session else None


def load(
    data: MarketData,
    key: str,
    timeframe: Timeframe,
    as_of: datetime,
    limit: int,
    *,
    min_bars: int = 1,
    grace_minutes: int = 10,
    max_closed_days: int = 5,
    previous_session: date | None = None,
) -> Loaded:
    """`previous_session` is the last trading day before today, as seen in a finer timeframe.

    It is what tells a holiday apart from a missing day.
    """

    def refuse(status: DataStatus, message: str) -> Loaded:
        return Loaded(timeframe, None, status, (f"{timeframe} candles: {message}",))

    found: dict[datetime, Candle] = {}
    warnings: list[str] = []
    duplicates = outside = 0
    for candle in data.candles(key, timeframe, as_of, limit):
        local = candle.start.astimezone(IST)
        in_session = SESSION_OPEN <= local.time() < SESSION_CLOSE
        if timeframe is Timeframe.D1:  # Some sources stamp daily bars at midnight.
            local, in_session = bar_starts(local.date(), timeframe)[0], True
        if not in_session or bar_close(local, timeframe) > as_of:
            outside += 1
            continue
        candle = candle.model_copy(update={"start": local})
        if local in found:
            if found[local] != candle:
                return refuse(DataStatus.CONFLICTING, f"two different bars for {local:%d %b %H:%M}")
            duplicates += 1
        found[local] = candle
    if duplicates:
        warnings.append(f"{timeframe} candles: {duplicates} duplicate bars dropped")
    if outside:
        warnings.append(f"{timeframe} candles: {outside} unclosed or out-of-session bars dropped")
    if not found:
        return refuse(DataStatus.UNKNOWN, "none available")

    bars = Bars.of(timeframe, [found[s] for s in sorted(found)])
    expected = _expected_start(timeframe, as_of, timedelta(minutes=grace_minutes), previous_session)
    if expected is not None:
        old = bars.start[-1] < expected
    else:
        old = (as_of.astimezone(IST).date() - bars.last_session).days > max_closed_days
    if old:
        return refuse(DataStatus.STALE, f"the newest bar is from {bars.end:%d %b %H:%M}")
    if len(bars) < min_bars:
        return refuse(DataStatus.UNKNOWN, f"{len(bars)} bars, {min_bars} needed")

    # Completeness is judged on whole sessions after the first, which `limit` may have cut.
    days = bars.sessions()
    due = sum(
        bar_close(s, timeframe) <= bars.end for d in days[1:] for s in bar_starts(d, timeframe)
    )
    have = sum(s.date() != days[0] for s in bars.start)
    quality = min(1.0, have / due) if due else 1.0
    if quality < 1:
        warnings.append(f"{timeframe} candles: {due - have} bars missing inside sessions")
    return Loaded(timeframe, bars, DataStatus.VALID, tuple(warnings), quality)


def num(value: float | None, digits: int = 4) -> float | None:
    """A plain rounded float for metrics, or None when undefined."""
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


def clip(value: float) -> float:
    return max(-1.0, min(1.0, float(value)))
