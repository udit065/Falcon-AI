"""Loads candles for the trap checks and decides whether they can be trusted."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from falcon.contracts import Candle, DataStatus, MarketData, Timeframe
from falcon.core.clock import IST, SESSION_CLOSE, SESSION_OPEN, bar_close

MAX_CLOSED_DAYS = 5
"""Longest run of days without trading that is accepted before today's first candle is due."""


def day(candle: Candle) -> date:
    return candle.start.astimezone(IST).date()


def last_market_time(at: datetime) -> datetime:
    """`at` during a session, else the last close. Exchange holidays are not known here, so on
    a holiday the previous session's data reads as stale."""
    local = at.astimezone(IST)
    if local.weekday() < 5 and local.time() >= SESSION_OPEN:
        return min(local, datetime.combine(local.date(), SESSION_CLOSE, IST))
    on = local.date() - timedelta(days=1)
    while on.weekday() >= 5:
        on -= timedelta(days=1)
    return datetime.combine(on, SESSION_CLOSE, IST)


def is_old(data_ts: datetime, as_of: datetime, max_age_minutes: float) -> bool:
    """Counted in market time, so Friday's close is still current on Monday at 09:15."""
    return last_market_time(as_of) - data_ts > timedelta(minutes=max_age_minutes)


@dataclass(frozen=True)
class Bars:
    """`items` is empty unless `status` is VALID. Oldest first, one per start time."""

    timeframe: Timeframe
    items: tuple[Candle, ...] = ()
    status: DataStatus = DataStatus.VALID
    problem: str = ""

    @property
    def end(self) -> datetime:
        return bar_close(self.items[-1].start, self.timeframe)

    def sessions(self) -> list[date]:
        return sorted({day(c) for c in self.items})

    def on(self, session: date) -> tuple[Candle, ...]:
        return tuple(c for c in self.items if day(c) == session)

    def completeness(self, session: date) -> float:
        """The share of the session's candles, up to the newest one, that are present."""
        have = self.on(session)
        if not have:
            return 0.0
        if session == day(self.items[-1]):
            last = have[-1].start.astimezone(IST)
        else:
            last = datetime.combine(session, SESSION_CLOSE, IST) - timedelta(
                minutes=self.timeframe.minutes
            )
        first = datetime.combine(session, SESSION_OPEN, IST)
        due = int((last - first).total_seconds() // 60) // self.timeframe.minutes + 1
        return len(have) / due


def load(
    data: MarketData, key: str, timeframe: Timeframe, as_of: datetime, limit: int, grace: int
) -> Bars:
    def refuse(status: DataStatus, problem: str) -> Bars:
        return Bars(timeframe, status=status, problem=f"{timeframe} candles: {problem}")

    found: dict[datetime, Candle] = {}
    for candle in data.candles(key, timeframe, as_of, limit):
        local = candle.start.astimezone(IST)
        if not SESSION_OPEN <= local.time() < SESSION_CLOSE or bar_close(local, timeframe) > as_of:
            continue
        candle = candle.model_copy(update={"start": local})
        if found.setdefault(local, candle) != candle:
            return refuse(DataStatus.CONFLICTING, f"two different bars for {local:%d %b %H:%M}")
    if not found:
        return refuse(DataStatus.UNKNOWN, "none available")
    bars = Bars(timeframe, tuple(found[start] for start in sorted(found)))

    at = as_of.astimezone(IST) - timedelta(minutes=grace)
    opened = datetime.combine(as_of.astimezone(IST).date(), SESSION_OPEN, IST)
    if at.weekday() < 5 and at >= bar_close(opened, timeframe):
        due = min(at, datetime.combine(at.date(), SESSION_CLOSE, IST))
        old = due - bars.end >= timedelta(minutes=timeframe.minutes)
    else:
        old = (as_of.astimezone(IST).date() - day(bars.items[-1])).days > MAX_CLOSED_DAYS
    if old:
        return refuse(DataStatus.STALE, f"the newest bar closed at {bars.end:%d %b %H:%M}")
    return bars


def average_true_range(items: Sequence[Candle], period: int) -> float | None:
    if len(items) <= period:
        return None
    pairs = zip(items[-period - 1 : -1], items[-period:], strict=True)
    return sum(max(b.high, a.close) - min(b.low, a.close) for a, b in pairs) / period
