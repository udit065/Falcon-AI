"""15-minute bars that have been checked, and how recent market data must be.

`MarketData.candles` has no status, so age, order and duplicates are checked here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

from falcon.contracts import Candle, MarketData, Provenance, Timeframe
from falcon.core.clock import IST, SESSION_CLOSE, SESSION_OPEN, bar_close

TF = Timeframe.M15
BARS_PER_SESSION = 25


def last_market_time(at: datetime) -> datetime:
    """`at` during a session, else the last close. Weekends are skipped; exchange holidays are
    not known here, so on a holiday the previous session's data reads as stale."""
    local = at.astimezone(IST)
    if local.weekday() < 5 and local.time() >= SESSION_OPEN:
        return min(local, datetime.combine(local.date(), SESSION_CLOSE, IST))
    day = local.date() - timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return datetime.combine(day, SESSION_CLOSE, IST)


def is_stale(data_ts: datetime, as_of: datetime, max_age_minutes: float) -> bool:
    """Counted in market time, so Friday's close is still current on Monday at 09:15."""
    return data_ts < last_market_time(as_of - timedelta(minutes=max_age_minutes))


class ConflictingBars(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Bars:
    """Oldest first, one per start time."""

    items: tuple[Candle, ...]

    @property
    def end(self) -> datetime:
        return bar_close(self.items[-1].start, TF)

    def sessions(self) -> list[date]:
        return sorted({day(c) for c in self.items})

    def last_at(self, at: datetime) -> Candle | None:
        """The newest bar that had closed by `at`."""
        return next((c for c in reversed(self.items) if bar_close(c.start, TF) <= at), None)

    def last_of(self, session: date) -> Candle | None:
        return next((c for c in reversed(self.items) if day(c) == session), None)

    def provenance(self, name: str, as_of: datetime) -> Provenance:
        # Candles do not say when they were received, only that it was by as_of.
        return Provenance(source=f"candles:{TF}:{name}", data_ts=self.end, received_ts=as_of)


def day(candle: Candle) -> date:
    return candle.start.astimezone(IST).date()


def load(data: MarketData, key: str, as_of: datetime, sessions: int) -> Bars | None:
    """None when there are no bars. Raises when the same bar comes with two different values."""
    found: dict[datetime, Candle] = {}
    for candle in data.candles(key, TF, as_of, sessions * BARS_PER_SESSION):
        if bar_close(candle.start, TF) > as_of:
            continue
        old = found.setdefault(candle.start, candle)
        if old != candle:
            raise ConflictingBars(f"two different bars for {candle.start:%d %b %H:%M}")
    return Bars(tuple(found[s] for s in sorted(found))) if found else None
