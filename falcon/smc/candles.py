"""Loads candles and decides whether they can be trusted.

`MarketData.candles` has no status of its own, so age, gaps and duplicates are checked here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from falcon.contracts import Candle, DataStatus, MarketData, Provenance, Timeframe
from falcon.core.clock import IST, SESSION_CLOSE, SESSION_OPEN, bar_close

MAX_CLOSED_DAYS = 5
"""Longest run of non-trading days accepted when no finer timeframe shows the last session."""


@dataclass(frozen=True)
class Loaded:
    """`candles` is empty unless `status` is VALID."""

    timeframe: Timeframe
    candles: tuple[Candle, ...] = ()
    status: DataStatus = DataStatus.VALID
    warnings: tuple[str, ...] = ()
    quality: float = 0.0

    def provenance(self, as_of: datetime) -> Provenance:
        # Candles do not say when they were received, only that it was by as_of.
        return Provenance(
            source=f"candles:{self.timeframe}", received_ts=as_of, status=self.status,
            data_ts=bar_close(self.candles[-1].start, self.timeframe), quality=self.quality,
        )  # fmt: skip


def bar_starts(day: date, timeframe: Timeframe) -> list[datetime]:
    first = datetime.combine(day, SESSION_OPEN, IST)
    return [first + timedelta(minutes=m) for m in range(0, 375, timeframe.minutes)]


def _expected(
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
    data: MarketData, key: str, timeframe: Timeframe, as_of: datetime, limit: int, *,
    min_bars: int, grace_minutes: int, previous_session: date | None = None,
) -> Loaded:  # fmt: skip
    """`previous_session` is the last trading day before today, as seen in a finer timeframe.

    It is what tells a holiday apart from a missing day.
    """

    def refuse(status: DataStatus, message: str) -> Loaded:
        return Loaded(timeframe, status=status, warnings=(f"{timeframe} candles: {message}",))

    found: dict[datetime, Candle] = {}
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
    if not found:
        return refuse(DataStatus.UNKNOWN, "none available")
    candles = tuple(found[start] for start in sorted(found))
    newest = candles[-1].start

    expected = _expected(timeframe, as_of, timedelta(minutes=grace_minutes), previous_session)
    if expected is not None:
        old = newest < expected
    else:
        old = (as_of.astimezone(IST).date() - newest.date()).days > MAX_CLOSED_DAYS
    if old:
        return refuse(DataStatus.STALE, f"the newest bar is from {newest:%d %b %H:%M}")
    if len(candles) < min_bars:
        return refuse(DataStatus.UNKNOWN, f"{len(candles)} bars, {min_bars} needed")

    # Completeness is judged on whole sessions after the first, which `limit` may have cut.
    days = sorted({c.start.date() for c in candles})
    due = sum(s <= newest for d in days[1:] for s in bar_starts(d, timeframe))
    have = sum(c.start.date() != days[0] for c in candles)
    quality = min(1.0, have / due) if due else 1.0
    warnings = []
    if duplicates:
        warnings.append(f"{timeframe} candles: {duplicates} duplicate bars dropped")
    if outside:
        warnings.append(f"{timeframe} candles: {outside} unclosed or out-of-session bars dropped")
    if quality < 1:
        warnings.append(f"{timeframe} candles: {due - have} bars missing inside sessions")
    return Loaded(timeframe, candles, DataStatus.VALID, tuple(warnings), quality)


def previous_session(candles: Sequence[Candle], as_of: datetime) -> date | None:
    today = as_of.astimezone(IST).date()
    return max((d for c in candles if (d := c.start.date()) < today), default=None)
