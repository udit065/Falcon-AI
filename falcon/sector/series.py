"""Daily closing prices that have been checked, with today's price so far as the last one.

`MarketData.candles` has no status, so age, order and duplicates are checked here. There is no
holiday calendar: the benchmark index is checked against the clock, and every other
instrument against the benchmark.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np

from falcon.contracts import DataStatus, MarketData, Provenance, Timeframe
from falcon.core.clock import IST, SESSION_CLOSE, SESSION_OPEN, bar_close

_RECENT_BARS = 75  # Three sessions of 15-minute bars: days whose daily bar is not there yet.


@dataclass(frozen=True)
class Problem:
    status: DataStatus
    why: str


@dataclass(frozen=True, eq=False)
class Series:
    """Oldest first, one price a session."""

    name: str
    days: tuple[date, ...]
    closes: np.ndarray
    end: datetime
    opens: np.ndarray | None = None  # A basket has none.

    def __len__(self) -> int:
        return len(self.days)

    @property
    def last(self) -> float:
        return float(self.closes[-1])

    @property
    def by_day(self) -> Mapping[date, float]:
        return dict(zip(self.days, self.closes.tolist(), strict=True))

    def provenance(self, as_of: datetime) -> Provenance:
        # Candles do not say when they were received, only that it was by as_of.
        return Provenance(source=f"candles:{self.name}", data_ts=self.end, received_ts=as_of)


def load(data: MarketData, key: str, as_of: datetime, limit: int) -> Series | Problem:
    prices: dict[date, float] = {}
    opens: dict[date, float] = {}
    end: datetime | None = None
    for candle in data.candles(key, Timeframe.D1, as_of, limit):
        day = candle.start.astimezone(IST).date()  # Some sources stamp daily bars at midnight.
        closed = bar_close(candle.start, Timeframe.D1)
        if closed > as_of:
            continue
        if prices.setdefault(day, candle.close) != candle.close:
            return Problem(DataStatus.CONFLICTING, f"{key}: two different bars for {day:%d %b}")
        opens[day] = candle.open
        end = max(end or closed, closed)
    newest = max(prices, default=None)
    recent: dict[datetime, float] = {}
    first: dict[datetime, float] = {}
    for candle in data.candles(key, Timeframe.M15, as_of, _RECENT_BARS):
        local = candle.start.astimezone(IST)
        inside = SESSION_OPEN <= local.time() < SESSION_CLOSE
        if not inside or bar_close(local, Timeframe.M15) > as_of:
            continue
        if newest is not None and local.date() <= newest:
            continue
        if recent.setdefault(local, candle.close) != candle.close:
            return Problem(DataStatus.CONFLICTING, f"{key}: two bars for {local:%d %b %H:%M}")
        first[local] = candle.open
    for start in sorted(recent):
        prices[start.date()] = recent[start]
        opens.setdefault(start.date(), first[start])
        end = bar_close(start, Timeframe.M15)
    if end is None:
        return Problem(DataStatus.UNKNOWN, f"{key}: no candles")
    days = tuple(sorted(prices))
    closes, starts = (np.array([found[d] for d in days]) for found in (prices, opens))
    return Series(key, days, closes, end, starts)


def clock_problem(
    series: Series, as_of: datetime, grace_minutes: int, max_closed_days: int
) -> Problem | None:
    """Whether the series is as new as the time of day says it should be."""
    local = as_of.astimezone(IST)
    ready = local - timedelta(minutes=grace_minutes)
    opening = datetime.combine(local.date(), SESSION_OPEN, IST)
    first = opening + timedelta(minutes=15)
    if local.weekday() < 5 and ready >= first:
        closing = datetime.combine(local.date(), SESSION_CLOSE, IST)
        due = opening + (min(ready, closing) - opening) // timedelta(minutes=15) * timedelta(
            minutes=15
        )
        old = series.end < due
    else:
        old = (local.date() - series.days[-1]).days > max_closed_days
    if old:
        return Problem(DataStatus.STALE, f"{series.name}: the newest price is from {_when(series)}")
    return None


def possibly_missing(series: Series, as_of: datetime) -> str | None:
    """Before the open a missing day and a holiday look the same. Say so instead of guessing."""
    local = as_of.astimezone(IST)
    day = local.date() - timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    if series.days[-1] < day:
        return f"No prices for {day:%d %b}: a market holiday, or missing data."
    return None


def lag_problem(series: Series, benchmark: Series, max_lag_minutes: int) -> Problem | None:
    """Stocks may stop a little before the index, but not on an earlier day."""
    late = benchmark.end - series.end > timedelta(minutes=max_lag_minutes)
    if series.days[-1] != benchmark.days[-1] or late:
        return Problem(
            DataStatus.STALE,
            f"{series.name}: the newest price is from {_when(series)}, "
            f"but the market's is from {_when(benchmark)}",
        )
    return None


def jump_problem(series: Series, max_move_pct: float) -> Problem | None:
    """Whether a day opened too far from the last close.

    A split or bonus takes effect overnight. A fall during the session is a real one, such as
    PB Fintech's 36% on 24 September 2026, which opened only 10% lower.
    """
    if series.opens is None:
        return None
    moves = np.abs(series.opens[1:] / series.closes[:-1] - 1) * 100
    if moves.size and moves.max() > max_move_pct:
        day = series.days[int(moves.argmax()) + 1]
        return Problem(
            DataStatus.CONFLICTING,
            f"{series.name}: opened {moves.max():.0f}% away from the last close on {day:%d %b}, "
            "probably an unadjusted split or bonus",
        )
    return None


def basket(name: str, members: Sequence[Series], benchmark: Series) -> Series:
    """An index made of its members' average daily move. Equal weights, starting at 100."""
    known = [m.by_day for m in members]
    days, level, levels = [benchmark.days[0]], 100.0, [100.0]
    for before, day in zip(benchmark.days, benchmark.days[1:], strict=False):
        moves = [k[day] / k[before] - 1 for k in known if day in k and before in k]
        # A session that few members have says little about the sector: leave it out.
        if len(moves) * 2 > len(known):
            level *= 1 + sum(moves) / len(moves)
            days.append(day)
            levels.append(level)
    return Series(name, tuple(days), np.array(levels), min(m.end for m in members))


def _when(series: Series) -> str:
    return f"{series.end.astimezone(IST):%d %b %H:%M}"
