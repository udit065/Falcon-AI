"""Historical volatility, and where today's IV stands in its own history."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime, timedelta
from statistics import stdev

from falcon.contracts import Candle
from falcon.core.clock import IST

TRADING_DAYS = 252
MAX_CANDLE_GAP = timedelta(days=7)


def historical_volatility(
    daily: Sequence[Candle], days: int, max_daily_move: float, as_of: datetime
) -> float | None:
    """Annualised close-to-close volatility of the last `days` returns.

    None when candles are too few, too old or have a gap over a week, or when an
    overnight move looks like a split that was not adjusted. A large move during the session
    is real, and counts.
    """
    by_day = {c.start.astimezone(IST).date(): c for c in daily}  # a repeated bar counts once
    bars = [by_day[d] for d in sorted(by_day)][-(days + 1) :]
    if days < 2 or len(bars) < days + 1 or as_of - bars[-1].start > MAX_CANDLE_GAP:
        return None
    pairs = list(zip(bars, bars[1:], strict=False))
    if any(b.start - a.start > MAX_CANDLE_GAP for a, b in pairs):
        return None
    returns = [math.log(b.close / a.close) for a, b in pairs]
    if max(abs(math.log(b.open / a.close)) for a, b in pairs) > max_daily_move:
        return None
    return stdev(returns) * math.sqrt(TRADING_DAYS)


def iv_rank(history: Sequence[float], current: float, min_days: int) -> float | None:
    """0 at the lowest IV of the period, 100 at the highest. None without enough history."""
    if len(history) < min_days:
        return None
    low, high = min(history), max(history)
    if high - low < 1e-6:
        return None
    return min(max((current - low) / (high - low) * 100, 0.0), 100.0)


def iv_percentile(history: Sequence[float], current: float, min_days: int) -> float | None:
    """Share of past days with a lower IV, 0 to 100. None without enough history."""
    if len(history) < min_days:
        return None
    return sum(iv < current for iv in history) / len(history) * 100
