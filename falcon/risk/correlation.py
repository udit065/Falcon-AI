"""Which stocks move together, from their daily returns."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np

from falcon.contracts import Contract, MarketData, Stock, Timeframe
from falcon.core.clock import IST
from falcon.risk.config import RiskConfig

# Older history than this says nothing about now: covers a weekend with holidays beside it.
_RECENT = timedelta(days=7)


def correlation(
    a: Stock, b: Stock, as_of: datetime, data: MarketData, config: RiskConfig
) -> float | None:
    """None when there is too little shared, recent history to tell."""
    if a.symbol == b.symbol:
        return 1.0
    first, second = (_closes(s, as_of, data, config) for s in (a, b))
    days = sorted(first.keys() & second.keys())
    if not days or as_of.astimezone(IST).date() - days[-1] > _RECENT:
        return None
    moves = np.diff(np.log([[c[d] for d in days] for c in (first, second)]), axis=1)
    moves = moves[:, (np.abs(np.expm1(moves)) * 100 <= config.max_daily_move_pct).all(axis=0)]
    if moves.shape[1] < config.min_correlation_sessions or (moves.std(axis=1) < 1e-9).any():
        return None
    return float(np.corrcoef(moves)[0, 1])


def same_bet(rho: float | None, a: Contract, b: Contract, config: RiskConfig) -> bool:
    """A CE and a PE on stocks that move together offset each other, so the sign turns.

    Two positions whose correlation is unknown count as the same bet.
    """
    if rho is None:
        return True
    return (rho if a.kind == b.kind else -rho) >= config.correlation


def _closes(
    stock: Stock, as_of: datetime, data: MarketData, config: RiskConfig
) -> dict[date, float]:
    bars = data.candles(stock.instrument_key, Timeframe.D1, as_of, config.correlation_sessions + 1)
    return {bar.start.astimezone(IST).date(): bar.close for bar in bars}
