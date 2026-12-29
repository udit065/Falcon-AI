"""How much of a stock changes hands in a day. A fact for later engines, not a filter here."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from statistics import median

from falcon.contracts import DataStatus, MarketData, Stock, Timeframe
from falcon.core.clock import IST
from falcon.universe.config import UniverseConfig, load


@dataclass(frozen=True)
class StockLiquidity:
    symbol: str
    status: DataStatus
    days: int
    # Rupees a day: the median of close times volume. None without enough recent days.
    turnover: float | None = None


def stock_liquidity(
    stock: Stock, as_of: datetime, data: MarketData, config: UniverseConfig | None = None
) -> StockLiquidity:
    config = config or load()
    bars = data.candles(stock.instrument_key, Timeframe.D1, as_of, config.liquidity_days)
    if len(bars) < config.liquidity_days:
        return StockLiquidity(stock.symbol, DataStatus.UNKNOWN, len(bars))
    age = as_of.astimezone(IST).date() - bars[-1].start.astimezone(IST).date()
    if age > timedelta(days=config.max_age_days):
        return StockLiquidity(stock.symbol, DataStatus.STALE, len(bars))
    turnover = median(bar.close * bar.volume for bar in bars)
    return StockLiquidity(stock.symbol, DataStatus.VALID, len(bars), turnover)
