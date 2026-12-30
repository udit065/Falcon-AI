"""Scenario analysis, stress tests, gap risk and volatility shocks (Module 21).

Stops do not help in any of these: a gap opens below them. A long option can lose its
premium and nothing more, and an option that cannot be priced is counted as losing it all.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta

from falcon.contracts import Contract, MarketData, ScenarioResult, Stock
from falcon.risk.book import Book, fresh_quote
from falcon.risk.config import RiskConfig, Scenario
from falcon.risk.pricing import implied_vol, value, years_left


def shocked(
    contract: Contract, price: float, spot: float, as_of: datetime, scenario: Scenario, rate: float
) -> float | None:
    """The option's price after the scenario, or None when the price now makes no sense."""
    iv = implied_vol(contract, price, spot, years_left(contract, as_of), rate)
    if iv is None:
        return None
    sign = 1 if contract.kind == "CE" else -1
    move = 1 + scenario.spot_pct / 100 - sign * scenario.against_pct / 100
    years = years_left(contract, as_of + timedelta(days=scenario.days))
    return value(contract, spot * max(move, 1e-6), iv * (1 + scenario.iv_pct / 100), years, rate)


def per_share(
    stock: Stock,
    contract: Contract,
    price: float | None,
    as_of: datetime,
    data: MarketData,
    config: RiskConfig,
) -> dict[str, float | None]:
    """Profit or loss per share in each scenario. None: it could not be priced."""
    age = timedelta(minutes=config.max_quote_age_minutes)
    spot = fresh_quote(data, stock.instrument_key, as_of, age)
    out: dict[str, float | None] = {}
    for name, scenario in config.scenarios.items():
        after = (
            shocked(contract, price, spot.ltp, as_of, scenario, config.rate)
            if spot is not None and price is not None
            else None
        )
        out[name] = None if after is None or price is None else after - price
    return out


def portfolio(book: Book, data: MarketData, config: RiskConfig) -> tuple[ScenarioResult, ...]:
    totals = dict.fromkeys(config.scenarios, 0.0)
    unpriced: Mapping[str, list[str]] = {name: [] for name in config.scenarios}
    for holding in book.holdings:
        position = holding.position
        changes = per_share(
            position.stock, position.contract, holding.price, book.as_of, data, config
        )
        worst = holding.position.entry.price if holding.price is None else holding.price
        for name, change in changes.items():
            totals[name] += holding.quantity * (-worst if change is None else change)
            if change is None:
                unpriced[name].append(holding.symbol)
    return tuple(
        ScenarioResult(name=name, pnl=pnl, assumed_total_loss=tuple(unpriced[name]))
        for name, pnl in totals.items()
    )
