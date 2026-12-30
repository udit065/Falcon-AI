"""Loads price history of the options that are listed today, so that past weeks can be tested.

Upstox gives history of a listed contract with the free token. Expired contracts need its
Plus plan and go back about six months, so they are not loaded here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date, timedelta

from falcon.contracts import Candle, Contract, MarketData, Stock, Timeframe
from falcon.core.clock import IST, now
from falcon.data.history import History

# Provisional. Strikes this far beyond the stock's range are loaded too: the Greeks engine checks
# its model on several out-of-the-money strikes on each side.
NEAR = 0.15
DAYS_BEFORE_EXPIRY = 50  # the strike rules look at most 45 days ahead


def near_strikes(
    contracts: Sequence[Contract], bars: Sequence[Candle], near: float = NEAR
) -> list[Contract]:
    """Options that were near the stock's price at some time in these bars.

    The whole range is used, not today's price: strikes chosen by where the stock ended up
    would let the future decide what can be tested.
    """
    if not bars:
        return []
    low = min(b.low for b in bars) * (1 - near)
    high = max(b.high for b in bars) * (1 + near)
    return [c for c in contracts if c.strike is not None and low <= c.strike <= high]


def load_options(
    stocks: Sequence[Stock], first: date, data: MarketData, universe, history: History,
    report: Callable[[str], None] = print,
) -> list[str]:  # fmt: skip
    """Returns the options that failed. Safe to stop and run again."""
    moment = now()
    today = moment.astimezone(IST).date()
    failed: list[str] = []
    for stock in stocks:
        bars = [
            b
            for b in data.candles(stock.instrument_key, Timeframe.D1, moment, 400)
            if b.start.astimezone(IST).date() >= first
        ]
        if not bars:
            report(f"{stock.symbol}: no price history; run `python -m falcon.data history` first")
            failed.append(stock.symbol)
            continue
        soon = [
            c
            for c in universe.contracts(stock.symbol, today)
            if c.expiry - timedelta(days=DAYS_BEFORE_EXPIRY) <= today
        ]
        wanted = near_strikes(soon, bars)
        failed += history.update_all([c.instrument_key for c in wanted], lambda _: None)
        report(f"{stock.symbol}: {len(wanted)} options")
    return failed
