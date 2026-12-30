"""What a fill costs, and what price an order gets."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import date

from falcon.paper.config import PaperConfig


def _rate_on(rates: Mapping[date, float], day: date) -> float:
    """The rate in force. A day before the first known rate is an error, not a guess."""
    started = [d for d in rates if d <= day]
    if not started:
        raise ValueError(f"No charges are known for {day}; add them to config/paper.yaml.")
    return rates[max(started)]


def order_cost(cfg: PaperConfig, day: date, turnover: float, *, sell: bool) -> float:
    """Rupees for one executed order. `turnover` is premium times quantity. An option that
    expires worthless is not an order and costs nothing."""
    if turnover == 0:
        return 0.0
    exchange = turnover * _rate_on(cfg.exchange_pct, day) / 100
    sebi = turnover * cfg.sebi_pct / 100
    tax = (cfg.brokerage_per_order + exchange + sebi) * cfg.gst_pct / 100
    own = _rate_on(cfg.stt_sell_pct, day) if sell else cfg.stamp_pct
    return cfg.brokerage_per_order + exchange + sebi + tax + turnover * own / 100


def buy_price(cfg: PaperConfig, ask: float, limit: float, tick: float) -> float:
    """A limit order: slippage above the ask, but never above the limit."""
    slipped = math.ceil(ask * (1 + cfg.slippage_pct / 100) / tick - 1e-6) * tick
    return round(min(slipped, limit), 4)


def sell_price(cfg: PaperConfig, bid: float, tick: float) -> float:
    """A market order. The lowest price an option can trade at is one tick."""
    slipped = math.floor(bid * (1 - cfg.slippage_pct / 100) / tick + 1e-6) * tick
    return round(max(slipped, tick), 4)


def breakeven(cfg: PaperConfig, day: date, paid: float, quantity: int, tick: float) -> float:
    """The bid at which selling everything gives back the premium and the charges."""
    spent = paid * quantity + order_cost(cfg, day, paid * quantity, sell=False)
    fixed = order_cost(cfg, day, 1e-9, sell=True)
    share = order_cost(cfg, day, 1.0, sell=True) - fixed
    price = (spent + fixed) / (1 - share) / quantity
    # One more tick, because the sale is rounded down to a whole one.
    ticks = math.ceil(price / (1 - cfg.slippage_pct / 100) / tick - 1e-6) + 1
    return round(ticks * tick, 4)
