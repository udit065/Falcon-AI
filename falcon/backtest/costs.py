"""What it costs to buy and later sell a stock option, with the rates of the day.

Falcon AI only buys options and closes them by selling, so exercise is not priced: trades are
closed before the expiry week (`expiry_exit_days` in config/management.yaml).
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date

from falcon.backtest.config import BacktestConfig


def rate_on(rates: Mapping[date, float], day: date) -> float:
    """The rate in force. A day before the first known rate is an error, not a guess."""
    started = [d for d in rates if d <= day]
    if not started:
        raise ValueError(f"No charges are known for {day}; add them to config/backtest.yaml.")
    return rates[max(started)]


def order_cost(cfg: BacktestConfig, day: date, turnover: float, *, sell: bool) -> float:
    """Rupees for one executed order. `turnover` is premium times quantity."""
    exchange = turnover * rate_on(cfg.exchange_pct, day) / 100
    sebi = turnover * cfg.sebi_pct / 100
    tax = (cfg.brokerage_per_order + exchange + sebi) * cfg.gst_pct / 100
    own = rate_on(cfg.stt_sell_pct, day) if sell else cfg.stamp_pct
    return cfg.brokerage_per_order + exchange + sebi + tax + turnover * own / 100
