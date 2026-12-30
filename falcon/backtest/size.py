"""How many lots a trade gets, under the limits of config/risk.yaml."""

from __future__ import annotations

from falcon.backtest.config import BacktestConfig


def lots_allowed(
    cfg: BacktestConfig, buy: float, stop: float, lot_size: int, volume_lots: float,
    base: float, deployed: float = 0, cash: float | None = None,
) -> int:  # fmt: skip
    """`base` is the capital that the limits are a share of; `deployed` is already in options."""
    limits, price = cfg.portfolio, buy * lot_size
    return min(
        int(base * limits.risk_per_trade_pct / 100 // ((buy - stop) * lot_size)),
        max(1, int(volume_lots * cfg.max_volume_share_pct / 100)),
        int(base * limits.max_stock_premium_pct / 100 // price),
        int((base * limits.max_premium_deployed_pct / 100 - deployed) // price),
        int((base if cash is None else cash) // price),
    )
