"""Module 8: option pricing, Greeks, implied and historical volatility."""

from falcon.greeks.engine import GreeksEngine

ENGINE = GreeksEngine()

__all__ = ["ENGINE", "GreeksEngine"]
