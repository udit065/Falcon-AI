"""Module 13: global markets, as context for Indian stocks. Nothing foreign is ever traded."""

from falcon.global_markets.engine import GlobalMarketsEngine

ENGINE = GlobalMarketsEngine()

__all__ = ["ENGINE", "GlobalMarketsEngine"]
