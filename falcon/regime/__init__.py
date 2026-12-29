"""Module 16: market regime. Indices are context only, never traded."""

from falcon.regime.engine import RegimeEngine

ENGINE = RegimeEngine()

__all__ = ["ENGINE", "RegimeEngine"]
