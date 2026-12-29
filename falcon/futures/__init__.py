"""Module 6: stock futures, read for positioning. Data only: futures are never traded."""

from falcon.futures.engine import FuturesEngine

ENGINE = FuturesEngine()

__all__ = ["ENGINE", "FuturesEngine"]
