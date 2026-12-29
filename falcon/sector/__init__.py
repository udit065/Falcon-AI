"""Module 15: sector rotation and relative strength. Indices are context only, never traded."""

from falcon.sector.engine import SectorEngine, rotation

ENGINE = SectorEngine()

__all__ = ["ENGINE", "SectorEngine", "rotation"]
