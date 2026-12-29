"""The scoring moved to `falcon.decision.score`; this keeps the earlier import working."""

from falcon.decision.score import Rating, rate

__all__ = ["Rating", "rate"]
