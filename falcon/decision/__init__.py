"""Module 20, the final CE/PE decision. See `falcon.decision.engine`."""

from falcon.decision.config import DecisionConfig
from falcon.decision.engine import DecisionEngine, Outcome, ProbabilityModel, RiskGate
from falcon.decision.score import Rating, rate

__all__ = [
    "DecisionConfig", "DecisionEngine", "Outcome", "ProbabilityModel", "Rating", "RiskGate",
    "rate",
]  # fmt: skip
