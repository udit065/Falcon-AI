"""Settings for this package. The reasons are beside the values in config/decision.yaml."""

from __future__ import annotations

from datetime import time
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from falcon.core import config

Points = Annotated[float, Field(ge=0, le=100)]
Positive = Annotated[float, Field(gt=0)]


class PlanConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    range_days: Annotated[int, Field(ge=2)] = 14
    stop_ranges: Positive = 1.0
    target_ranges: tuple[Positive, Positive, Positive] = (1, 2, 3)
    holding_days: Positive = 3
    max_loss_pct: Annotated[float, Field(gt=0, lt=100)] = 35
    min_stop_spreads: Annotated[float, Field(ge=1)] = 2
    max_chase_pct: Annotated[float, Field(ge=0, le=10)] = 1.0
    min_risk_reward: Positive = 1.5

    @model_validator(mode="after")
    def _rising(self) -> Self:
        if not self.target_ranges[0] < self.target_ranges[1] < self.target_ranges[2]:
            raise ValueError("target_ranges must rise.")
        return self


class DecisionConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    min_buy_score: Annotated[float, Field(gt=0, le=100)] | None = None
    watch_min_score: Points = 25
    watch_min_lead: Points = 10
    watch_min_coverage: Points = 50
    buy_min_lead: Points = 20
    buy_min_coverage: Points = 70
    exit_min_lead: Points = 10
    entry_from: time = time(9, 30)
    entry_until: time = time(15, 0)
    signal_valid_minutes: Positive = 15
    plan: PlanConfig = PlanConfig()

    @model_validator(mode="after")
    def _order(self) -> Self:
        if self.min_buy_score is not None and self.min_buy_score < self.watch_min_score:
            raise ValueError("min_buy_score is below watch_min_score.")
        if self.buy_min_lead < self.watch_min_lead:
            raise ValueError("buy_min_lead is below watch_min_lead.")
        if self.buy_min_coverage < self.watch_min_coverage:
            raise ValueError("buy_min_coverage is below watch_min_coverage.")
        if self.entry_from >= self.entry_until:
            raise ValueError("entry_from must be before entry_until.")
        return self


def load() -> DecisionConfig:
    return config.load("decision", DecisionConfig)
