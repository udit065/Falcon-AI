from __future__ import annotations

from functools import cache
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from falcon.core import config

Positive = Annotated[float, Field(gt=0)]
Count = Annotated[int, Field(gt=0)]
Share = Annotated[float, Field(gt=0, le=1)]


class Weights(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    net_profit: Share = 0.45
    revenue: Share = 0.25
    margin: Share = 0.30


class FundamentalsConfig(BaseModel):
    """Most numbers are provisional. See config/fundamentals.yaml for what each one means."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_check_age_days: Positive = 4
    refresh_details_days: Positive = 30
    quarter_deadline_days: Count = 45
    year_deadline_days: Count = 60
    publish_lag_days: Count = 7
    weights: Weights = Weights()
    full_profit_growth_pct: Positive = 30
    full_revenue_growth_pct: Positive = 20
    full_margin_change: Positive = 4
    full_surprise_pct: Positive = 10
    min_business: Share = 0.2
    max_window_days: Positive = 5
    usual_move_sessions: Annotated[int, Field(ge=10)] = 20
    full_reaction: Positive = 2.0
    min_reaction: Share = 0.5
    fresh_sessions: Count = 10

    @model_validator(mode="after")
    def _check(self) -> Self:
        if abs(sum(self.weights.model_dump().values()) - 1) > 1e-9:
            raise ValueError("The weights must add up to 1.")
        return self


@cache
def load() -> FundamentalsConfig:
    return config.load("fundamentals", FundamentalsConfig)
