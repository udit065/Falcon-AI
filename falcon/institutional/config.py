from __future__ import annotations

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from falcon.core import config

Positive = Annotated[float, Field(gt=0)]
Count = Annotated[int, Field(gt=0)]
Share = Annotated[float, Field(gt=0, le=1)]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Weights(_Model):
    fii_cash: Share = 0.30
    dii_cash: Share = 0.15
    fii_futures: Share = 0.15
    ownership: Share = 0.25
    deals: Share = 0.15


class InstitutionalConfig(_Model):
    """Every number is provisional. See config/institutional.yaml for what each one means."""

    weights: Weights = Weights()
    neutral_below: Share = 0.1
    flow_sessions: Count = 10
    min_flow_sessions: Count = 6
    flow_scale_pct: Positive = 5
    position_sessions: Count = 5
    position_scale_points: Positive = 3
    max_missed_weekdays: Annotated[int, Field(ge=0)] = 2
    ownership_scale_points: Positive = 1.5
    max_ownership_change_points: Positive = 10
    max_ownership_age_days: Count = 130
    ownership_total_tolerance: Positive = 2
    shareholding_refresh_days: Count = 7
    deal_days: Count = 30
    max_deal_age_days: Count = 7
    repeated_days: Annotated[int, Field(ge=2)] = 3
    deal_scale: Positive = 0.25
    turnover_sessions: Count = 20
    money_flow_sessions: Count = 20
    money_flow_limit: Share = 0.1

    @model_validator(mode="after")
    def _check(self) -> Self:
        if abs(sum(self.weights.model_dump().values()) - 1) > 1e-9:
            raise ValueError("The weights must add up to 1.")
        if self.min_flow_sessions > self.flow_sessions:
            raise ValueError("min_flow_sessions is larger than flow_sessions.")
        return self


def load() -> InstitutionalConfig:
    return config.load("institutional", InstitutionalConfig)
