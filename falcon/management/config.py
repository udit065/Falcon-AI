"""Settings for this package. The reasons are beside the values in config/management.yaml."""

from __future__ import annotations

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from falcon.core import config

Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Share = Annotated[float, Field(ge=0, le=1)]


class ManagementConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_quote_age_minutes: Positive = 15
    booked_after_target: tuple[Share, Share, Share] = (0.33, 0.67, 1.0)
    breakeven_r: Positive = 1.0
    trail_r: Positive = 1.0
    holding_days: Positive = 3
    expiry_exit_days: Annotated[int, Field(ge=0)] = 4
    max_iv_drop_pct: Annotated[float, Field(gt=0, lt=100)] = 25
    max_daily_theta_pct: Positive = 8
    max_evidence_age_minutes: Positive = 15
    exhaustion_strength: Share = 0.5
    invalidation_strength: Share = 0.5

    @model_validator(mode="after")
    def _all_sold(self) -> Self:
        first, second, last = self.booked_after_target
        if not first <= second <= last or last != 1:
            raise ValueError("booked_after_target must rise to 1, so that target 3 sells the rest.")
        return self


def load() -> ManagementConfig:
    return config.load("management", ManagementConfig)
