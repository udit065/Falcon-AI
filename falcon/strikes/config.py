from __future__ import annotations

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Positive = Annotated[float, Field(gt=0)]
Unit = Annotated[float, Field(ge=0, le=1)]


class Weights(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    delta: Unit = 0.25
    liquidity: Unit = 0.30
    move_capture: Unit = 0.25
    theta: Unit = 0.10
    iv: Unit = 0.10

    @model_validator(mode="after")
    def _sum(self) -> Self:
        if abs(sum(self.model_dump().values()) - 1) > 1e-9:
            raise ValueError("Suitability weights must sum to 1.")
        return self


class StrikesConfig(BaseModel):
    """Every value is provisional. See config/strikes.yaml for what each one means."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    holding_days: Positive = 3
    min_days_to_expiry: Positive = 10
    max_days_to_expiry: Positive = 45
    min_delta: Unit = 0.35
    max_delta: Unit = 0.75
    target_delta: Unit = 0.55
    max_spread_pct: Positive = 3.0
    min_oi_lots: Positive = 100
    min_volume_lots: Positive = 50
    good_oi_lots: Positive = 1000
    good_volume_lots: Positive = 1000
    min_quote_lots: Positive = 1
    min_premium: Positive = 1.0
    max_theta_pct: Positive = 15
    max_iv_hv_ratio: Annotated[float, Field(gt=1)] = 2.0
    min_suitability: Unit = 0.5
    weights: Weights = Weights()

    @model_validator(mode="after")
    def _order(self) -> Self:
        if not self.min_delta < self.target_delta < self.max_delta:
            raise ValueError("Target delta must lie between the smallest and largest delta.")
        if not self.holding_days < self.min_days_to_expiry < self.max_days_to_expiry:
            raise ValueError("Need holding days < minimum days to expiry < maximum.")
        if self.good_oi_lots <= self.min_oi_lots or self.good_volume_lots <= self.min_volume_lots:
            raise ValueError("Full-mark liquidity must be above the minimum.")
        return self
