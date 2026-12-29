from __future__ import annotations

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Positive = Annotated[float, Field(gt=0)]
Count = Annotated[int, Field(gt=0)]
Share = Annotated[float, Field(gt=0, lt=1)]


class FuturesConfig(BaseModel):
    """Every value is provisional. See config/futures.yaml for what each one means."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rate: float = 0.061
    max_age_minutes: Positive = 30
    volume_sessions: Count = 10
    min_volume_sessions: Count = 5
    trend_sessions: Count = 5
    recent_minutes: Count = 60
    material_share: Share = 0.05
    min_price_move_pct: Positive = 0.3
    min_oi_change_pct: Positive = 0.5
    full_price_move_pct: Positive = 2.0
    full_oi_change_pct: Positive = 5.0
    full_relative_volume: Positive = 1.5
    low_relative_volume: Positive = 0.7
    closing_weight: Share = 0.5
    buildup_weight: Share = 0.8
    basis_weight: Share = 0.2
    basis_scale_pct: Positive = 0.3
    max_basis_change_pct: Positive = 1.0
    neutral_below: Share = 0.2
    max_price_move_pct: Positive = 25
    rollover_window_days: Count = 7
    rollover_cycles: Count = 3

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.buildup_weight + self.basis_weight > 1 + 1e-9:
            raise ValueError("The buildup and basis weights must not add up to more than 1.")
        if self.basis_weight > self.neutral_below:
            raise ValueError("Basis alone must not be able to give a direction.")
        if self.min_volume_sessions > self.volume_sessions:
            raise ValueError("min_volume_sessions must not exceed volume_sessions.")
        return self
