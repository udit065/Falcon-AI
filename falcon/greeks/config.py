from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

Positive = Annotated[float, Field(gt=0)]
Count = Annotated[int, Field(gt=0)]


class GreeksConfig(BaseModel):
    """Every value is provisional. See config/greeks.yaml for what each one means."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rate: float = 0.061
    max_age_minutes: Positive = 15
    max_iv_spread_pct: Positive = 10
    min_days_to_expiry: Positive = 3
    forward_band: Positive = 0.06
    max_forward_gap: Positive = 0.05
    hv_days: Count = 20
    max_daily_move: Positive = 0.35
    iv_history_days: Count = 252
    min_iv_history_days: Count = 60
    flow_lookback_minutes: Count = 60
    flow_min_oi_change: Positive = 0.01
    iv_noise: Positive = 0.003
    skew_scale: Positive = 0.02
    flow_weight: Annotated[float, Field(ge=0, le=1)] = 0.7
    skew_weight: Annotated[float, Field(ge=0, le=1)] = 0.3
    neutral_below: Annotated[float, Field(gt=0, lt=1)] = 0.2
    max_model_error_pct: Positive = 8
    min_validated_legs: Count = 3
