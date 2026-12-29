"""Settings for this package. The reasons are beside the values in config/technical.yaml."""

from __future__ import annotations

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from falcon.contracts import Timeframe

Positive = Annotated[float, Field(gt=0)]
Share = Annotated[float, Field(ge=0, le=1)]


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    momentum_timeframe: Timeframe
    opening_range_minutes: Annotated[int, Field(ge=15, le=120, multiple_of=15)]
    swing_span: Annotated[int, Field(ge=1)]
    neutral_band: Share
    price_weights: dict[str, Share]
    volume_weights: dict[str, Share]
    breakout_buffer_atr: Annotated[float, Field(ge=0)]
    breakout_window: Annotated[int, Field(ge=1)]
    volume_breakout_ratio: Positive
    volume_sessions: Annotated[int, Field(ge=1)]
    min_volume_sessions: Annotated[int, Field(ge=1)]
    rejection_wick: Share
    level_tolerance_atr: Positive
    exhaustion_rsi: Annotated[float, Field(gt=50, lt=100)]
    exhaustion_stretch_atr: Positive
    exhaustion_factor: Share
    rsi_scale: Positive
    macd_scale_atr: Positive
    cci_scale: Positive
    holding_vote: Share
    rejection_range_atr: Positive
    vwap_completeness: Share
    grace_minutes: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def _weights(self) -> Self:
        for weights, names in (
            (self.price_weights, {"momentum", "breakout", "rejection"}),
            (self.volume_weights, {"vwap_position", "relative_volume", "volume_breakout"}),
        ):
            if set(weights) != names or abs(sum(weights.values()) - 1) > 1e-9:
                raise ValueError(f"Weights must cover {sorted(names)} and add up to 1.")
        if self.momentum_timeframe not in (Timeframe.M15, Timeframe.H1, Timeframe.D1):
            raise ValueError("momentum_timeframe must be 15m, 1h or 1d.")
        return self
