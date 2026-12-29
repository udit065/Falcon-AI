"""Settings for this package. The reasons are beside the values in config/mtf.yaml."""

from __future__ import annotations

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from falcon.contracts import Timeframe

Share = Annotated[float, Field(ge=0, le=1)]
Positive = Annotated[float, Field(gt=0)]


class Mix(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    averages: Share
    structure: Share
    supertrend: Share

    @model_validator(mode="after")
    def _total(self) -> Self:
        if abs(self.averages + self.structure + self.supertrend - 1) > 1e-9:
            raise ValueError("A mix must add up to 1.")
        return self


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    weights: dict[Timeframe, Share]
    mix: dict[Timeframe, Mix]
    min_bars: Annotated[int, Field(ge=50)]
    swing_span: Annotated[int, Field(ge=1)]
    trend_band: Share
    neutral_band: Share
    weak_adx: Positive
    weak_factor: Share
    against_momentum_factor: Share
    level_tolerance_atr: Positive
    near_level_atr: Positive
    grace_minutes: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def _complete(self) -> Self:
        if set(self.weights) != set(Timeframe) or set(self.mix) != set(Timeframe):
            raise ValueError("Weights and mix must cover all five timeframes.")
        if abs(sum(self.weights.values()) - 1) > 1e-9:
            raise ValueError("Timeframe weights must add up to 1.")
        return self
