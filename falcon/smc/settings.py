"""Settings for this package. The reasons are beside the values in config/smc.yaml."""

from __future__ import annotations

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from falcon.contracts import Timeframe

Share = Annotated[float, Field(ge=0, le=1)]
Positive = Annotated[float, Field(gt=0)]
Count = Annotated[int, Field(ge=1)]


class VoteWeights(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    structure: Share
    zone: Share
    liquidity: Share
    location: Share


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    swing_span: Count
    minor_span: Count
    atr_period: Count
    displacement_atr: Positive
    displacement_body: Share
    fvg_min_atr: Annotated[float, Field(ge=0)]
    fvg_mitigation_depth: Share
    order_block_lookback: Count
    level_tolerance_atr: Annotated[float, Field(ge=0)]
    inducement_max_atr: Positive
    equilibrium_band: Annotated[float, Field(ge=0, lt=0.5)]
    max_age: Count

    history: Count
    min_bars: Count
    timeframe_weights: dict[Timeframe, Share]
    vote_weights: VoteWeights
    choch_vote: Share
    no_displacement_factor: Share
    inducement_vote: Share
    recent_bars: Count
    neutral_band: Share
    grace_minutes: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def _complete(self) -> Self:
        if set(self.timeframe_weights) != set(Timeframe):
            raise ValueError("Timeframe weights must cover all five timeframes.")
        for weights in (self.timeframe_weights.values(), self.vote_weights.model_dump().values()):
            if abs(sum(weights) - 1) > 1e-9:
                raise ValueError("Weights must add up to 1.")
        if self.history < 2 * self.max_age:
            raise ValueError("History must be at least twice max_age, or old items would repaint.")
        return self
