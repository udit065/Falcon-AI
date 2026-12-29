from __future__ import annotations

from datetime import date
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Positive = Annotated[float, Field(gt=0)]
Count = Annotated[int, Field(gt=0)]
Share = Annotated[float, Field(gt=0, le=1)]
Percent = Annotated[float, Field(ge=0, le=100)]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DirectionWeights(_Model):
    nifty: Share = 0.40
    bank_nifty: Share = 0.15
    sectors: Share = 0.15
    breadth: Share = 0.20
    advance_decline: Share = 0.10


class RiskWeights(_Model):
    sectors: Share = 0.5
    midcaps: Share = 0.25
    vix: Share = 0.25


class Event(_Model):
    date: date
    name: str


class RegimeConfig(_Model):
    """Every number is provisional. See config/regime.yaml for what each one means."""

    bank_index: str = "NSE_INDEX|Nifty Bank"
    vix: str = "NSE_INDEX|India VIX"
    midcap_index: str = "NSE_INDEX|NIFTY MIDCAP 100"
    direction_weights: DirectionWeights = DirectionWeights()
    sideways_below: Share = 0.2
    breadth_average_sessions: Count = 50
    min_breadth_stocks: Count = 20
    min_breadth_share: Share = 0.7
    min_sectors: Count = 8
    vix_sessions: Count = 252
    min_vix_sessions: Count = 100
    realised_sessions: Annotated[int, Field(ge=5)] = 20
    high_volatility_percentile: Percent = 80
    low_volatility_percentile: Percent = 20
    high_volatility_factor: Share = 0.7
    cyclical: tuple[str, ...] = ()
    defensive: tuple[str, ...] = ()
    risk_weights: RiskWeights = RiskWeights()
    vix_change_scale_pct: Positive = 20
    risk_band: Share = 0.25
    event_factor: Share = 0.5
    shock_moves: Positive = 2.5
    vix_shock_pct: Positive = 15
    events_from: date | None = None
    events_until: date | None = None
    events: tuple[Event, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> Self:
        for weights in (self.direction_weights, self.risk_weights):
            if abs(sum(weights.model_dump().values()) - 1) > 1e-9:
                raise ValueError("Each set of weights must add up to 1.")
        if self.low_volatility_percentile >= self.high_volatility_percentile:
            raise ValueError("The low volatility limit must be below the high one.")
        return self
