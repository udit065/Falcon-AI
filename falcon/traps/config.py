"""Settings for this package. The reasons are beside the values in config/traps.yaml."""

from __future__ import annotations

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from falcon.contracts import TrapKind

Count = Annotated[int, Field(ge=1)]
Positive = Annotated[float, Field(gt=0)]

ALWAYS_BLOCK = frozenset(
    {TrapKind.STALE_DATA, TrapKind.DUPLICATE_SIGNAL, TrapKind.EXPIRED_SIGNAL}
)  # fmt: skip


class TrapsConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    block: frozenset[TrapKind]
    block_if_unknown: frozenset[TrapKind]
    max_warnings: Annotated[int, Field(ge=0)]

    window: Annotated[int, Field(ge=2)]
    range_bars: Count
    opening_range_bars: Count
    atr_period: Count
    buffer_atr: Annotated[float, Field(ge=0)]
    volume_sessions: Count
    min_volume_sessions: Count
    min_volume_ratio: Positive

    vwap_window: Count
    vwap_max_hold: Count
    vwap_whipsaw: Annotated[int, Field(ge=2)]
    vwap_min_bars: Count
    vwap_completeness: Annotated[float, Field(gt=0, le=1)]

    timeframe_block: Count

    iv_sessions: Count
    min_iv_sessions: Count
    iv_spike_ratio: Annotated[float, Field(gt=1)]
    iv_spike_points: Annotated[float, Field(ge=0)]
    crush_iv_percentile: Annotated[float, Field(gt=0, le=100)]
    max_crush_pct: Positive
    holding_days: Positive
    max_spread_pct: Positive

    event_days: Annotated[int, Field(ge=0)]
    max_age_minutes: Annotated[int, Field(ge=1)]
    grace_minutes: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def _check(self) -> Self:
        if missing := ALWAYS_BLOCK - self.block:
            raise ValueError(f"The document rejects these, so they must block: {sorted(missing)}")
        if self.min_volume_sessions > self.volume_sessions:
            raise ValueError("min_volume_sessions is more than volume_sessions.")
        if self.min_iv_sessions > self.iv_sessions:
            raise ValueError("min_iv_sessions is more than iv_sessions.")
        return self
