from __future__ import annotations

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Positive = Annotated[float, Field(gt=0)]
Count = Annotated[int, Field(gt=0)]
Share = Annotated[float, Field(gt=0, le=1)]


class ChainConfig(BaseModel):
    """Every value is provisional. See config/chain.yaml for what each one means."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_age_minutes: Positive = 15
    min_days_to_expiry: Count = 3
    trade_min_days: Count = 10
    lookback_minutes: Count = 60
    trend_snapshots: Count = 8
    strikes_shown: Count = 5
    near_strikes: Count = 2
    min_oi_coverage: Share = 0.8
    min_oi_change_pct: Positive = 1.0
    min_price_move_pct: Positive = 0.3
    iv_history_days: Count = 252
    min_iv_history_days: Count = 60
    unusual_sessions: Count = 5
    min_unusual_sessions: Count = 3
    unusual_multiple: Positive = 3.0
    unusual_min_lots: Positive = 100
    good_spread_pct: Positive = 0.5
    max_spread_pct: Positive = 3.0
    good_oi_lots: Positive = 1000
    good_volume_lots: Positive = 1000
    good_depth_lots: Positive = 5
    min_session_share: Share = 0.2
    best_legs: Count = 3
    low_liquidity: Share = 0.4

    @model_validator(mode="after")
    def _order(self) -> Self:
        if self.good_spread_pct >= self.max_spread_pct:
            raise ValueError("The best spread must be below the largest allowed.")
        if self.min_unusual_sessions > self.unusual_sessions:
            raise ValueError("min_unusual_sessions must not exceed unusual_sessions.")
        return self
