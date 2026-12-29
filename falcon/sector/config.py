from __future__ import annotations

from functools import cached_property
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Positive = Annotated[float, Field(gt=0)]
Count = Annotated[int, Field(gt=0)]
Share = Annotated[float, Field(gt=0, le=1)]


class Sector(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    index: Annotated[str, Field(pattern=r"^NSE_INDEX\|")] | None = None
    stocks: tuple[str, ...]


class Weights(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sector_trend: Share = 0.30
    sector_relative: Share = 0.25
    stock_relative: Share = 0.30
    breakout: Share = 0.15


class SectorConfig(BaseModel):
    """Every number is provisional. See config/sector.yaml for what each one means."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    benchmark: str = "NSE_INDEX|Nifty 50"
    long_sessions: Count = 60
    short_sessions: Count = 10
    rotation_sessions: Count = 5
    trend_sessions: Count = 20
    breakout_sessions: Count = 20
    breakout_fresh_sessions: Count = 3
    breakout_buffer: Annotated[float, Field(ge=0)] = 0.25
    min_overlap: Share = 0.9
    max_daily_move_pct: Positive = 25
    grace_minutes: Count = 10
    max_lag_minutes: Count = 30
    max_closed_days: Count = 5
    min_peers: Annotated[int, Field(ge=2)] = 3
    min_basket_share: Share = 0.7
    leader_share: Annotated[float, Field(gt=0, le=0.5)] = 0.25
    weights: Weights = Weights()
    neutral_below: Share = 0.2
    sectors: dict[str, Sector] = {}

    @model_validator(mode="after")
    def _check(self) -> Self:
        if abs(sum(self.weights.model_dump().values()) - 1) > 1e-9:
            raise ValueError("The weights must add up to 1.")
        if self.short_sessions >= self.long_sessions:
            raise ValueError("short_sessions must be shorter than long_sessions.")
        listed = [symbol for sector in self.sectors.values() for symbol in sector.stocks]
        twice = {symbol for symbol in listed if listed.count(symbol) > 1}
        if twice:
            raise ValueError(f"In more than one sector: {', '.join(sorted(twice))}.")
        return self

    @cached_property
    def sector_by_symbol(self) -> dict[str, str]:
        return {symbol: name for name, s in self.sectors.items() for symbol in s.stocks}

    @property
    def history(self) -> int:
        """Daily bars to read: the longest window, plus what the 50-day EMA needs to settle."""
        return max(self.long_sessions + self.rotation_sessions, 100) + 20
