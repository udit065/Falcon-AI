"""Settings for this package. The reasons are beside the values in config/risk.yaml."""

from __future__ import annotations

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from falcon.core import config

Percent = Annotated[float, Field(gt=0, le=100)]
Count = Annotated[int, Field(ge=1)]


class Scenario(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    spot_pct: Annotated[float, Field(gt=-100, allow_inf_nan=False)] = 0
    against_pct: Annotated[float, Field(ge=0, lt=100)] = 0
    iv_pct: Annotated[float, Field(gt=-100, allow_inf_nan=False)] = 0
    days: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0


class RiskConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    capital: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    risk_per_trade_pct: Percent
    max_daily_loss_pct: Percent
    max_open_positions: Count
    max_drawdown_pct: Percent
    min_risk_reward: Annotated[float, Field(gt=0)]

    max_open_risk_pct: Percent
    max_premium_deployed_pct: Percent
    max_stock_premium_pct: Percent
    max_positions_per_stock: Count
    max_sector_premium_pct: Percent
    max_correlated_premium_pct: Percent
    stop_slippage_pct: Annotated[float, Field(ge=0, lt=100)]

    correlation: Annotated[float, Field(gt=0, le=1)]
    correlation_sessions: Annotated[int, Field(ge=3)]
    min_correlation_sessions: Annotated[int, Field(ge=3)]
    max_daily_move_pct: Annotated[float, Field(gt=0)]

    max_quote_age_minutes: Count
    rate: Annotated[float, Field(ge=0, lt=1)]

    max_stress_loss_pct: Percent
    scenarios: Annotated[dict[str, Scenario], Field(min_length=1)]

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.risk_per_trade_pct > self.max_daily_loss_pct:
            raise ValueError("One trade may not risk more than the maximum daily loss.")
        if self.min_correlation_sessions > self.correlation_sessions:
            raise ValueError("min_correlation_sessions is more than correlation_sessions.")
        return self


def load() -> RiskConfig:
    return config.load("risk", RiskConfig)


class _Sector(BaseModel):
    stocks: tuple[str, ...] = ()


class _Sectors(BaseModel):
    sectors: dict[str, _Sector] = {}


def load_sectors() -> dict[str, str]:
    """Which sector each stock is in, from the grouping that config/sector.yaml keeps."""
    found = config.load("sector", _Sectors).sectors
    return {symbol: name for name, sector in found.items() for symbol in sector.stocks}
