from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from falcon.core import config


class UniverseConfig(BaseModel):
    """See config/universe.yaml for what each value means."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: str = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
    timeout_seconds: Annotated[float, Field(gt=0)] = 60
    attempts: Annotated[int, Field(ge=1)] = 3
    min_stocks: Annotated[int, Field(ge=1)] = 100
    max_drop_pct: Annotated[float, Field(ge=0, le=100)] = 10
    max_age_days: Annotated[int, Field(ge=0)] = 7
    liquidity_days: Annotated[int, Field(ge=1)] = 20


def load() -> UniverseConfig:
    return config.load("universe", UniverseConfig)
