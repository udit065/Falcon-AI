"""Settings for this package. The reasons are beside the values in config/paper.yaml."""

from __future__ import annotations

from datetime import date
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from falcon.core import config

Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Percent = Annotated[float, Field(ge=0, lt=100)]
Rates = Annotated[dict[date, Percent], Field(min_length=1)]


class PaperConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    check_seconds: Positive
    max_quote_age_minutes: Positive
    slippage_pct: Percent
    max_volume_share_pct: Annotated[float, Field(gt=0, le=100)]
    reentry_wait_minutes: Annotated[float, Field(ge=0)]
    max_entries_per_stock_a_day: Annotated[int, Field(ge=1)]

    brokerage_per_order: Annotated[float, Field(ge=0)]
    gst_pct: Percent
    sebi_pct: Percent
    stamp_pct: Percent
    stt_sell_pct: Rates
    exchange_pct: Rates


def load() -> PaperConfig:
    return config.load("paper", PaperConfig)
