"""Settings for this package. The reasons are beside the values in config/learning.yaml."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from falcon.core import config

Several = Annotated[int, Field(ge=2)]


class LearningConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    min_trades: Several
    min_weeks: Several
    min_group_trades: Several
    confidence: Annotated[float, Field(ge=0.5, lt=1)]
    recent_weeks: Several
    score_band: Annotated[int, Field(ge=1, le=100)]
    follow_bars: Annotated[int, Field(ge=1)]
    follow_max_days: Annotated[int, Field(ge=1)]


def load() -> LearningConfig:
    return config.load("learning", LearningConfig)
