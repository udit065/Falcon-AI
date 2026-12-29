from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from falcon.core import config

Points = Annotated[float, Field(ge=0, le=100)]


class PipelineConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    watch_min_score: Points = 25
    watch_min_lead: Points = 10
    watch_min_coverage: Points = 50
    price_max_age_seconds: Annotated[float, Field(gt=0)] = 600
    signal_valid_minutes: Annotated[float, Field(gt=0)] = 15
    workers: Annotated[int, Field(ge=0, le=32)] = 0


def load() -> PipelineConfig:
    return config.load("pipeline", PipelineConfig)
