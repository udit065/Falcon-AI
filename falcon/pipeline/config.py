from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from falcon.core import config


class PipelineConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    price_max_age_seconds: Annotated[float, Field(gt=0)] = 600
    workers: Annotated[int, Field(ge=0, le=32)] = 0


def load() -> PipelineConfig:
    return config.load("pipeline", PipelineConfig)
