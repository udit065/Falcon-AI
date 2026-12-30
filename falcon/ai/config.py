from __future__ import annotations

from datetime import time
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from falcon.core import config

Count = Annotated[int, Field(gt=0)]
Positive = Annotated[float, Field(gt=0)]
Share = Annotated[float, Field(gt=0, lt=1)]


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ValidationConfig(Settings):
    train_days: Count = 60
    test_days: Count = 10
    holdout_share: Share = 0.2
    inner_blocks: Annotated[int, Field(ge=2)] = 3
    min_test_samples: Annotated[int, Field(ge=2)] = 500
    min_test_blocks: Annotated[int, Field(ge=2)] = 8
    min_holdout_samples: Annotated[int, Field(ge=2)] = 150
    min_winning_folds: Annotated[float, Field(ge=0, le=1)] = 0.6
    simulations: Annotated[int, Field(ge=100)] = 2000
    block_days: Count = 5
    confidence: Annotated[float, Field(gt=0.5, lt=1)] = 0.95
    bins: Annotated[int, Field(ge=2)] = 5
    max_calibration_error: Share = 0.05
    max_holdout_error: Share = 0.10
    seed: int = 17


class AiConfig(Settings):
    """See config/ai.yaml for what each value means."""

    scan_times: Annotated[tuple[time, ...], Field(min_length=1)] = (
        time(10, 30), time(12, 30), time(14, 15),
    )  # fmt: skip
    threads: Annotated[int, Field(ge=0)] = 0
    max_price_age_minutes: Positive = 30
    max_model_age_days: Positive = 120
    full_lean: Share = 0.30
    neutral_below: Share = 0.03
    validation: ValidationConfig = ValidationConfig()


def load() -> AiConfig:
    return config.load("ai", AiConfig)
