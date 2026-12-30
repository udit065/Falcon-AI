from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from falcon.core import config


class StartConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    # The engines read 5-minute bars, so a scan more often than that sees nothing new.
    scan_every_minutes: Annotated[int, Field(ge=5, le=60, multiple_of=5)] = 10
    scan_delay_seconds: Annotated[float, Field(ge=0, le=240)] = 45


def load() -> StartConfig:
    return config.load("start", StartConfig)
