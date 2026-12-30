from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

from falcon.contracts import Decision
from falcon.core import config


class TelegramConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    send: tuple[Decision, ...] = (Decision.BUY_CE, Decision.BUY_PE, Decision.EXIT)
    include_watch: bool = False
    poll_seconds: Annotated[float, Field(ge=5)] = 30
    max_lines: Annotated[int, Field(ge=1, le=15)] = 5

    @field_validator("send")
    @classmethod
    def _known(cls, value: tuple[Decision, ...]) -> tuple[Decision, ...]:
        if {Decision.WATCH, Decision.NO_TRADE} & set(value):
            raise ValueError("Use include_watch for WATCH. NO TRADE is never sent.")
        return value

    @property
    def decisions(self) -> tuple[Decision, ...]:
        return (*self.send, Decision.WATCH) if self.include_watch else self.send


def load() -> TelegramConfig:
    return config.load("telegram", TelegramConfig)
