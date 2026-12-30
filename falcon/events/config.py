from __future__ import annotations

from functools import cache
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from falcon.core import config
from falcon.events.kinds import EventType

Positive = Annotated[float, Field(gt=0)]
Count = Annotated[int, Field(gt=0)]
Share = Annotated[float, Field(gt=0, le=1)]


class EventsConfig(BaseModel):
    """Most numbers are provisional. See config/events.yaml for what each one means."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_check_age_days: Positive = 4
    max_news_age_hours: Positive = 24
    risk_days: Annotated[int, Field(ge=0)] = 3
    lookahead_days: Count = 14
    min_dividend_pct: Annotated[float, Field(ge=0)] = 2.0
    recent_days: Count = 7
    fresh_sessions: Count = 3
    usual_move_sessions: Annotated[int, Field(ge=10)] = 20
    full_reaction: Positive = 2.0
    min_reaction: Share = 0.5
    unverified_factor: Share = 0.5
    max_shared_stocks: Count = 2
    upcoming_factor: Share = 0.5
    weights: dict[EventType, Share] = {}


@cache
def load() -> EventsConfig:
    return config.load("events", EventsConfig)
