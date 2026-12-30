from __future__ import annotations

from enum import StrEnum
from functools import cached_property
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from falcon.core.config import load as load_config
from falcon.news.words import Words

Positive = Annotated[float, Field(gt=0)]
Count = Annotated[int, Field(gt=0)]
Share = Annotated[float, Field(gt=0, le=1)]
Effect = Annotated[float, Field(ge=-1, le=1)]
Phrases = tuple[str, ...]


class Impact(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    def step(self, by: int) -> Impact:
        order = list(Impact)
        return order[min(max(order.index(self) + by, 0), len(order) - 1)]


class Duration(StrEnum):
    IMMEDIATE = "IMMEDIATE"
    INTRADAY = "INTRADAY"
    MULTI_SESSION = "MULTI_SESSION"


class Turn(StrEnum):
    """Which way the headline points: worse is what `effect` describes, better the opposite."""

    WORSE = "WORSE"
    BETTER = "BETTER"
    NEUTRAL = "NEUTRAL"


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Effects(_Model):
    market: Effect = 0.0
    sectors: dict[str, Effect] = {}
    stocks: dict[str, Effect] = {}

    def on(self, symbol: str, sector: str | None) -> float:
        return self.stocks.get(symbol, self.sectors.get(sector or "", self.market))


class Topic(_Model):
    label: str
    words: Phrases
    also: tuple[Phrases, ...] = ()
    worse: Phrases = ()
    better: Phrases = ()
    usual: Turn = Turn.NEUTRAL
    impact: Impact = Impact.MEDIUM
    duration: Duration = Duration.INTRADAY
    effect: Effects = Effects()


class CompanyWords(_Model):
    positive: dict[Impact, Phrases] = {}
    negative: dict[Impact, Phrases] = {}


class NewsConfig(_Model):
    """Every number is provisional. See config/news.yaml for what each one means."""

    lookback_days: Count = 7
    refresh_minutes: Annotated[float, Field(ge=15)] = 60
    max_check_age_minutes: Positive = 120
    same_story: Share = 0.5
    same_story_hours: Positive = 48
    round_up_from: Annotated[int, Field(ge=2)] = 4
    round_up_factor: Share = 0.3
    official: tuple[str, ...] = ()
    trusted: tuple[str, ...] = ()
    verified_outlets: Annotated[int, Field(ge=2)] = 2
    raise_impact_outlets: Annotated[int, Field(ge=2)] = 5
    unverified_factor: Share = 0.5
    impact_weight: dict[Impact, Share] = {
        Impact.LOW: 0.1, Impact.MEDIUM: 0.3, Impact.HIGH: 0.6, Impact.CRITICAL: 1.0,
    }  # fmt: skip
    immediate_hours: Positive = 2
    multi_session_days: Count = 3
    end_weight: Share = 0.4
    neutral_below: Share = 0.12
    conflict_from: Share = 0.2
    worse: Phrases = ()
    better: Phrases = ()
    denial: Phrases = ()
    unsure: Phrases = ()
    critical: Phrases = ()
    topics: dict[str, Topic] = {}
    company: CompanyWords = CompanyWords()
    upstox_page_size: Annotated[int, Field(gt=0, le=100)] = 100
    upstox_max_pages: Annotated[int, Field(gt=0, le=100)] = 20
    gdelt_seconds_between: Annotated[float, Field(ge=5)] = 6
    gdelt_timespan: Annotated[str, Field(pattern=r"^\d+(min|h|d)$")] = "12h"
    gdelt_records: Annotated[int, Field(gt=0, le=250)] = 250
    gdelt_queries: tuple[str, ...] = ()
    request_timeout_seconds: Positive = 30

    @model_validator(mode="after")
    def _check(self) -> Self:
        if set(self.impact_weight) != set(Impact):
            raise ValueError("Each impact needs a weight.")
        _ = self.lists  # A word list that cannot be read must fail at the start.
        return self

    @cached_property
    def lists(self) -> dict[str, Words]:
        """Every word list, ready to match."""
        out = {
            name: Words(getattr(self, name))
            for name in ("worse", "better", "denial", "unsure", "critical")
        }
        for name, topic in self.topics.items():
            out[f"{name}.words"] = Words(topic.words)
            out[f"{name}.worse"] = Words(topic.worse) if topic.worse else out["worse"]
            out[f"{name}.better"] = Words(topic.better) if topic.better else out["better"]
            for i, also in enumerate(topic.also):
                out[f"{name}.also.{i}"] = Words(also)
        for side in ("positive", "negative"):
            for impact, phrases in getattr(self.company, side).items():
                out[f"{side}.{impact}"] = Words(phrases)
        return out


def load() -> NewsConfig:
    return load_config("news", NewsConfig)
