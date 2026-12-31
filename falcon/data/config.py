from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from falcon.core import config

Positive = Annotated[float, Field(gt=0)]
Count = Annotated[int, Field(gt=0)]


class DataConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    requests_per_second: Annotated[int, Field(gt=0, le=50)] = 40
    requests_per_minute: Annotated[int, Field(gt=0, le=500)] = 450
    requests_per_30_minutes: Annotated[int, Field(gt=0, le=2000)] = 1900
    # What all programs other than `falcon.data live` may use of those together: around the
    # market's hours, on nights and weekends, and while `live` runs. The rest is kept for the
    # live prices and option chains.
    background_requests_per_30_minutes: Count = 1400
    background_requests_market_closed: Count = 1800
    background_requests_beside_live: Count = 600
    request_timeout_seconds: Positive = 15
    request_attempts: Count = 5

    quote_max_age_seconds: Positive = 120
    chain_max_age_seconds: Positive = 900
    chain_refresh_seconds: Positive = 600
    # With this many days left or fewer, the expiry after the nearest one is refreshed too.
    next_chain_days: Annotated[int, Field(ge=0)] = 12

    five_minute_history_days: Count = 180
    daily_history_days: Count = 1100
    # Days fetched again on every update, to catch exchange corrections and price adjustments.
    overlap_days: Count = 5

    # The best clocks still disagree a little; anything further ahead is a bad timestamp.
    clock_tolerance_seconds: Positive = 5
    # Two sources that differ by more than this (percent) are logged as a conflict.
    conflict_pct: Positive = 0.25

    # Indices stored for context only, never traded. Read by the sector and regime engines.
    context_indices: tuple[Annotated[str, Field(pattern=r"^NSE_INDEX\|")], ...] = ()

    feed_max_instruments: Annotated[int, Field(gt=0, le=1500)] = 1500
    # Silence this long while the market is open means the connection is dead.
    feed_idle_seconds: Positive = 20
    feed_backoff_max_seconds: Positive = 60
    # Late trades still count for this long after a bar ends.
    bar_grace_seconds: Positive = 3
    quote_snapshot_seconds: Positive = 60


def load() -> DataConfig:
    return config.load("data", DataConfig)
