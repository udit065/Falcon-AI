from __future__ import annotations

from datetime import date, time
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from falcon.core import config

Positive = Annotated[float, Field(gt=0)]
Share = Annotated[float, Field(ge=0, le=1)]
Percent = Annotated[float, Field(ge=0, le=100)]
Count = Annotated[int, Field(gt=0)]
Rates = Annotated[dict[date, Percent], Field(min_length=1)]


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ExitRule(Settings):
    """Stop and target are set from the entry premium. One R is the entry less the stop."""

    stop_pct: Annotated[float, Field(gt=0, lt=100)]
    target_r: Positive
    holding_days: Count  # calendar days


class PortfolioConfig(Settings):
    capital: Positive = 5_000_000
    risk_per_trade_pct: Annotated[float, Field(gt=0, le=100)] = 1
    max_daily_loss_pct: Annotated[float, Field(gt=0, le=100)] = 2
    max_open_positions: Count = 5
    max_volume_share_pct: Annotated[float, Field(gt=0, le=100)] = 2


class ValidationConfig(Settings):
    train_days: Count = 60
    test_days: Count = 20
    gap_days: Annotated[int, Field(ge=0)] = 5
    holdout_share: Annotated[float, Field(gt=0, lt=1)] = 0.2
    min_train_trades: Annotated[int, Field(ge=2)] = 20
    min_test_trades: Annotated[int, Field(ge=2)] = 100
    min_holdout_trades: Annotated[int, Field(ge=2)] = 30
    simulations: Annotated[int, Field(ge=100)] = 2000
    block_days: Count = 5
    confidence: Annotated[float, Field(gt=0.5, lt=1)] = 0.95
    stress_slippage: Annotated[float, Field(ge=1)] = 2
    seed: int = 23


class BacktestConfig(Settings):
    """See config/backtest.yaml for what each value means."""

    scan_times: Annotated[tuple[time, ...], Field(min_length=1)] = (time(10, 15), time(14, 15))
    entry_delay_minutes: Annotated[int, Field(ge=5, multiple_of=5)] = 5
    entry_window_minutes: Count = 15
    max_chase_pct: Percent = 2
    max_quote_age_minutes: Positive = 15
    slippage_pct: Percent = 0.5
    assumed_spread_pct: Annotated[float, Field(gt=0, lt=100)] = 2.0
    expiry_exit_days: Annotated[int, Field(ge=0)] = 4
    exits: Annotated[dict[str, ExitRule], Field(min_length=1)] = {
        "standard": ExitRule(stop_pct=30, target_r=2, holding_days=3)
    }
    portfolio: PortfolioConfig = PortfolioConfig()
    min_scores: Annotated[tuple[Share, ...], Field(min_length=1)] = (0.25, 0.45, 0.65)
    min_leads: Annotated[tuple[Share, ...], Field(min_length=1)] = (0.10,)
    min_coverage: Share = 0.5
    validation: ValidationConfig = ValidationConfig()

    brokerage_per_order: Annotated[float, Field(ge=0)] = 20
    gst_pct: Percent = 18
    sebi_pct: Percent = 0.0001
    stamp_pct: Percent = 0.003
    stt_sell_pct: Rates = {date(2023, 4, 1): 0.0625, date(2024, 10, 1): 0.1, date(2026, 4, 1): 0.15}
    exchange_pct: Rates = {
        date(2023, 4, 1): 0.0495, date(2024, 10, 1): 0.03503, date(2026, 3, 1): 0.03553,
    }  # fmt: skip

    @model_validator(mode="after")
    def _gap_covers_a_trade(self) -> Self:
        if self.entry_window_minutes < self.entry_delay_minutes:
            raise ValueError("The entry window must be at least as long as the entry delay.")
        # Five trading days are seven calendar days.
        longest = max(rule.holding_days for rule in self.exits.values())
        if self.validation.gap_days * 7 / 5 < longest:
            raise ValueError("gap_days must cover the longest holding time, or tests overlap.")
        return self

    @property
    def standard_exit(self) -> str:
        return next(iter(self.exits))


def load() -> BacktestConfig:
    return config.load("backtest", BacktestConfig)
