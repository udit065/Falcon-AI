from __future__ import annotations

from datetime import date, time
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from falcon.core import config
from falcon.management import ManagementConfig
from falcon.management import load as load_management
from falcon.risk.config import load as load_risk

Positive = Annotated[float, Field(gt=0)]
Share = Annotated[float, Field(ge=0, le=1)]
Percent = Annotated[float, Field(ge=0, le=100)]
Count = Annotated[int, Field(gt=0)]
Rates = Annotated[dict[date, Percent], Field(min_length=1)]


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ExitRule(Settings):
    """What to change in the paper trading exits. Nothing set means exactly those."""

    stop_scale: Annotated[float, Field(gt=0, le=2)] = 1  # times the plan's distance to the stop
    booked_after_target: tuple[Share, Share, Share] | None = None
    trail_r: Positive | None = None
    holding_days: Count | None = None  # calendar days

    def management(self, live: ManagementConfig) -> ManagementConfig:
        changes = self.model_dump(exclude={"stop_scale"}, exclude_none=True)
        return ManagementConfig(**{**live.model_dump(), **changes})


class PortfolioConfig(Settings):
    """The limits of the live risk engine that size and count trades. Its sector, correlation,
    drawdown and stress limits are not simulated."""

    capital: Positive = 5_000_000
    risk_per_trade_pct: Annotated[float, Field(gt=0, le=100)] = 1
    max_daily_loss_pct: Annotated[float, Field(gt=0, le=100)] = 2
    max_open_positions: Count = 5
    max_premium_deployed_pct: Annotated[float, Field(gt=0, le=100)] = 20
    max_stock_premium_pct: Annotated[float, Field(gt=0, le=100)] = 5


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


class EarlyLook(Settings):
    """What `past` loads before everything else."""

    stocks: Annotated[tuple[str, ...], Field(min_length=1)]
    first_expiry: date
    last_expiry: date


class SpreadConfig(Settings):
    """The bid/ask spread to assume where none was recorded."""

    by_lots: dict[Annotated[int, Field(ge=0)], Annotated[float, Field(gt=0, lt=100)]] = {0: 2.0}
    lower: Annotated[float, Field(gt=0, le=1)] = 0.75
    higher: Annotated[float, Field(ge=1)] = 1.4
    opening_minutes: Annotated[int, Field(ge=0)] = 15
    opening_times: Annotated[float, Field(ge=1)] = 2

    @model_validator(mode="after")
    def _starts_at_zero(self) -> Self:
        if 0 not in self.by_lots:
            raise ValueError("by_lots must say what an option has that traded less: start at 0.")
        if max(self.by_lots.values()) * self.opening_times * self.higher >= 200:
            raise ValueError("A spread of 200% or more would leave no bid.")
        return self

    def percent(self, lots: float, minutes: float) -> float:
        """In % of the premium. `lots` traded, `minutes` since the market opened."""
        found = self.by_lots[max(least for least in self.by_lots if least <= lots)]
        return found * (self.opening_times if minutes < self.opening_minutes else 1)


class BacktestConfig(Settings):
    """See config/backtest.yaml for what each value means."""

    scan_times: Annotated[tuple[time, ...], Field(min_length=1)] = (time(10, 30), time(14, 15))
    entry_delay_minutes: Annotated[int, Field(ge=5, multiple_of=5)] = 5
    entry_window_minutes: Count = 15
    max_quote_age_minutes: Positive = 15
    slippage_pct: Percent = 0.5
    assumed_spread: SpreadConfig = SpreadConfig()
    exits: Annotated[dict[str, ExitRule], Field(min_length=1)] = {
        "standard": ExitRule()
    }
    management: ManagementConfig = ManagementConfig()
    portfolio: PortfolioConfig = PortfolioConfig()
    max_volume_share_pct: Annotated[float, Field(gt=0, le=100)] = 2
    min_scores: Annotated[tuple[Share, ...], Field(min_length=1)] = (0.25, 0.45, 0.65)
    min_leads: Annotated[tuple[Share, ...], Field(min_length=1)] = (0.10,)
    min_coverage: Share = 0.5
    validation: ValidationConfig = ValidationConfig()
    early_look: EarlyLook | None = None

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
        longest = max(
            rule.management(self.management).holding_days for rule in self.exits.values()
        )
        if self.validation.gap_days * 7 / 5 < longest:
            raise ValueError("gap_days must cover the longest holding time, or tests overlap.")
        return self

    @property
    def standard_exit(self) -> str:
        return next(iter(self.exits))


def load() -> BacktestConfig:
    """With the exit rules of config/management.yaml and the limits of config/risk.yaml."""
    limits = load_risk()
    portfolio = PortfolioConfig(**{n: getattr(limits, n) for n in PortfolioConfig.model_fields})
    own = config.load("backtest", BacktestConfig).model_dump()
    return BacktestConfig(**{**own, "portfolio": portfolio, "management": load_management()})
