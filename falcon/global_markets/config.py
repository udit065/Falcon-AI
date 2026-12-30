from __future__ import annotations

from datetime import date, time
from functools import cached_property
from typing import Annotated, Self
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from falcon.core.config import load as load_config

Positive = Annotated[float, Field(gt=0)]
Count = Annotated[int, Field(gt=0)]
Share = Annotated[float, Field(gt=0, le=1)]
Exposure = dict[str, Annotated[float, Field(ge=-1, le=1)]]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Instrument(_Model):
    key: Annotated[str, Field(pattern=r"^GLOBAL_(INDEX|INDICATOR)\|")]
    label: str
    zone: str
    closes: time

    @field_validator("zone")
    @classmethod
    def _known(cls, zone: str) -> str:
        ZoneInfo(zone)
        return zone


class Driver(_Model):
    """Either market prices, whose move is in percent, or a rate, whose move is in points."""

    label: str
    instruments: tuple[str, ...] = ()
    macro: str | None = None

    @model_validator(mode="after")
    def _one_kind(self) -> Self:
        if bool(self.instruments) == bool(self.macro):
            raise ValueError("A driver needs either instruments or a macro series.")
        return self


class Exposures(_Model):
    market: Exposure = {}
    sectors: dict[str, Exposure] = {}
    stocks: dict[str, Exposure] = {}


class GlobalConfig(_Model):
    """Every number is provisional. See config/global_markets.yaml for what each one means."""

    instruments: dict[str, Instrument] = {}
    close_delay_minutes: Annotated[int, Field(ge=0)] = 30
    drivers: dict[str, Driver] = {}
    history_days: Count = 130
    usual_sessions: Count = 60
    min_sessions: Annotated[int, Field(ge=10)] = 30
    trend_sessions: Count = 5
    last_move_weight: Share = 0.6
    full_move: Positive = 1.5
    shock_moves: Positive = 3
    max_age_hours: Positive = 100
    max_daily_move_pct: Positive = 25
    max_daily_move_points: Positive = 1
    min_known: Share = 0.6
    neutral_below: Share = 0.15
    exposure: Exposures = Exposures()
    fed_decisions_until: date | None = None
    fed_decisions: tuple[date, ...] = ()
    recent_change_days: Count = 5
    macro_history_days: Count = 900
    macro_max_age_days: dict[str, Count] = {}
    request_timeout_seconds: Positive = 20

    @model_validator(mode="after")
    def _check(self) -> Self:
        for name, driver in self.drivers.items():
            if missing := set(driver.instruments) - set(self.instruments):
                raise ValueError(f"Driver {name} uses unknown instruments: {sorted(missing)}.")
        lines = {"market": self.exposure.market, **self.exposure.sectors, **self.exposure.stocks}
        for name, line in lines.items():
            if unknown := set(line) - set(self.drivers):
                raise ValueError(f"Exposure of {name} names unknown drivers: {sorted(unknown)}.")
            if line and abs(sum(map(abs, line.values())) - 1) > 1e-9:
                raise ValueError(f"The exposure sizes of {name} must add up to 1.")
        return self

    def exposure_of(self, symbol: str, sector: str | None) -> tuple[str, Exposure]:
        """The most specific line there is, and whose line it is."""
        if symbol in self.exposure.stocks:
            return symbol, self.exposure.stocks[symbol]
        if sector in self.exposure.sectors:
            return str(sector), self.exposure.sectors[str(sector)]
        return "market", self.exposure.market


class _Group(BaseModel):
    stocks: tuple[str, ...] = ()


class SectorGroups(BaseModel):
    """The grouping in config/sector.yaml, so that a stock has one sector everywhere."""

    sectors: dict[str, _Group] = {}

    @cached_property
    def by_symbol(self) -> dict[str, str]:
        return {symbol: name for name, group in self.sectors.items() for symbol in group.stocks}


def load() -> GlobalConfig:
    return load_config("global_markets", GlobalConfig)


def load_sectors() -> SectorGroups:
    return load_config("sector", SectorGroups)
