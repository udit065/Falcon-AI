"""Turns stored closes and figures into the moves that matter for India at one moment."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any

import numpy as np

from falcon.contracts import DataStatus, ExternalItem, Provenance
from falcon.core.clock import IST
from falcon.core.external import external_data
from falcon.global_markets.config import Driver, GlobalConfig
from falcon.global_markets.sources import CLOSE, MACRO, NEW_YORK


@dataclass(frozen=True)
class Problem:
    status: DataStatus
    why: str


@dataclass(frozen=True)
class Reading:
    """One driver. `signal` runs from -1 to 1 and says how far it moved for its own habits."""

    label: str
    move: float
    trend: float
    unit: str
    times_usual: float
    signal: float
    provenance: tuple[Provenance, ...] = field(repr=False)

    def say(self, sessions: int) -> str:
        def show(value: float) -> str:
            return f"{value * 100:+.0f} basis points" if self.unit == "points" else f"{value:+.1f}%"

        return f"{self.label}: {show(self.move)} last session, {show(self.trend)} in {sessions}."


@dataclass(frozen=True)
class World:
    drivers: dict[str, Reading | Problem]
    policy: tuple[str, ...]  # rates and inflation, as context
    events: tuple[str, ...]  # decisions made in the last days or due by the next session
    missing: tuple[str, ...]
    figures: dict[str, Any]


def read(data: Any, as_of: datetime, config: GlobalConfig) -> World:
    source = external_data(data)
    since = as_of - timedelta(days=config.history_days)
    prices: dict[str, list[ExternalItem]] = defaultdict(list)
    # Closes are not revised, so history that was loaded later may be used for an earlier day.
    for item in source.external(CLOSE, None, as_of, since, backfilled=True):
        prices[str(item.payload.get("instrument"))].append(item)
    figures: dict[str, list[ExternalItem]] = defaultdict(list)
    past = as_of - timedelta(days=config.macro_history_days)
    for item in source.external(MACRO, None, as_of, past):
        figures[str(item.payload.get("series"))].append(item)
    drivers = {
        name: _driver(driver, prices, figures, as_of, config)
        for name, driver in config.drivers.items()
    }
    policy, events, missing, numbers = _policy(figures, as_of, config)
    return World(drivers, policy, events, missing, numbers)


def _driver(
    driver: Driver, prices: dict[str, list[ExternalItem]], figures: dict[str, list[ExternalItem]],
    as_of: datetime, config: GlobalConfig,
) -> Reading | Problem:  # fmt: skip
    if driver.macro:
        days = config.macro_max_age_days.get(driver.macro, 6)
        items = figures.get(driver.macro, [])
        return _series(driver.label, items, "points", timedelta(days=days), as_of, config)
    fresh = timedelta(hours=config.max_age_hours)
    found = [
        _series(config.instruments[n].label, prices.get(n, []), "percent", fresh, as_of, config)
        for n in driver.instruments
    ]
    good = [r for r in found if isinstance(r, Reading)]
    if len(good) * 2 <= len(found):
        bad = [r for r in found if isinstance(r, Problem)]
        # STALE only when that is the whole story; a gap is the more serious answer.
        same = len({r.status for r in bad}) == 1
        status = bad[0].status if same else DataStatus.UNKNOWN
        return Problem(status, "; ".join(r.why for r in bad))
    if len(found) == 1:
        return Reading(
            driver.label, good[0].move, good[0].trend, good[0].unit, good[0].times_usual,
            good[0].signal, good[0].provenance,
        )  # fmt: skip

    def mean(name: str) -> float:
        return sum(getattr(r, name) for r in good) / len(good)

    return Reading(
        driver.label, mean("move"), mean("trend"), "percent", mean("times_usual"), mean("signal"),
        tuple(p for r in good for p in r.provenance),
    )  # fmt: skip


def _series(
    label: str, items: Sequence[ExternalItem], unit: str, max_age: timedelta, as_of: datetime,
    config: GlobalConfig,
) -> Reading | Problem:  # fmt: skip
    points = unit == "points"
    name = "value" if points else "close"
    by_day = {str(i.payload.get("period" if points else "day")): i for i in items}
    ordered = [by_day[day] for day in sorted(by_day)]
    if not ordered:
        return Problem(DataStatus.UNKNOWN, f"{label}: no data")
    newest = ordered[-1].provenance
    if any(i.provenance.status is not DataStatus.VALID for i in ordered[-config.trend_sessions :]):
        return Problem(DataStatus.CONFLICTING, f"{label}: the source marked it as doubtful")
    if as_of - newest.data_ts > max_age:
        seen = newest.data_ts.astimezone(IST)
        return Problem(DataStatus.STALE, f"{label}: the newest is from {seen:%d %b}")
    values = np.array([float(i.payload[name]) for i in ordered])
    if not points and (values <= 0).any():
        return Problem(DataStatus.CONFLICTING, f"{label}: a price of 0 or less")
    moves = np.diff(values) if points else np.diff(np.log(values))
    if len(moves) <= max(config.min_sessions, config.trend_sessions):
        return Problem(DataStatus.UNKNOWN, f"{label}: only {len(values)} sessions of history")
    limit = config.max_daily_move_points if points else math.log1p(config.max_daily_move_pct / 100)
    if (np.abs(moves) > limit).any():
        return Problem(DataStatus.CONFLICTING, f"{label}: a move too large to be true")
    usual = float(np.std(moves[-1 - config.usual_sessions : -1]))
    if usual <= 1e-9:
        return Problem(DataStatus.CONFLICTING, f"{label}: the price never moves")
    last, trend = float(moves[-1]), float(moves[-config.trend_sessions :].sum())
    weight = config.last_move_weight
    size = weight * last / usual + (1 - weight) * trend / (usual * math.sqrt(config.trend_sessions))

    def shown(move: float) -> float:
        return move if points else math.expm1(move) * 100

    return Reading(
        label, shown(last), shown(trend), unit, last / usual, math.tanh(size / config.full_move),
        (newest,),
    )  # fmt: skip


# Central banks and inflation: context, because what the market expected is not known here.


def _policy(
    figures: dict[str, list[ExternalItem]], as_of: datetime, config: GlobalConfig
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], dict[str, Any]]:
    said: list[str] = []
    events: list[str] = []
    missing: list[str] = []
    numbers: dict[str, Any] = {}
    today = as_of.astimezone(IST).date()
    names = {
        "fed_upper": "The US Federal Reserve's rate (top of its range)",
        "ecb_deposit": "The European Central Bank's deposit rate",
    }
    for series, label in names.items():
        rows = _by_period(figures.get(series, []))
        if not rows or (today - date.fromisoformat(rows[-1][0])).days > _age(config, series):
            missing.append(label)
            continue
        value = rows[-1][1]
        numbers[series] = value
        # The first day of the present rate, or None when it is older than what is stored.
        changed = next(
            (i for i in range(len(rows) - 1, 0, -1) if rows[i - 1][1] != value), None
        )
        if changed is None:
            said.append(f"{label} is {value:g}%, unchanged since at least {rows[0][0]}.")
            continue
        day, before = date.fromisoformat(rows[changed][0]), rows[changed - 1][1]
        text = f"{label} went from {before:g}% to {value:g}% on {day:%d %b %Y}."
        numbers[f"{series}_changed"] = str(day)
        (events if (today - day).days <= config.recent_change_days else said).append(text)
    prices = dict(_by_period(figures.get("us_cpi", [])))
    year_ago = {m: f"{int(m[:4]) - 1}{m[4:]}" for m in prices}
    inflation = [
        (m, (prices[m] / prices[year_ago[m]] - 1) * 100) for m in sorted(prices)
        if prices.get(year_ago[m])
    ]  # fmt: skip
    newest = date.fromisoformat(f"{inflation[-1][0]}-28") if inflation else None
    if newest is None or (today - newest).days > _age(config, "us_cpi"):
        missing.append("US inflation")
    else:
        month, rate = inflation[-1]
        numbers["us_inflation_pct"], numbers["us_inflation_month"] = round(rate, 1), month
        text = f"US inflation was {rate:.1f}% in {newest:%B %Y}"
        if len(inflation) > 1:
            text += f", after {inflation[-2][1]:.1f}% in the reading before"
        said.append(f"{text}.")
    missing.append("India's inflation and the RBI's rate (no permitted automatic source)")
    if config.fed_decisions_until is None or today > config.fed_decisions_until:
        missing.append("The dates of US Federal Reserve decisions")
    for day in config.fed_decisions:
        due = datetime.combine(day, time(14), NEW_YORK)
        if as_of < due <= as_of + timedelta(days=2):
            when = f"{due.astimezone(IST):%d %b %H:%M} IST"
            events.append(f"The US Federal Reserve announces its rate at {when}.")
    return tuple(said), tuple(events), tuple(missing), numbers


def _by_period(items: Sequence[ExternalItem]) -> list[tuple[str, float]]:
    return sorted({str(i.payload["period"]): float(i.payload["value"]) for i in items}.items())


def _age(config: GlobalConfig, series: str) -> int:
    return config.macro_max_age_days.get(series, 10)
