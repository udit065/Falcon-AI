"""Reads the four sides of the market regime: direction, volatility, risk appetite, events.

They are separate because they can occur together: a market can be bullish, volatile and
event-driven at once. A side without data is UNKNOWN.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np

from falcon.contracts import DataStatus
from falcon.core.clock import IST
from falcon.regime.config import RegimeConfig
from falcon.sector.series import Problem, Series, possibly_missing
from falcon.sector.strength import daily_move, relative, trend
from falcon.sector.view import MarketView

UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class Breadth:
    above_average: float  # share of stocks above their own average
    advances: int
    declines: int
    counted: int
    listed: int


@dataclass(frozen=True)
class Regime:
    direction: str
    volatility: str
    risk: str
    event_driven: bool | None
    score: float
    strength: float
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    metrics: dict[str, Any]
    used: tuple[Series, ...] = field(repr=False)

    @property
    def labels(self) -> list[str]:
        volatility = {"HIGH": "HIGH VOLATILITY", "LOW": "LOW VOLATILITY"}.get(self.volatility)
        risk = self.risk if self.risk in ("RISK-ON", "RISK-OFF") else None
        event = "EVENT-DRIVEN" if self.event_driven else None
        return [x for x in (self.direction, volatility, risk, event) if x]


def breadth(view: MarketView, cfg: RegimeConfig) -> Breadth | Problem:
    """Over the F&O stocks, not the whole exchange."""
    n = cfg.breadth_average_sessions
    above = ups = downs = counted = 0
    for stock in view.stocks:
        series = view.series(stock.instrument_key)
        if isinstance(series, Problem) or len(series) < n:
            continue
        counted += 1
        above += series.last > float(series.closes[-n:].mean())
        ups += series.last > series.closes[-2]
        downs += series.last < series.closes[-2]
    listed = len(view.stocks)
    if counted < max(cfg.min_breadth_stocks, cfg.min_breadth_share * listed):
        return Problem(DataStatus.UNKNOWN, f"prices for {counted} of {listed} F&O stocks")
    return Breadth(float(above / counted), int(ups), int(downs), counted, listed)


def percentile(history: Sequence[float], value: float) -> float:
    """Share of the past at or below `value`; ties count half, so a flat history gives 50."""
    past = np.asarray(history, dtype=float)
    return float((past < value).mean() + (past == value).mean() / 2) * 100


def realised(closes: np.ndarray, sessions: int) -> np.ndarray:
    """Yearly volatility in percent over each run of `sessions` daily moves."""
    moves = np.diff(np.log(closes))
    if len(moves) < sessions:
        return np.array([])
    runs = np.lib.stride_tricks.sliding_window_view(moves, sessions)
    return runs.std(axis=1) * math.sqrt(252) * 100


def upcoming(cfg: RegimeConfig, today: date) -> tuple[str, ...] | None:
    """Events today or on the next weekday. None outside the dates that the list covers."""
    if not (cfg.events_from and cfg.events_until and cfg.events_from <= today <= cfg.events_until):
        return None
    following = today + timedelta(days=1)
    while following.weekday() >= 5:
        following += timedelta(days=1)
    return tuple(f"{e.name} on {e.date:%d %b}" for e in cfg.events if today <= e.date <= following)


def read(view: MarketView, cfg: RegimeConfig) -> Regime | Problem:
    nifty = view.benchmark
    if isinstance(nifty, Problem):
        return nifty
    sectors_cfg = view.config
    nifty_trend = trend(nifty, sectors_cfg.trend_sessions)
    if nifty_trend is None:
        return Problem(DataStatus.UNKNOWN, f"{nifty.name}: too little history")
    warnings: list[str] = []
    used = [nifty]
    gap = possibly_missing(nifty, view.as_of)
    if gap:
        warnings.append(gap)

    def series(key: str, sessions: int | None = None) -> Series | None:
        found = view.series(key, sessions)
        if isinstance(found, Problem):
            warnings.append(f"{found.why}.")
            return None
        used.append(found)
        return found

    # Direction
    parts: dict[str, float | None] = {"nifty": nifty_trend}
    bank = series(cfg.bank_index)
    parts["bank_nifty"] = trend(bank, sectors_cfg.trend_sessions) if bank else None
    known = view.sectors
    rising = sum(r.trend > 0 for r in known.values())
    if len(known) >= cfg.min_sectors:
        parts["sectors"] = 2 * rising / len(known) - 1
    else:
        parts["sectors"] = None
        warnings.append(f"Only {len(known)} sectors could be read; {cfg.min_sectors} needed.")
    wide = breadth(view, cfg)
    if isinstance(wide, Problem):
        parts["breadth"] = parts["advance_decline"] = None
        warnings.append(f"Market breadth is UNKNOWN: {wide.why}.")
    else:
        parts["breadth"] = 2 * wide.above_average - 1
        moved = wide.advances + wide.declines
        parts["advance_decline"] = (wide.advances - wide.declines) / moved if moved else 0.0
    weights = cfg.direction_weights.model_dump()
    score = sum(weights[name] * (value or 0.0) for name, value in parts.items())
    direction = "SIDEWAYS"
    if abs(score) >= cfg.sideways_below:
        direction = "BULLISH" if score > 0 else "BEARISH"
    reasons = [_direction_reason(direction, score, nifty, sectors_cfg.trend_sessions)]
    if not isinstance(wide, Problem):
        reasons.append(
            f"{wide.above_average:.0%} of {wide.counted} F&O stocks are above their "
            f"{cfg.breadth_average_sessions}-day average; {wide.advances} up and "
            f"{wide.declines} down since the last close."
        )
    if parts["sectors"] is not None:
        reasons.append(f"{rising} of {len(known)} sectors are in an uptrend.")
    if parts["breadth"] is not None and parts["breadth"] * nifty_trend < 0:
        warnings.append("NIFTY and most stocks disagree on the direction.")

    # Volatility
    vix = series(cfg.vix, cfg.vix_sessions)
    level = rank = None
    source = None
    if vix and len(vix) >= cfg.min_vix_sessions:
        level, rank, source = vix.last, percentile(vix.closes, vix.last), "India VIX"
    elif vix:
        warnings.append(f"India VIX has only {len(vix)} sessions of history.")
    if rank is None:
        long = view.series(sectors_cfg.benchmark, cfg.vix_sessions)
        runs = realised(long.closes, cfg.realised_sessions) if isinstance(long, Series) else []
        if len(runs) >= cfg.min_vix_sessions:
            level, rank = float(runs[-1]), percentile(runs, runs[-1])
            source = "NIFTY's own movement"
    volatility = UNKNOWN
    if rank is not None:
        volatility = "NORMAL"
        if rank >= cfg.high_volatility_percentile:
            volatility = "HIGH"
        elif rank <= cfg.low_volatility_percentile:
            volatility = "LOW"
        reasons.append(
            f"Volatility is {volatility.lower()}: {source} at {level:.1f} is higher than on "
            f"{rank:.0f}% of the past year's days."
        )
    else:
        warnings.append("The volatility regime is UNKNOWN.")

    risk, risk_score, risk_parts = _risk(view, cfg, nifty, vix, series)
    if risk == UNKNOWN:
        warnings.append("Risk appetite is UNKNOWN: too few sectors to compare.")
    elif risk != "NEUTRAL":
        reasons.append(
            f"{risk.capitalize()}: cyclical sectors, mid caps and VIX lean that way together."
        )

    # Events
    shocks = []
    usual = daily_move(nifty.closes[-51:-1])
    move = math.log(nifty.closes[-1] / nifty.closes[-2])
    if usual > 1e-12 and abs(move) >= cfg.shock_moves * usual:
        shocks.append(f"NIFTY moved {math.expm1(move):+.1%}, {abs(move) / usual:.1f} times usual")
    vix_day = (vix.last / float(vix.closes[-2]) - 1) * 100 if vix and len(vix) > 1 else None
    if vix_day is not None and vix_day >= cfg.vix_shock_pct:
        shocks.append(f"India VIX rose {vix_day:.0f}%")
    listed = upcoming(cfg, view.as_of.astimezone(IST).date())
    if listed is None:
        warnings.append("The list of market events does not cover this date.")
    event_driven = True if shocks or listed else (None if listed is None else False)
    if listed:
        reasons.append(f"Event-driven: {'; '.join(listed)}.")
    if shocks:
        reasons.append(f"Event-driven: {'; '.join(shocks)} since the last close.")
    warnings.append("Not included yet: global markets and institutional flows are UNKNOWN.")

    strength = min(abs(score), 1.0)
    if volatility == "HIGH":
        strength *= cfg.high_volatility_factor
        warnings.append("High volatility: option premiums cost more and moves reverse faster.")
    if event_driven:
        strength *= cfg.event_factor
        warnings.append("Event-driven market: the direction can change at once.")
    metrics = {
        "direction": direction, "score": _round(score),
        "inputs": {name: _round(value) for name, value in parts.items()},
        "missing_inputs": [n for n, v in parts.items() if v is None]
        + ([] if vix else ["vix"]) + ["global_markets", "institutional_flows"],
        "volatility": volatility, "volatility_source": source,
        "volatility_level": _round(level), "volatility_percentile": _round(rank),
        "vix_change_pct": _round(vix_day),
        "risk": risk, "risk_score": _round(risk_score),
        "risk_inputs": {name: _round(value) for name, value in risk_parts.items()},
        "event_driven": event_driven, "events": list(listed or ()), "shocks": shocks,
        "breadth": None if isinstance(wide, Problem) else {
            "above_average_pct": round(wide.above_average * 100, 1),
            "advances": wide.advances, "declines": wide.declines,
            "counted": wide.counted, "listed": wide.listed,
        },
        "sectors_rising": rising, "sectors_read": len(known),
    }  # fmt: skip
    return Regime(
        direction, volatility, risk, event_driven, score, strength, tuple(reasons),
        tuple(warnings), metrics, tuple({s.name: s for s in used}.values()),
    )  # fmt: skip


def _direction_reason(direction: str, score: float, nifty: Series, sessions: int) -> str:
    change = (nifty.last / float(nifty.closes[-1 - sessions]) - 1) * 100
    return (
        f"The market is {direction.lower()} on trend and breadth together (score {score:+.2f}). "
        f"NIFTY moved {change:+.1f}% in {sessions} sessions."
    )


def _risk(
    view: MarketView, cfg: RegimeConfig, nifty: Series, vix: Series | None, series: Any
) -> tuple[str, float | None, dict[str, float | None]]:
    known, sessions = view.sectors, view.config.short_sessions

    def average(names: Sequence[str]) -> float | None:
        scores = [known[n].relative.score for n in names if n in known]
        return sum(scores) / len(scores) if len(scores) * 2 > len(names) else None

    parts: dict[str, float | None] = dict.fromkeys(("sectors", "midcaps", "vix"))
    bold, careful = average(cfg.cyclical), average(cfg.defensive)
    if bold is not None and careful is not None:
        parts["sectors"] = (bold - careful) / 2
    midcaps = series(cfg.midcap_index)
    if midcaps:
        moved = relative(
            midcaps, nifty, view.config.long_sessions, sessions, view.config.min_overlap
        )
        parts["midcaps"] = moved.score if moved else None
    if vix and len(vix) > sessions:
        change = (vix.last / float(vix.closes[-1 - sessions]) - 1) * 100
        parts["vix"] = -math.tanh(change / cfg.vix_change_scale_pct)
    if parts["sectors"] is None:
        return UNKNOWN, None, parts
    weights = cfg.risk_weights.model_dump()
    score = sum(weights[name] * (value or 0.0) for name, value in parts.items())
    if abs(score) < cfg.risk_band:
        return "NEUTRAL", score, parts
    return ("RISK-ON" if score > 0 else "RISK-OFF"), score, parts


def _round(value: float | None) -> float | None:
    return None if value is None else round(float(value), 4)
