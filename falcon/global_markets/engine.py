"""Module 13: what foreign markets, crude, the rupee and US yields may mean for one stock.

Each driver's last move is measured against its own usual moves, then weighed with how that
stock's business usually responds (config/global_markets.yaml). A missing driver adds 0, and
too many missing ones make the answer UNKNOWN. Rates and inflation are shown as context
only: without knowing what was expected, a number is neither good nor bad news.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from falcon.contracts import (
    Bias,
    Component,
    DataStatus,
    Evidence,
    MarketData,
    Stock,
    Universe,
)
from falcon.global_markets import config as settings
from falcon.global_markets.config import GlobalConfig, SectorGroups
from falcon.global_markets.readings import Problem, Reading, World, read

NAMED = 3


def root(data: Any) -> Any:
    """The market data behind the scanner's per-stock memory, which is the same for all stocks."""
    while hasattr(data, "source"):
        data = data.source
    return data


class GlobalMarketsEngine:
    name = "global_markets"
    components = (Component.EVENTS_NEWS,)

    def __init__(
        self, config: GlobalConfig | None = None, sectors: SectorGroups | None = None
    ) -> None:
        self._config = config
        self._sectors = sectors
        self._last: tuple[Any, datetime, World] | None = None
        self._lock = threading.Lock()

    @property
    def config(self) -> GlobalConfig:
        if self._config is None:
            self._config = settings.load()
        return self._config

    @property
    def sectors(self) -> SectorGroups:
        if self._sectors is None:
            self._sectors = settings.load_sectors()
        return self._sectors

    def world(self, as_of: datetime, data: MarketData) -> World:
        """The same for every stock, so it is read once per scan."""
        source = root(data)
        with self._lock:
            if self._last and self._last[0] is source and self._last[1] == as_of:
                return self._last[2]
            found = read(data, as_of, self.config)
            # Not kept while something is missing, so that data arriving a moment later is seen.
            if all(isinstance(r, Reading) for r in found.drivers.values()):
                self._last = (source, as_of, found)
            return found

    def evaluate(
        self, stock: Stock, as_of: datetime, data: MarketData, universe: Universe
    ) -> Sequence[Evidence]:
        cfg = self.config
        world = self.world(as_of, data)
        sector = self.sectors.by_symbol.get(stock.symbol)
        whose, exposure = cfg.exposure_of(stock.symbol, sector)
        known = {n: r for n in exposure if isinstance(r := world.drivers[n], Reading)}
        gaps = {n: p for n in exposure if isinstance(p := world.drivers[n], Problem)}
        share = sum(abs(exposure[n]) for n in known)
        warnings = [*world.events, *(f"{p.why}." for p in gaps.values())]
        metrics: dict[str, Any] = {
            "exposure_of": whose, "known_share": round(share, 2),
            "missing": [*gaps, *world.missing], "figures": world.figures,
            "drivers": {n: _numbers(r) for n, r in world.drivers.items() if isinstance(r, Reading)},
        }  # fmt: skip
        if not known or share < cfg.min_known:
            only = {p.status for p in gaps.values()}
            status = DataStatus.UNKNOWN if known or len(only) != 1 else only.pop()
            return (
                Evidence(
                    component=Component.EVENTS_NEWS, engine=self.name, symbol=stock.symbol,
                    as_of=as_of, status=status, bias=Bias.UNKNOWN, strength=None, metrics=metrics,
                    warnings=("Too little is known about foreign markets.", *warnings),
                ),
            )  # fmt: skip

        parts = {n: exposure[n] * r.signal for n, r in known.items()}
        score = sum(parts.values())
        bias = Bias.NEUTRAL
        if abs(score) >= cfg.neutral_below:
            bias = Bias.BULLISH if score > 0 else Bias.BEARISH
        order = sorted(parts, key=lambda n: -abs(parts[n]))
        word = {Bias.BULLISH: "help", Bias.BEARISH: "weigh on"}.get(bias, "say little about")
        group = "its business" if whose == stock.symbol else f"{whose.replace('_', ' ')} stocks"
        if whose == "market":
            group = "Indian shares in general"
        reasons = [f"Foreign markets {word} {stock.symbol}, judged as {group}."]
        for n in order[:NAMED]:
            effect = "helps" if parts[n] > 0 else "hurts"
            reasons.append(f"{known[n].say(cfg.trend_sessions)} That {effect}.")
        for r in known.values():
            if abs(r.times_usual) >= cfg.shock_moves:
                warnings.append(f"{r.label} moved {abs(r.times_usual):.1f} times its usual day.")
        metrics |= {"score": round(score, 4), "parts": {n: round(parts[n], 4) for n in order}}
        turns = tuple(
            f"{known[n].label} turns {'down' if known[n].signal > 0 else 'up'}."
            for n in order if parts[n] * score > 0
        )[:NAMED]  # fmt: skip
        return (
            Evidence(
                component=Component.EVENTS_NEWS, engine=self.name, symbol=stock.symbol, as_of=as_of,
                status=DataStatus.VALID, bias=bias, strength=min(abs(score), 1.0),
                reasons=(*reasons, *world.policy), warnings=tuple(warnings),
                invalidation=() if bias is Bias.NEUTRAL else turns, metrics=metrics,
                provenance=tuple(p for r in known.values() for p in r.provenance),
            ),
        )  # fmt: skip


def _numbers(reading: Reading) -> dict[str, Any]:
    return {
        "label": reading.label, "move": round(reading.move, 3), "trend": round(reading.trend, 3),
        "unit": reading.unit, "times_usual": round(reading.times_usual, 2),
        "signal": round(reading.signal, 4),
    }  # fmt: skip
