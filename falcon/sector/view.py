"""The whole market at one moment: indices, sectors and every F&O stock.

A scan asks about 200 stocks at the same `as_of`, and each answer needs the whole market.
So the view is built once and shared, also with the regime engine.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from threading import Lock
from typing import Any

from falcon.contracts import DataStatus, MarketData, Stock, Universe
from falcon.core.clock import IST
from falcon.sector.config import SectorConfig
from falcon.sector.series import (
    Problem,
    Series,
    basket,
    clock_problem,
    jump_problem,
    lag_problem,
    load,
)
from falcon.sector.strength import Break, Phase, Relative, find_break, relative, trend


@dataclass(frozen=True)
class SectorReading:
    name: str
    series: Series
    from_index: bool
    trend: float
    relative: Relative
    phase_before: Phase | None
    broke: Break
    level: float | None


class MarketView:
    def __init__(
        self, data: MarketData, universe: Universe, as_of: datetime, config: SectorConfig
    ) -> None:
        self._data = data
        self.as_of = as_of
        self.config = config
        self._memo: dict[Hashable, Any] = {}
        self._universe = universe

    def _once(self, key: Hashable, make: Any) -> Any:
        if key not in self._memo:
            self._memo[key] = make()
        return self._memo[key]

    @cached_property
    def benchmark(self) -> Series | Problem:
        cfg = self.config
        found = load(self._data, cfg.benchmark, self.as_of, cfg.history)
        if isinstance(found, Problem):
            return found
        old = clock_problem(found, self.as_of, cfg.grace_minutes, cfg.max_closed_days)
        if old:
            return old
        if len(found) < cfg.long_sessions + 1:
            why = f"{found.name}: {len(found)} sessions, {cfg.long_sessions + 1} needed"
            return Problem(DataStatus.UNKNOWN, why)
        return found

    @cached_property
    def stocks(self) -> Sequence[Stock]:
        return tuple(self._universe.stocks(self.as_of.astimezone(IST).date()))

    def series(self, key: str, sessions: int | None = None) -> Series | Problem:
        """An index or a stock, no older than the benchmark."""
        limit = sessions or self.config.history
        return self._once(("series", key, limit), lambda: self._load(key, limit))

    def _load(self, key: str, limit: int) -> Series | Problem:
        if isinstance(self.benchmark, Problem):
            return self.benchmark
        found = load(self._data, key, self.as_of, limit)
        if isinstance(found, Problem):
            return found
        problem = lag_problem(found, self.benchmark, self.config.max_lag_minutes)
        if problem is None and key.startswith("NSE_EQ|"):
            problem = jump_problem(found, self.config.max_daily_move_pct)
        return problem or found

    def members(self, sector: str) -> list[Stock]:
        listed = self.config.sector_by_symbol
        return [s for s in self.stocks if listed.get(s.symbol) == sector]

    def sector(self, name: str) -> SectorReading | Problem:
        return self._once(("sector", name), lambda: self._sector(name))

    def _sector(self, name: str) -> SectorReading | Problem:
        cfg, market = self.config, self.benchmark
        if isinstance(market, Problem):
            return market
        index = cfg.sectors[name].index
        found = self.series(index) if index else self._basket(name, market)
        if isinstance(found, Problem):
            return found
        moved = self._relative(found, market)
        direction = trend(found, cfg.trend_sessions)
        if moved is None or direction is None:
            return Problem(DataStatus.UNKNOWN, f"{found.name}: too little history")
        before = self._relative(found, market, cfg.rotation_sessions)
        broke, level = find_break(
            found, cfg.breakout_sessions, cfg.breakout_fresh_sessions, cfg.breakout_buffer
        )
        return SectorReading(
            name=name, series=found, from_index=index is not None, trend=direction,
            relative=moved, phase_before=before.phase if before else None, broke=broke,
            level=level,
        )  # fmt: skip

    def _basket(self, name: str, market: Series) -> Series | Problem:
        cfg, members = self.config, self.members(name)
        loaded = [self.series(s.instrument_key) for s in members]
        good = [s for s in loaded if isinstance(s, Series)]
        if len(good) < max(cfg.min_peers, cfg.min_basket_share * len(members)):
            why = f"{name}: prices for {len(good)} of {len(members)} stocks"
            return Problem(DataStatus.UNKNOWN, why)
        return basket(f"{name} basket", good, market)

    def _relative(self, series: Series, against: Series, back: int = 0) -> Relative | None:
        cfg = self.config
        return relative(
            series, against, cfg.long_sessions, cfg.short_sessions, cfg.min_overlap, back
        )

    @cached_property
    def sectors(self) -> Mapping[str, SectorReading]:
        """The sectors that could be read, strongest against the market first."""
        found = [self.sector(name) for name in self.config.sectors]
        known = [r for r in found if isinstance(r, SectorReading)]
        return {r.name: r for r in sorted(known, key=lambda r: -r.relative.score)}

    def ranking(self, sector: str) -> Mapping[str, Relative]:
        """The sector's stocks by strength against their sector, best first."""
        return self._once(("ranking", sector), lambda: self._ranking(sector))

    def _ranking(self, sector: str) -> Mapping[str, Relative]:
        reading = self.sector(sector)
        if isinstance(reading, Problem):
            return {}
        found = {}
        for stock in self.members(sector):
            series = self.series(stock.instrument_key)
            if isinstance(series, Series):
                moved = self._relative(series, reading.series)
                if moved:
                    found[stock.symbol] = moved
        return dict(sorted(found.items(), key=lambda item: (-item[1].score, item[0])))


_KEPT = 2
_views: list[tuple[MarketData, Universe, MarketView]] = []
_lock = Lock()


def _root(wrapper: Any) -> Any:
    """The scanner wraps its data anew for every stock; `source` is what is behind that."""
    while (inner := getattr(wrapper, "source", None)) is not None and inner is not wrapper:
        wrapper = inner
    return wrapper


def view_of(
    data: MarketData, universe: Universe, as_of: datetime, config: SectorConfig
) -> MarketView:
    data, universe = _root(data), _root(universe)
    with _lock:
        for known, listed, view in _views:
            if (
                known is data and listed is universe and view.as_of == as_of
                and view.config == config
            ):  # fmt: skip
                return view
        view = MarketView(data, universe, as_of, config)
        # Not kept without a benchmark, so that data arriving a moment later is seen.
        if isinstance(view.benchmark, Series):
            _views.append((data, universe, view))
            del _views[:-_KEPT]
        return view
