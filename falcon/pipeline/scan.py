"""The scanner: every stock, every engine, one stored signal each.

It gathers the evidence; `falcon.decision` turns it into WATCH, NO TRADE or a BUY.
"""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field
from datetime import datetime, time

from falcon.contracts import (
    ContractPick,
    DataStatus,
    Decision,
    Evidence,
    EvidenceEngine,
    MarketData,
    Signal,
    Stock,
    Timeframe,
    Universe,
)
from falcon.core.clock import IST, bar_close
from falcon.data.quality import freshness
from falcon.data.sessions import at, day_final_time, slot
from falcon.decision import DecisionEngine, Rating
from falcon.events import calendar
from falcon.pipeline import workers
from falcon.pipeline.config import PipelineConfig
from falcon.pipeline.memo import Memo
from falcon.pipeline.store import ScanStore, signal_id

log = logging.getLogger(__name__)


def scan_time(moment: datetime) -> datetime:
    """The start of the current five minutes, so that two scans close together are one scan.

    In the closing auction the day's close is not known yet, but `core.clock` and the engines
    expect a daily bar from 15:30 and would call the daily data stale. The stock is not
    trading then, so a scan in those minutes looks at 15:35, before they expect it.
    """
    start = slot(moment)
    auction = at(start.date(), time(15, 35))
    if auction < start < day_final_time("NSE_EQ|", start.date()):
        return auction
    return start


@dataclass(frozen=True)
class Row:
    """One line of the ranked table."""

    signal: Signal
    rating: Rating
    pick: ContractPick | None

    @property
    def rank(self) -> tuple:
        order = {Decision.BUY_CE: 0, Decision.BUY_PE: 0, Decision.WATCH: 1}
        place = order.get(self.signal.decision, 2)
        return (place, -self.rating.score, -self.rating.coverage, self.signal.symbol)


@dataclass
class ScanResult:
    as_of: datetime
    rows: list[Row] = field(default_factory=list)
    failed_stocks: dict[str, str] = field(default_factory=dict)
    failed_engines: Counter[str] = field(default_factory=Counter)

    def ranked(self) -> list[Row]:
        return sorted(self.rows, key=lambda row: row.rank)


class Scanner:
    def __init__(
        self,
        data: MarketData,
        universe: Universe,
        engines: Mapping[str, EvidenceEngine],
        decider: DecisionEngine,
        store: ScanStore | None,
        config: PipelineConfig,
    ) -> None:
        self._data = data
        self._universe = universe
        self._engines = engines
        self._decider = decider
        self._store = store
        self._config = config
        self._logged: set[tuple[str, type]] = set()

    def run(
        self,
        as_of: datetime,
        stocks: Sequence[Stock] | None = None,
        progress: Callable[[int, int], None] | None = None,
        pool: Executor | None = None,
    ) -> ScanResult:
        """One bad stock or engine never stops the rest.

        `pool` comes from `falcon.pipeline.workers`. Its processes only read; every write
        happens here.
        """
        if stocks is None:
            stocks = self._universe.stocks(as_of.astimezone(IST).date())
        result = ScanResult(as_of)
        # Read once here: a repeated BUY must be seen even when workers do the examining.
        live: dict[str, list[Signal]] = defaultdict(list)
        assert self._store is not None
        for signal in self._store.live_buys(as_of):
            live[signal.symbol].append(signal)
        jobs = (
            [pool.submit(workers.examine, s, as_of, live[s.symbol]) for s in stocks]
            if pool
            else None
        )
        for i, stock in enumerate(stocks):
            try:
                row, failures = (
                    jobs[i].result() if jobs else self.examine(stock, as_of, live[stock.symbol])
                )
                result.failed_engines += failures
                self._store.save(row.signal)
                result.rows.append(row)
            except Exception as error:
                self._note(f"scan of {stock.symbol}", error)
                result.failed_stocks[stock.symbol] = type(error).__name__
            if progress:
                progress(i + 1, len(stocks))
        return result

    def _note(self, what: str, error: Exception) -> None:
        """The full trace once per kind of failure; a broken engine fails on every stock."""
        kind = (what.split(" of ")[0], type(error))
        log.warning("%s failed: %r", what, error, exc_info=kind not in self._logged)
        self._logged.add(kind)

    def examine(
        self, stock: Stock, as_of: datetime, signals: Sequence[Signal] | None = None
    ) -> tuple[Row, Counter[str]]:
        """One stock, without storing it. Also returns which engines failed. `signals` are the
        earlier BUY signals still valid; None means nobody looked, which prevents a BUY."""
        # Every engine reads much the same data, so each stock's reads are kept until it is done.
        data, universe = Memo(self._data), Memo(self._universe)
        evidence, failures = self.gather(stock, as_of, data, universe)
        try:
            events = calendar(stock, as_of, data)
        except Exception as error:
            self._note(f"calendar of {stock.symbol}", error)
            failures["calendar"] += 1
            events = None
        outcome = self._decider.decide(
            stock, as_of, evidence, data, universe,
            signal_id=signal_id(stock.symbol, as_of), signals=signals, events=events,
            problems=self._price_problems(stock, as_of, data),
        )  # fmt: skip
        for name, error in outcome.failures.items():
            self._note(f"{name} of {stock.symbol}", error)
            failures[name] += 1
        return Row(outcome.signal, outcome.rating, outcome.pick), failures

    def gather(
        self, stock: Stock, as_of: datetime, data: MarketData, universe: Universe
    ) -> tuple[list[Evidence], Counter[str]]:
        """What every engine says about one stock, and which engines failed."""
        failures: Counter[str] = Counter()
        evidence: list[Evidence] = []
        for name, engine in self._engines.items():
            try:
                found = tuple(engine.evaluate(stock, as_of, data, universe))
                _check(engine, stock, as_of, found)
            except Exception as error:
                self._note(f"{name} of {stock.symbol}", error)
                failures[name] += 1
                why = f"The {name} engine failed ({type(error).__name__})."
                found = tuple(
                    Evidence.unknown(component, name, stock.symbol, as_of, why)
                    for component in engine.components
                )
            evidence += found
        return evidence, failures

    def _price_problems(self, stock: Stock, as_of: datetime, data: MarketData) -> list[str]:
        bars = data.candles(stock.instrument_key, Timeframe.M5, as_of, 1)
        if not bars:
            return ["The stock price is UNKNOWN."]
        seen = bar_close(bars[-1].start, Timeframe.M5)
        status = freshness(
            stock.instrument_key, seen, as_of, self._config.price_max_age_seconds
        )  # fmt: skip
        if status is DataStatus.VALID:
            return []
        return [f"The stock price is STALE: the newest is from {seen:%d %b %H:%M}."]


def _check(
    engine: EvidenceEngine, stock: Stock, as_of: datetime, found: Sequence[Evidence]
) -> None:
    """An engine that answers for another stock, time or component has failed."""
    if {e.component for e in found} != set(engine.components):
        raise ValueError("the engine's evidence does not cover its components")
    if any(e.symbol != stock.symbol or e.as_of != as_of for e in found):
        raise ValueError("the evidence is for another stock or time")
    for e in found:  # `metrics` can hold anything; what cannot be stored must fail here.
        json.dumps(e.model_dump(mode="json"), allow_nan=False)
