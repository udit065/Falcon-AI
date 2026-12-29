"""The scanner: every stock, every engine, one stored signal each.

It says WATCH or NO TRADE and nothing else. A BUY needs traps, risk and a tested minimum
score, which belong to the decision engine.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta

from falcon.contracts import (
    Bias,
    ContractPick,
    ContractSelector,
    DataStatus,
    Decision,
    Evidence,
    EvidenceEngine,
    MarketData,
    OptionType,
    Signal,
    Stock,
    Timeframe,
    Universe,
)
from falcon.core.clock import IST, bar_close
from falcon.data.quality import freshness
from falcon.data.sessions import at, day_final_time, slot
from falcon.pipeline import workers
from falcon.pipeline.config import PipelineConfig
from falcon.pipeline.memo import Memo
from falcon.pipeline.score import Rating, rate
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
        watch = self.signal.decision is Decision.WATCH
        return (not watch, -self.rating.score, -self.rating.coverage, self.signal.symbol)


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
        selector: ContractSelector,
        store: ScanStore | None,
        config: PipelineConfig,
    ) -> None:
        self._data = data
        self._universe = universe
        self._engines = engines
        self._selector = selector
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
        jobs = [pool.submit(workers.examine, s, as_of) for s in stocks] if pool else None
        for i, stock in enumerate(stocks):
            try:
                row, failures = jobs[i].result() if jobs else self.examine(stock, as_of)
                result.failed_engines += failures
                assert self._store is not None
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

    def examine(self, stock: Stock, as_of: datetime) -> tuple[Row, Counter[str]]:
        """One stock, without storing it. Also returns which engines failed."""
        failures: Counter[str] = Counter()
        # Every engine reads much the same data, so each stock's reads are kept until it is done.
        data, universe = Memo(self._data), Memo(self._universe)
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

        rating = rate(evidence)
        against = self._against(stock, as_of, data, rating)
        pick = None
        if not against and rating.direction:
            try:
                pick = self._selector.pick(stock, rating.direction, as_of, data, universe)
            except Exception as error:
                self._note(f"strike selection of {stock.symbol}", error)
                failures["strikes"] += 1
                against = [f"Strike selection failed ({type(error).__name__})."]
            else:
                if pick.leg is None:
                    against = [f"No suitable {rating.direction} contract: {pick.reasons[0]}"]
        signal = self._signal(stock, as_of, evidence, rating, pick, against)
        return Row(signal, rating, pick), failures

    def _against(
        self, stock: Stock, as_of: datetime, data: MarketData, rating: Rating
    ) -> list[str]:
        """Why this stock is not worth watching. Empty when it is."""
        cfg = self._config
        why = []
        bars = data.candles(stock.instrument_key, Timeframe.M5, as_of, 1)
        if not bars:
            why.append("The stock price is UNKNOWN.")
        else:
            seen = bar_close(bars[-1].start, Timeframe.M5)
            if (
                freshness(stock.instrument_key, seen, as_of, cfg.price_max_age_seconds)
                is not DataStatus.VALID
            ):
                why.append(f"The stock price is STALE: the newest is from {seen:%d %b %H:%M}.")
        if rating.coverage < cfg.watch_min_coverage:
            why.append(
                f"Only {rating.coverage:.0f} of 100 points had valid data; "
                f"{cfg.watch_min_coverage:.0f} needed."
            )
        if rating.score < cfg.watch_min_score:
            why.append(f"Score {rating.score:.1f} is below {cfg.watch_min_score:g}.")
        if rating.direction is None or rating.lead < cfg.watch_min_lead:
            why.append(
                f"No clear direction: {rating.bullish:.1f} bullish, {rating.bearish:.1f} bearish."
            )
        return why

    def _signal(
        self,
        stock: Stock,
        as_of: datetime,
        evidence: Sequence[Evidence],
        rating: Rating,
        pick: ContractPick | None,
        against: Sequence[str],
    ) -> Signal:
        side = {OptionType.CE: Bias.BULLISH, OptionType.PE: Bias.BEARISH, None: None}[
            rating.direction
        ]
        support = [e for e in evidence if e.bias is side]
        reasons = list(against)
        if not against:
            assert pick is not None and pick.leg is not None
            reasons = [
                f"{side} evidence {rating.score:.1f}, opposite {rating.score - rating.lead:.1f}, "
                f"with {rating.coverage:.0f} of 100 points covered.",
                f"Contract to watch: {pick.leg.contract.trading_symbol}.",
                *pick.reasons,
            ]
        reasons += [f"{e.component}: {reason}" for e in support for reason in e.reasons]
        qualities = [
            p.quality
            for e in evidence
            if e.status is DataStatus.VALID
            for p in e.provenance
            if p.quality is not None
        ]
        return Signal(
            id=signal_id(stock.symbol, as_of),
            symbol=stock.symbol,
            decision=Decision.NO_TRADE if against else Decision.WATCH,
            as_of=as_of,
            expires_at=as_of + timedelta(minutes=self._config.signal_valid_minutes),
            score=rating.score,
            coverage=rating.coverage,
            data_quality=min(qualities, default=None),
            evidence=tuple(evidence),
            reasons=tuple(reasons),
            risk_warnings=tuple(f"{e.component}: {w}" for e in evidence for w in e.warnings),
            invalidation=tuple(f"{e.component}: {x}" for e in support for x in e.invalidation),
        )


def _check(
    engine: EvidenceEngine, stock: Stock, as_of: datetime, found: Sequence[Evidence]
) -> None:
    """An engine that answers for another stock, time or component has failed."""
    if {e.component for e in found} != set(engine.components):
        raise ValueError("the engine's evidence does not cover its components")
    if any(e.symbol != stock.symbol or e.as_of != as_of for e in found):
        raise ValueError("the evidence is for another stock or time")
    for e in found:  # NaN or an odd type in `metrics` would break the database, so stop it here.
        json.dumps(e.model_dump(mode="json"), allow_nan=False)
