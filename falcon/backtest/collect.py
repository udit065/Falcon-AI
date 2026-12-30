"""Runs the live engines over the past and writes down what each said and what followed.

This is the slow part, and it does not depend on any threshold. Everything that chooses or
judges a strategy works on the `Setup` records it makes.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date, datetime, time, timedelta

from pydantic import AwareDatetime, Field

from falcon.backtest.config import BacktestConfig
from falcon.backtest.strategies import STRATEGIES, judge
from falcon.backtest.trades import Outcome, simulate
from falcon.contracts import (
    Component,
    Contract,
    ContractSelector,
    DataStatus,
    Evidence,
    EvidenceEngine,
    MarketData,
    OptionLeg,
    OptionType,
    Stock,
    Timeframe,
    TradePlan,
    TrapDetector,
    Universe,
)
from falcon.contracts.models import Model
from falcon.core.clock import IST
from falcon.data.sessions import at, in_session
from falcon.decision.config import PlanConfig
from falcon.decision.config import load as load_decision
from falcon.decision.plan import build, usual_range
from falcon.decision.score import rate
from falcon.events import calendar as events_on

log = logging.getLogger(__name__)


class Candidate(Model):
    """The option that would have been bought for one direction."""

    contract: Contract | None = None
    volume_lots: float = 0
    traps: tuple[str, ...] = ()  # blocking checks only
    outcomes: dict[str, Outcome] = Field(default_factory=dict)
    why_not: str | None = None


class Setup(Model):
    symbol: str
    as_of: AwareDatetime
    # Points for CE and PE of every component that had valid data. The others are left out.
    points: dict[Component, tuple[float, float]]
    regime: tuple[str, ...] = ()
    candidates: dict[OptionType, Candidate] = Field(default_factory=dict)
    failed: tuple[str, ...] = ()  # engines that raised
    assumed_universe: bool = False


class Collector:
    def __init__(
        self,
        data: MarketData,
        universe: Universe,
        engines: Mapping[str, EvidenceEngine],
        selector: ContractSelector,
        cfg: BacktestConfig,
        traps: TrapDetector | None = None,
        plans: PlanConfig | None = None,
    ) -> None:
        self._data = data
        self._universe = universe
        self._engines = engines
        self._selector = selector
        self._cfg = cfg
        self._traps = traps
        self._plans = plans or load_decision().plan
        self._noted: set[tuple[str, type]] = set()

    def day(
        self, day: date, calendar: Sequence[date], symbols: Sequence[str] | None = None
    ) -> list[Setup]:
        """Every stock that was in the list on that day, at every scan time."""
        stocks = [
            s for s in self._universe.stocks(day) if symbols is None or s.symbol in symbols
        ]
        found = []
        # Time by time, because the engines read the whole market once for each time.
        for clock in sorted(self._cfg.scan_times):
            for stock in stocks:
                setup = self.setup(stock, at(day, clock), calendar)
                if setup is not None:
                    found.append(setup)
                if hasattr(self._data, "forget"):  # The next stock needs none of this.
                    self._data.forget()
        return found

    def setup(self, stock: Stock, as_of: datetime, calendar: Sequence[date]) -> Setup | None:
        """None when the stock was not trading then."""
        if not in_session(stock.instrument_key, as_of) or not self._traded(stock, as_of):
            return None
        evidence: list[Evidence] = []
        failed = []
        for name, engine in self._engines.items():
            try:
                found = tuple(engine.evaluate(stock, as_of, self._data, self._universe))
                if any(e.symbol != stock.symbol or e.as_of != as_of for e in found):
                    raise ValueError("the evidence is for another stock or time")
                evidence += found
            except Exception as error:
                self._note(name, stock, as_of, error)
                failed.append(name)
        points = {}
        for component in Component:
            rating = rate([e for e in evidence if e.component is component])
            if rating.coverage:
                points[component] = (rating.bullish, rating.bearish)
        labels = [
            label
            for e in evidence
            if e.component is Component.REGIME and e.status is DataStatus.VALID
            for label in e.metrics.get("labels", ())
        ]
        candidates = {}
        for side in OptionType:
            if self._worth_testing(points, side):
                try:
                    candidates[side] = self._candidate(stock, side, as_of, evidence, calendar)
                except Exception as error:
                    self._note("candidate", stock, as_of, error)
                    failed.append(f"candidate {side}")
        day = as_of.astimezone(IST).date()
        assumed = getattr(self._universe, "assumed", None)
        return Setup(
            symbol=stock.symbol, as_of=as_of, points=points, regime=tuple(labels),
            candidates=candidates, failed=tuple(failed),
            assumed_universe=bool(assumed and assumed(day)),
        )  # fmt: skip

    def _traded(self, stock: Stock, as_of: datetime) -> bool:
        bars = self._data.candles(stock.instrument_key, Timeframe.M5, as_of, 1)
        return bool(bars) and as_of - bars[-1].start <= timedelta(minutes=15)

    def _worth_testing(self, points: Mapping[Component, tuple[float, float]], side) -> bool:
        """Whether any strategy could buy this side at the lowest threshold."""
        low, lead = min(self._cfg.min_scores), min(self._cfg.min_leads)
        for strategy in STRATEGIES:
            view = judge(points, strategy)
            if view.side is side and view.score >= low and view.lead >= lead:
                if view.coverage >= self._cfg.min_coverage:
                    return True
        return False

    def _candidate(
        self, stock: Stock, side: OptionType, as_of: datetime, evidence: Sequence[Evidence],
        calendar: Sequence[date],
    ) -> Candidate:  # fmt: skip
        pick = self._selector.pick(stock, side, as_of, self._data, self._universe)
        leg = pick.leg
        if leg is None:
            return Candidate(why_not=f"no contract: {pick.reasons[0]}")
        blockers: tuple[str, ...] = ()
        if self._traps is not None:
            report = self._traps.check(
                stock, side, as_of, self._data, evidence=evidence, leg=leg, signals=(),
                events=events_on(stock, as_of, self._data),
            )  # fmt: skip
            blockers = tuple(f.kind.value for f in report.blockers)
        plan = self._plan(stock, leg, as_of)
        if isinstance(plan, str):
            return Candidate(why_not=f"no trade plan: {plan}")
        traded = (leg.quote.volume or 0) / leg.contract.lot_size
        found = simulate(stock, plan, as_of, self._data, calendar, self._cfg, traded)
        filled = isinstance(found, dict)
        return Candidate(
            contract=leg.contract,
            volume_lots=traded,
            traps=blockers,
            outcomes=found if filled else {},
            why_not=None if filled else found,
        )

    def _plan(self, stock: Stock, leg: OptionLeg, as_of: datetime) -> TradePlan | str:
        """The same plan that the decision engine would make."""
        key, cfg = stock.instrument_key, self._plans
        now = self._data.candles(key, Timeframe.M5, as_of, 1)[-1].close
        daily = self._data.candles(key, Timeframe.D1, as_of, cfg.range_days + 1)
        found = build(leg, now, usual_range(daily, cfg.range_days), cfg)
        return found if isinstance(found, str) else found.plan

    def _note(self, what: str, stock: Stock, as_of: datetime, error: Exception) -> None:
        kind = (what, type(error))
        log.warning(
            "%s of %s at %s failed: %r", what, stock.symbol, as_of, error,
            exc_info=kind not in self._noted,
        )  # fmt: skip
        self._noted.add(kind)


def trading_days(
    data: MarketData, stocks: Sequence[Stock], first: date, last: date
) -> list[date]:
    """Days on which at least one of these stocks traded. NSE's holidays are not stored."""
    end = at(last, time(23, 59))
    found: set[date] = set()
    for stock in stocks[:5]:
        bars = data.candles(stock.instrument_key, Timeframe.D1, end, (last - first).days + 5)
        found |= {c.start.astimezone(IST).date() for c in bars}
    return sorted(d for d in found if first <= d <= last)


def failures(setups: Sequence[Setup]) -> Counter[str]:
    return Counter(name for s in setups for name in s.failed)
