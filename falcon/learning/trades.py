"""Collects what is known about each closed paper trade: its result, the signal and evidence
behind it, and what the option did after the exit.

Results come from the trade journal, so they are the same everywhere. What is missing stays
None or out of the mappings, and is never filled in. Nothing here writes.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime, time, timedelta

from sqlalchemy import Engine, select

from falcon.contracts import (
    Bias,
    Component,
    DataStatus,
    Evidence,
    MarketData,
    Probability,
    Signal,
    Timeframe,
)
from falcon.contracts.models import Model
from falcon.core.clock import IST
from falcon.core.db import EntryRow, EvidenceRow, FillRow, PositionRow, SignalRow, session_factory
from falcon.learning.config import LearningConfig
from falcon.management import Held, Reason
from falcon.paper.config import PaperConfig
from falcon.paper.costs import sell_price
from falcon.paper.journal import Trade, closed


class After(Model):
    """The option in the trading day after the exit."""

    held_on_r: float | None = None  # what keeping the last part one more day would have added
    reached_target1: bool | None = None  # only for trades that had not reached it


class Lesson(Model):
    trade: Trade
    exit: str  # what closed the last part
    targets_hit: int
    peak_r: float  # the best bid while it was held, in units of the planned risk
    score: float | None = None
    coverage: float | None = None
    probability: Probability | None = None
    supported: dict[Component, bool] = {}  # by the evidence at the signal; unknown ones left out
    regime: tuple[str, ...] = ()
    after: After = After()

    @property
    def week(self) -> int:
        """Trades of one ISO week share a number."""
        return (self.trade.opened_at.astimezone(IST).date().toordinal() - 1) // 7

    @property
    def won(self) -> bool:
        return self.trade.net > 0

    @property
    def false_signal(self) -> bool:
        """It lost without reaching even the first target."""
        return not self.won and self.targets_hit == 0

    @property
    def usable(self) -> bool:
        """A corporate action ended the trade, which says nothing about the signal."""
        return self.exit != Reason.ADJUSTED


class Signals(Model):
    """What became of every BUY signal."""

    outcomes: dict[str, int] = {}


def signals(engine: Engine) -> Signals:
    with session_factory(engine)() as session:
        return Signals(outcomes=dict(sorted(Counter(session.scalars(select(EntryRow.outcome)))
                                            .items())))  # fmt: skip


def lessons(
    engine: Engine, now: datetime, cfg: LearningConfig, paper: PaperConfig,
    data: MarketData | None = None,
) -> list[Lesson]:  # fmt: skip
    """One for each closed trade, oldest exit first. Without `data`, what happened after the
    exits stays unknown."""
    trades = [t for t in closed(engine) if t.closed_at <= now]
    with session_factory(engine)() as session:
        # A stock has one open position at a time, so stock and time name a trade.
        rows = {
            (row.symbol, row.opened_at): row
            for row in session.scalars(
                select(PositionRow).where(PositionRow.closed_at.is_not(None))
            )
        }
        last = {}
        sales = select(FillRow).where(FillRow.side == "CLOSE").order_by(FillRow.at)
        # The last sale of a moment is the one that left nothing, whatever order they come in.
        by_position = defaultdict(list)
        for fill in session.scalars(sales):
            by_position[fill.position_id].append(fill)
        for id, fills in by_position.items():
            last[id] = _last(fills)
        found = []
        for trade in trades:
            row = rows[trade.symbol, trade.opened_at]
            held, final = Held.model_validate(row.state), last[row.id]
            entry = session.get(EntryRow, row.signal_id)
            signal = Signal.model_validate(entry.payload["signal"]) if entry else None
            supported, regime = {}, ()
            if signal and _same(session.get(SignalRow, signal.id), signal):
                evidence = [
                    Evidence.model_validate(p)
                    for p in session.scalars(
                        select(EvidenceRow.payload)
                        .where(EvidenceRow.symbol == signal.symbol,
                               EvidenceRow.as_of == signal.as_of)
                        .order_by(EvidenceRow.id)
                    )
                ]  # fmt: skip
                supported, regime = _supported(evidence, trade.option_type), _regime(evidence)
            found.append(
                Lesson(
                    trade=trade, exit=final.reason, targets_hit=held.targets_hit,
                    peak_r=(held.peak - held.paid) / held.risk,
                    score=signal.score if signal else None,
                    coverage=signal.coverage if signal else None,
                    probability=signal.probability if signal else None,
                    supported=supported, regime=regime,
                    after=_after(held, final, trade.closed_at, now, cfg, paper, data),
                )
            )  # fmt: skip
    return found


def _last(fills: Sequence[FillRow]) -> FillRow:
    """Several parts can be sold in one check: targets first, in their order, then the rest."""
    moment = max(f.at for f in fills)
    order = [Reason.TARGET_1, Reason.TARGET_2, Reason.TARGET_3]
    return max(
        (f for f in fills if f.at == moment),
        key=lambda f: order.index(f.reason) if f.reason in order else len(order),
    )


def _same(stored: SignalRow | None, signal: Signal) -> bool:
    """A second scan of the same moment replaces the evidence. If it gave another signal, the
    stored evidence is not what this trade was bought on."""
    if stored is None:
        return False
    slim = signal.model_dump(mode="json", exclude={"evidence"})
    return all(stored.payload.get(k) == slim[k] for k in ("decision", "score", "coverage", "plan"))


def _supported(evidence: Sequence[Evidence], option_type: str) -> dict[Component, bool]:
    """Whether each component spoke for the trade. Several engines on one component must all
    agree, as in the score. Liquidity has no direction, so it is left out."""
    side = Bias.BULLISH if option_type == "CE" else Bias.BEARISH
    found: dict[Component, bool] = {}
    for e in evidence:
        if e.status is DataStatus.VALID and e.component is not Component.LIQUIDITY:
            found[e.component] = found.get(e.component, True) and e.bias is side
    return found


def _regime(evidence: Sequence[Evidence]) -> tuple[str, ...]:
    for e in evidence:
        if e.component is Component.REGIME and e.status is DataStatus.VALID:
            labels = e.metrics.get("labels")
            if labels:
                return tuple(dict.fromkeys(labels))
    return ()


def _after(
    held: Held, final: FillRow, closed_at: datetime, now: datetime, cfg: LearningConfig,
    paper: PaperConfig, data: MarketData | None,
) -> After:  # fmt: skip
    contract = held.plan.contract
    if data is None or final.reason in (Reason.SETTLED, Reason.ADJUSTED):
        return After()
    # Instrument keys are used again after an expiry, so never look past it.
    expiry = datetime.combine(contract.expiry, time(23, 59), IST)
    until = min(now, closed_at + timedelta(days=cfg.follow_max_days), expiry)
    limit = (cfg.follow_max_days + 1) * 75
    bars = data.candles(contract.instrument_key, Timeframe.M5, until, limit)
    bars = [b for b in bars if b.start >= closed_at][: cfg.follow_bars]
    complete = len(bars) == cfg.follow_bars
    reached = None
    if held.targets_hit == 0:
        hit = any(b.high - held.half_spread >= held.plan.target1 for b in bars)
        reached = True if hit else False if complete else None
    added = None
    if complete:
        bid = max(bars[-1].close - held.half_spread, contract.tick_size)
        added = (sell_price(paper, bid, contract.tick_size) - final.price) / held.risk
    return After(held_on_r=added, reached_target1=reached)
