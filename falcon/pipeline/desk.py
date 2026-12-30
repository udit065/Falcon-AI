"""The paper trading desk: joins the signals, risk, the paper engine and the decision engine.

Each check runs in this order: exits first, so that the money and the place of a closed trade
are free; then new entries; then the account's value is recorded, because the daily loss and
drawdown limits only know what was recorded.
"""

from __future__ import annotations

import logging
import time as clock
from collections.abc import Callable, Sequence
from datetime import datetime, time, timedelta
from uuid import NAMESPACE_URL, uuid5

from sqlalchemy import Engine

from falcon.contracts import (
    Contract,
    DataStatus,
    Decision,
    Evidence,
    MarketData,
    OptionType,
    PortfolioRisk,
    Signal,
    Timeframe,
    Universe,
)
from falcon.core.clock import IST, now
from falcon.core.db import Contract as ContractRow
from falcon.core.db import UniverseMember, create_all, make_engine, session_factory
from falcon.core.registry import engines
from falcon.data.config import load as load_data_config
from falcon.data.market import DbMarketData
from falcon.data.sessions import at, market_open, slot
from falcon.decision import DecisionEngine
from falcon.decision.config import load as load_decision
from falcon.decision.plan import build, usual_range
from falcon.management import Reason
from falcon.management import load as load_management
from falcon.paper import Entry, Managed, PaperEngine, PaperStore
from falcon.paper import load as load_paper
from falcon.paper.journal import Trade, closed, summary
from falcon.pipeline.account import AccountGate
from falcon.pipeline.config import load
from falcon.pipeline.demo import DemoMarket
from falcon.pipeline.memo import Memo
from falcon.pipeline.scan import Scanner
from falcon.pipeline.store import ScanStore, review_key, signal_id
from falcon.probability import ProbabilityEngine
from falcon.risk import PortfolioRiskManager, RiskStore, rupees
from falcon.strikes import SELECTOR
from falcon.traps import DETECTOR
from falcon.universe import StoredUniverse

log = logging.getLogger(__name__)
_STOP_AT = time(15, 50)  # Trading ends at 15:45, when an expiring option can be settled.


class Desk:
    def __init__(
        self,
        engine: Engine,
        data: MarketData,
        universe: Universe,
        say: Callable[[str], None] = print,
    ) -> None:
        self._data, self._universe, self._say = data, universe, say
        self._risk = PortfolioRiskManager()
        self._account = RiskStore(engine)
        self.store = PaperStore(engine)
        self._signals = ScanStore(engine)
        self._decider = DecisionEngine(
            SELECTOR, DETECTOR, risk=AccountGate(engine, data), probability=ProbabilityEngine()
        )
        self.scanner = Scanner(data, universe, engines(), self._decider, self._signals, load())
        self.paper = PaperEngine(
            self.store, data, universe, self._risk, self._account.account, load_paper(),
            load_management(),
        )  # fmt: skip
        self._looked: datetime | None = None
        self._said: dict[str, str] = {}

    def check(self, moment: datetime) -> PortfolioRisk | None:
        """One pass over everything. Returns the account, or None when it was not valued."""
        is_open = market_open(moment)
        # The engines read 5-minute bars, so asking them more often adds nothing.
        look = is_open and slot(moment) != self._looked
        evidence = self._evidence(moment) if look else {}
        sold = False
        for managed in self.paper.manage(moment, evidence):
            sold |= bool(managed.sales)
            self._tell(managed)
            if look or managed.sales:
                own = evidence.get(managed.held.stock.symbol, ())
                sold |= self._review(managed, moment, own)
        if look:
            self._looked = slot(moment)
        for entry in self.paper.enter_all(moment):
            self._tell_entry(entry)
        if not is_open and not sold:
            return None
        account = self._account.account(moment)
        if account is None:
            self._once("account", "PROBLEM: the stored account does not add up, so there are no "
                       "new trades. Exits go on.")  # fmt: skip
            return None
        risk = self._risk.review(moment, self._data, account)
        self._account.record(risk)
        return risk

    def _evidence(self, moment: datetime) -> dict[str, list[Evidence]]:
        positions, _ = self.store.held()
        found = {}
        for held in positions.values():
            gathered, _ = self.scanner.gather(
                held.stock, slot(moment), Memo(self._data), Memo(self._universe)
            )
            found[held.stock.symbol] = gathered
        return found

    def _review(self, managed: Managed, moment: datetime, evidence: Sequence[Evidence]) -> bool:
        """Store HOLD or EXIT. When only the decision engine says EXIT, that closes it too."""
        try:
            entry = self.store.signal_of(managed.id)
            if entry is None:
                return False
            done = managed.held.quantity == 0
            outcome = self._decider.review(
                entry, managed.held.stock, moment, evidence, self._data,
                signal_id=str(uuid5(NAMESPACE_URL, review_key(managed.id, moment))),
                exits=[s.detail for s in managed.sales] if done else (),
            )  # fmt: skip
            sold = False
            if outcome.signal.decision is Decision.EXIT and not done:
                last = self.paper.close(
                    managed.id, managed.held, moment, Reason.EVIDENCE, outcome.signal.reasons[0]
                )
                self._tell(last)
                sold = bool(last.sales)
            self._signals.save_review(managed.id, outcome.signal)
            return sold
        except Exception:
            log.exception("The review of %s failed", managed.held.stock.symbol)
            return False

    # Messages

    def _once(self, subject: str, text: str) -> None:
        """Say something only when it changed, since a check runs every few seconds."""
        if self._said.get(subject) != text:
            self._said[subject] = text
            self._say(text)

    def _tell(self, managed: Managed) -> None:
        name = managed.held.plan.contract.trading_symbol
        left = managed.held.quantity + sum(s.quantity for s in managed.sales)
        for sale in managed.sales:
            left -= sale.quantity
            rest = f"{left} left" if left else "closed"
            self._say(
                f"{sale.at.astimezone(IST):%d %b %H:%M}  SOLD {sale.quantity} {name} ({rest}). "
                f"{sale.reason}. {sale.detail}"
            )
        if managed.warnings:
            self._once(managed.id, f"WARNING: {name}: {' '.join(managed.warnings)}")
        else:
            self._said.pop(managed.id, None)

    def _tell_entry(self, entry: Entry) -> None:
        self._once(entry.signal.id, f"{entry.outcome}  {entry.signal.decision} "
                   f"{entry.signal.symbol}: {entry.reason}")  # fmt: skip


def _trade_line(t: Trade) -> str:
    return (
        f"{t.closed_at.astimezone(IST):%d %b %H:%M}  {t.contract:<32} {t.quantity:>6} "
        f"{t.paid:>9.2f} {t.sold:>9.2f} {rupees(t.net):>14} {t.r:>6.2f}  {', '.join(t.reasons)}"
    )


def journal(engine: Engine) -> str:
    """Open and closed paper trades as text."""
    lines = []
    positions, broken = PaperStore(engine).held()
    lines.append(f"Open paper trades: {len(positions) + len(broken)}")
    for held in positions.values():
        gain = (held.last_bid / held.paid - 1) * 100
        lines.append(
            f"  {held.plan.contract.trading_symbol}: {held.quantity} of {held.opened} left, "
            f"bought at {held.paid:.2f}, last bid {held.last_bid:.2f} ({gain:+.1f}%) at "
            f"{held.last_bid_at.astimezone(IST):%d %b %H:%M}, stop {held.stop.price:.2f}"
        )
    lines += [f"  PROBLEM: position {id} cannot be read." for id in broken]
    trades = closed(engine)
    lines.append(f"Closed paper trades: {len(trades)}")
    if not trades:
        return "\n".join(lines)
    lines.append(
        f"{'Closed':<12}  {'Option':<32} {'Shares':>6} {'Bought':>9} {'Sold':>9} "
        f"{'After charges':>14} {'R':>6}  Why"
    )
    lines += [_trade_line(t) for t in trades]
    s = summary(trades)
    factor = "UNKNOWN" if s.profit_factor is None else f"{s.profit_factor:.2f}"
    lines.append(
        f"Result {rupees(s.net)} after {rupees(s.costs)} of charges. {s.wins} of {s.trades} won, "
        f"{rupees(s.expectancy or 0)} a trade on average, profit factor {factor}."
    )
    return "\n".join(lines)


def trades() -> int:
    engine = make_engine()
    try:
        create_all(engine)
        print(journal(engine))
        return 0
    finally:
        engine.dispose()


def trade(once: bool) -> int:
    """Check until trading ends. Stopping it loses nothing: the next start replays the gap."""
    engine = make_engine()
    try:
        create_all(engine)
        data = DbMarketData(engine, load_data_config())
        desk = Desk(engine, data, StoredUniverse(engine))
        wait = load_paper().check_seconds
        print("Paper trading. No real order can be placed.")
        while True:
            moment = now()
            try:
                desk.check(moment)
            except Exception:
                if once:
                    raise
                log.exception("This check failed; the next one tries again")
            if once or moment >= at(moment.date(), _STOP_AT):
                print(journal(engine))
                return 0
            clock.sleep(wait)
    except KeyboardInterrupt:
        return 130
    finally:
        engine.dispose()


# The demo


def demo() -> int:
    """Makes up a BUY signal for each made-up stock, then runs the real rules on them."""
    engine = make_engine("sqlite://")
    try:
        create_all(engine)
        market = DemoMarket.trading()
        print("DEMO: these stocks, prices and BUY signals are made up. They show how paper "
              "trades are opened and closed, and say nothing about profit.")  # fmt: skip
        desk = Desk(engine, market, market)
        first = market.end - timedelta(days=9)
        days = [first.date() + timedelta(days=n) for n in range(10)]
        _store_lists(engine, market, days[0])
        for day in days:
            if day.weekday() >= 5:
                continue
            moment = at(day, time(9, 20))
            while moment <= at(day, time(15, 30)):
                if day == days[0] and moment.time() == time(10, 35):
                    for signal in _made_up(market, moment):
                        ScanStore(engine).save(signal)
                desk.check(moment)
                moment += timedelta(minutes=15)
            if not desk.store.held()[0]:
                break
        print(journal(engine))
        return 0
    finally:
        engine.dispose()


def _made_up(market: DemoMarket, moment: datetime) -> list[Signal]:
    """A BUY for each stock that has a sound option and plan, on the side its name tells."""
    cfg, found = load_decision(), []
    for stock in market.stocks(moment.date()):
        side = OptionType.PE if stock.symbol in DemoMarket.FALLING else OptionType.CE
        pick = SELECTOR.pick(stock, side, moment, market, market)
        price = market.quote(stock.instrument_key, moment)
        if pick.leg is None or price is None:
            continue
        days = cfg.plan.range_days
        daily = market.candles(stock.instrument_key, Timeframe.D1, moment, days + 1)
        setup = build(pick.leg, price.ltp, usual_range(daily, days), cfg.plan)
        if isinstance(setup, str):
            continue
        found.append(
            Signal(
                id=signal_id(stock.symbol, moment), symbol=stock.symbol,
                decision=Decision.BUY_PE if side is OptionType.PE else Decision.BUY_CE,
                as_of=moment, expires_at=moment + timedelta(minutes=cfg.signal_valid_minutes),
                score=0, coverage=0, data_quality=None, plan=setup.plan, evidence=(),
                reasons=("MADE UP: a BUY for this demo only.", *setup.reasons),
                invalidation=setup.invalidation,
            )
        )  # fmt: skip
    return found


def _store_lists(engine: Engine, market: DemoMarket, day) -> None:
    """The account is read with the stored contracts and stock list, so the demo needs them."""
    seen = at(day, time(8, 0))
    source = dict(source="synthetic", data_ts=seen, received_ts=seen, status=DataStatus.VALID.value)
    with session_factory(engine).begin() as session:
        for stock in market.stocks(day):
            session.add(
                UniverseMember(trade_date=day, symbol=stock.symbol, eligible=True, reason=None,
                               instrument_key=stock.instrument_key, **source)
            )  # fmt: skip
            contract: Contract
            for contract in market.contracts(stock.symbol, day):
                session.add(
                    ContractRow(**contract.model_dump(), first_seen=day, last_seen=day, **source)
                )

