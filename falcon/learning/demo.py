"""Made-up closed trades, written through the real paper trading tables.

Two patterns are hidden in them, to show that the report finds what is there: trades in a
SIDEWAYS market do badly, and so do trades without SMC support. `lessons=False` hides none.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

import numpy as np
from sqlalchemy import Engine

from falcon.contracts import (
    Bias,
    Component,
    Contract,
    DataStatus,
    Decision,
    Evidence,
    Provenance,
    Quote,
    Signal,
    Stock,
    TradePlan,
)
from falcon.core.clock import IST
from falcon.core.db import EvidenceRow, SignalRow, session_factory
from falcon.management import Held, Reason
from falcon.paper import PaperStore
from falcon.paper import load as load_paper
from falcon.paper.costs import order_cost
from falcon.paper.store import Closing, position_id

STOCKS = ("DEMOA", "DEMOB", "DEMOC", "DEMOD", "DEMOE")
START = date(2026, 6, 1)


def fill(engine: Engine, trades: int, seed: int = 24, lessons: bool = True) -> datetime:
    """Store `trades` closed trades, five a week, and return a time just after the last."""
    rng = np.random.default_rng(seed)
    store = PaperStore(engine)
    moment = datetime.combine(START, time(10, 30), IST)
    for i in range(trades):
        opened = moment + timedelta(days=7 * (i // 5) + i % 5)
        sideways, smc = bool(rng.random() < 0.4), bool(rng.random() < 0.5)
        chance = 0.5 + (0.12 if smc else -0.12) - (0.3 if sideways else -0.1) if lessons else 0.45
        add(engine, store, i, opened, won=bool(rng.random() < chance), smc=smc,
            regime="SIDEWAYS" if sideways else "BULLISH", score=int(rng.integers(50, 80)),
            quick=float(rng.random()))  # fmt: skip
    return moment + timedelta(days=7 * ((trades + 4) // 5) - 2)  # A Saturday.


def add(
    engine: Engine, store: PaperStore, number: int, opened: datetime, *, won: bool,
    smc: bool = True, regime: str = "BULLISH", score: float = 60, quick: float = 0.5,
    symbol: str | None = None, kind: str = "CE",
) -> str:  # fmt: skip
    """One closed trade: entry 50, stop 40, target 1 at 60 and target 2 at 70. Returns its id."""
    cfg = load_paper()
    symbol = symbol or STOCKS[number % len(STOCKS)]
    source = Provenance(source="synthetic", data_ts=opened, received_ts=opened)
    contract = Contract(
        instrument_key=f"NSE_FO|{symbol}{kind}", symbol=symbol, kind=kind, strike=1000,
        expiry=opened.date() + timedelta(days=30), lot_size=100, tick_size=0.05,
        trading_symbol=f"{symbol} 1000 {kind}",
    )  # fmt: skip
    plan = TradePlan(
        contract=contract, entry=50, entry_low=49.5, entry_high=50.5, stop_loss=40, target1=60,
        target2=70, target3=80, risk_reward=2, expected_holding="up to 3 days",
    )  # fmt: skip
    own = Bias.BULLISH if kind == "CE" else Bias.BEARISH
    evidence = [
        Evidence(
            component=component, engine="demo", symbol=symbol, as_of=opened,
            status=DataStatus.VALID, bias=own if agrees else Bias.NEUTRAL, strength=0.5,
            reasons=("MADE UP",), metrics=metrics, provenance=(source,),
        )
        for component, agrees, metrics in (
            (Component.SMC, smc, {}),
            (Component.REGIME, regime == "BULLISH" and kind == "CE", {"labels": [regime]}),
        )
    ]  # fmt: skip
    signal = Signal(
        id=f"demo-{number}", symbol=symbol, as_of=opened,
        decision=Decision.BUY_CE if kind == "CE" else Decision.BUY_PE,
        expires_at=opened + timedelta(minutes=15), score=score, coverage=80, data_quality=1,
        plan=plan, evidence=(), reasons=("MADE UP",), invalidation=("the stop",),
    )  # fmt: skip
    with session_factory(engine).begin() as session:
        session.add(
            SignalRow(
                id=signal.id, dedupe_key=f"scan|{signal.id}", symbol=symbol, as_of=opened,
                decision=signal.decision.value, expires_at=signal.expires_at,
                payload=signal.model_dump(mode="json", exclude={"evidence"}),
            )
        )  # fmt: skip
        session.add_all(
            EvidenceRow(symbol=symbol, component=e.component.value, as_of=opened,
                        status=e.status.value, payload=e.model_dump(mode="json"))
            for e in evidence
        )  # fmt: skip

    quote = Quote(
        instrument_key=contract.instrument_key, ltp=49.75, bid=49.5, ask=50, provenance=source
    )
    stock = Stock(symbol=symbol, instrument_key=f"NSE_EQ|{symbol}")
    held = Held.bought(stock, plan, quote, opened, 50.25, 51, 400, 0.25)

    def cost(price: float, quantity: int, sell: bool) -> float:
        return order_cost(cfg, opened.date(), price * quantity, sell=sell)

    store.open(signal, held, cost(50.25, 400, False), "Bought (made up).", {})
    closed = opened + timedelta(hours=1 + 30 * quick)
    if won:
        sales = [(100, 60.0, Reason.TARGET_1), (200, 70.0, Reason.TARGET_2),
                 (100, 66.0, Reason.TRAILING)]  # fmt: skip
        after = held.model_copy(update={"quantity": 0, "peak": 74.0, "targets_hit": 2})
    else:
        price, reason = (39.8, Reason.STOP) if quick < 0.7 else (46.0, Reason.TIME)
        sales = [(400, price, reason)]
        after = held.model_copy(update={"quantity": 0, "peak": 49.5 + 8 * quick})
    closings = [Closing(n, p, cost(p, n, True), why.value, closed) for n, p, why in sales]
    store.update(position_id(signal.id), held, after, closings)
    return position_id(signal.id)
