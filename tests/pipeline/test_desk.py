import sys
from datetime import timedelta
from pathlib import Path

import pytest
from sqlalchemy import select

sys.path.insert(0, str(Path(__file__).parents[1] / "paper"))
from paper_helpers import Account, option, signal  # noqa: E402

from falcon.contracts import Bias, Component, Decision  # noqa: E402
from falcon.core.db import (  # noqa: E402
    EquityRow,
    SignalRow,
    create_all,
    make_engine,
    session_factory,
)
from falcon.pipeline import desk as desk_module  # noqa: E402
from falcon.pipeline.desk import Desk, journal  # noqa: E402

ENTRY = signal().as_of


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(desk_module, "engines", dict)
    engine = make_engine(f"sqlite:///{tmp_path / 'desk.sqlite'}")
    create_all(engine)
    account, said = Account(engine), []
    desk = Desk(engine, account.data, account.universe, said.append)
    yield engine, account, desk, said
    engine.dispose()


def reviews(engine):
    with session_factory(engine)() as session:
        query = select(SignalRow).where(SignalRow.dedupe_key.startswith("review|"))
        return session.scalars(query.order_by(SignalRow.as_of)).all()


def test_from_signal_to_exit(setup):
    engine, account, desk, said = setup
    account.scans.save(signal())
    risk = desk.check(ENTRY + timedelta(minutes=1))
    assert risk.open_positions == 1 and said[0].startswith("OPENED")
    desk.check(ENTRY + timedelta(minutes=5))
    desk.check(ENTRY + timedelta(minutes=6))  # The same five minutes: not reviewed again.
    assert [r.decision for r in reviews(engine)] == ["HOLD"]
    account.data.bid = 39
    risk = desk.check(ENTRY + timedelta(minutes=7))
    assert risk.open_positions == 0 and risk.day_pnl < 0
    assert [r.decision for r in reviews(engine)] == ["HOLD", "EXIT"]
    assert "stop" in reviews(engine)[-1].payload["reasons"][0]
    assert "SOLD 4400" in said[-1] and "STOP" in journal(engine)
    with session_factory(engine)() as session:
        assert len(session.scalars(select(EquityRow)).all()) == 4
    # Reviews are not part of a scan, and no exit looks like a signal to buy.
    assert [s.id for s in account.scans.latest()] == ["s1"]
    assert account.store.waiting(ENTRY + timedelta(hours=1)) == []


def test_evidence_that_turned_closes_the_trade(setup, monkeypatch):
    from option_helpers import evidence

    engine, account, desk, said = setup
    account.scans.save(signal())
    desk.check(ENTRY + timedelta(minutes=1))
    now = ENTRY + timedelta(minutes=5)
    parts = [
        Component.SMC, Component.VOLUME_VWAP, Component.FUTURES_OI, Component.CHAIN_GREEKS,
        Component.LIQUIDITY,
    ]  # fmt: skip
    turned = [evidence(c, Bias.BEARISH, 0.9, now) for c in parts]
    monkeypatch.setattr(desk.scanner, "gather", lambda *_: (turned, {}))
    assert desk.check(now).open_positions == 0
    assert reviews(engine)[-1].decision == Decision.EXIT and "EVIDENCE TURNED" in said[-1]


def test_a_later_scan_that_changed_its_mind_does_not_lose_the_position(setup):
    engine, account, desk, _ = setup
    account.scans.save(signal())
    desk.check(ENTRY + timedelta(minutes=1))
    account.scans.save(signal(decision=Decision.WATCH))
    desk.check(ENTRY + timedelta(minutes=5))
    assert [r.decision for r in reviews(engine)] == ["HOLD"]


def test_a_closed_market_is_quiet(setup):
    engine, account, desk, said = setup
    account.scans.save(signal())
    desk.check(ENTRY + timedelta(minutes=1))
    said.clear()
    assert desk.check(ENTRY.replace(hour=18)) is None
    assert said == [] and reviews(engine) == []


def test_warnings_are_said_once(setup):
    _, account, desk, said = setup
    account.scans.save(signal())
    desk.check(ENTRY + timedelta(minutes=1))
    account.data.bid = None
    for minutes in (2, 3, 4):
        desk.check(ENTRY + timedelta(minutes=minutes))
    assert sum("no fresh bid and ask" in text for text in said) == 1


def test_a_put_is_bought_and_never_written(setup, tmp_path, monkeypatch):
    engine = make_engine(f"sqlite:///{tmp_path / 'put.sqlite'}")
    create_all(engine)
    account = Account(engine, option("PE"))
    account.data.changes = {"key": "NSE_FO|PE"}
    desk = Desk(engine, account.data, account.universe, lambda _: None)
    account.scans.save(signal(contract=option("PE")))
    desk.check(ENTRY + timedelta(minutes=1))
    (held,) = account.store.held()[0].values()
    assert held.plan.contract.kind == "PE" and held.quantity > 0
    engine.dispose()
