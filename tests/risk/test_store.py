from datetime import date, timedelta

import pytest
from risk_helpers import CONFIG, SECTORS, Markets

from falcon.contracts import Account
from falcon.core.db import (
    Contract,
    FillRow,
    PositionRow,
    SignalRow,
    UniverseMember,
    create_all,
    make_engine,
    session_factory,
)
from falcon.risk import PortfolioRiskManager, RiskStore

MARKET = Markets()
NOW = MARKET.end
CONTRACT = MARKET.option("AAA")
SOURCE = dict(source="test", data_ts=NOW, received_ts=NOW, status="VALID")


@pytest.fixture
def engine(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'risk.sqlite'}")
    create_all(engine)
    yield engine
    engine.dispose()


def write(engine, *rows):
    with session_factory(engine).begin() as session:
        for row in rows:
            session.add(row)
            session.flush()


def trade(engine, quantity_open=600, contract=True):
    opened = NOW - timedelta(hours=2)
    c = CONTRACT
    if contract:
        write(engine, Contract(
            instrument_key=c.instrument_key, expiry=c.expiry, symbol="AAA", kind="CE",
            strike=c.strike, lot_size=100, tick_size=0.05, trading_symbol="AAA CE",
            first_seen=date(2026, 12, 1), last_seen=NOW.date(), **SOURCE,
        ))  # fmt: skip
    write(
        engine,
        UniverseMember(trade_date=NOW.date(), symbol="AAA", instrument_key="NSE_EQ|AAA",
                       eligible=True, **SOURCE),
        SignalRow(id="s1", dedupe_key="k", symbol="AAA", decision="BUY CE", as_of=opened,
                  expires_at=NOW, payload={}),
        PositionRow(id="p1", signal_id="s1", symbol="AAA", instrument_key=c.instrument_key,
                    option_type="CE", expiry=c.expiry, lot_size=100, quantity_opened=1000,
                    quantity_open=quantity_open, entry_price=50, stop_loss=40, opened_at=opened,
                    state={}),
        FillRow(id="f1", position_id="p1", side="OPEN", quantity=1000, price=50, costs=30,
                reason="entry", at=opened),
        FillRow(id="f2", position_id="p1", side="CLOSE", quantity=400, price=60, costs=20,
                reason="target 1", at=NOW - timedelta(hours=1)),
    )  # fmt: skip


def test_an_empty_database_is_an_empty_account(engine):
    assert RiskStore(engine).account(NOW) == Account(halted=False)


def test_the_account_survives_a_restart(engine):
    trade(engine)
    account = RiskStore(engine).account(NOW)
    (held,) = account.positions
    assert held.quantity_at(NOW) == 600 and held.contract.strike == CONTRACT.strike
    assert held.stock.instrument_key == "NSE_EQ|AAA"
    risk = PortfolioRiskManager(CONFIG, SECTORS).review(NOW, MARKET, account)
    assert risk.cash == 50_00_000 - 50_000 - 30 + 24_000 - 20
    assert RiskStore(engine).account(NOW - timedelta(hours=3)).positions == ()


@pytest.mark.parametrize("fault", [{"quantity_open": 1000}, {"contract": False}])
def test_an_account_that_does_not_add_up_is_not_used(engine, fault, caplog):
    trade(engine, **fault)
    assert RiskStore(engine).account(NOW) is None
    assert "p1" in caplog.text


def test_the_emergency_stop_is_kept_and_needs_a_reason(engine):
    store = RiskStore(engine)
    with pytest.raises(ValueError, match="why"):
        store.halt(" ", NOW)
    store.halt("bad prices", NOW)
    account = RiskStore(engine).account(NOW)
    assert account.halted and account.halt_reason == "bad prices"
    # A scan that looks at the start of its five minutes must see it too.
    assert store.account(NOW - timedelta(minutes=4)).halted
    store.resume("prices are fine", NOW + timedelta(minutes=5))
    after = store.account(NOW + timedelta(minutes=5))
    assert not after.halted and after.drawdown_reset_at is None


def equity(store, value, at):
    risk = PortfolioRiskManager(CONFIG, SECTORS).review(NOW, MARKET, Account(halted=False))
    return store.record(risk.model_copy(update={"equity": value, "as_of": at}))


def test_the_peak_and_today_s_low_are_remembered(engine):
    store = RiskStore(engine)
    days = [(5, 51e5), (4, 56e5), (3, 52e5)]
    for ago, value in days:
        assert equity(store, value, NOW - timedelta(days=ago))
    for minutes, value in [(30, 50.5e5), (20, 50.1e5), (10, 50.4e5), (10, 50.3e5)]:
        assert equity(store, value, NOW - timedelta(minutes=minutes))
    assert not equity(store, None, NOW)
    assert [m.equity for m in store.account(NOW).marks] == [56e5, 50.1e5]

    store.resume("accepted", NOW - timedelta(days=3, minutes=1), accept_drawdown=True)
    account = store.account(NOW)
    assert [m.equity for m in account.marks] == [52e5, 50.1e5]
    assert account.drawdown_reset_at == NOW - timedelta(days=3, minutes=1)
