"""Which options the live feed and the chains follow because of paper trading."""

from datetime import date, timedelta
from types import SimpleNamespace

import pytest
from data_helpers import ist

from falcon.core.db import Contract, PositionRow, SignalRow, UniverseMember, session_factory
from falcon.data import __main__ as cli

DAY = date(2026, 12, 28)
NOW = ist(DAY, 11)
JAN, FEB, MAR = date(2027, 1, 25), date(2027, 2, 22), date(2027, 3, 29)
SOURCE = dict(source="test", data_ts=NOW, received_ts=NOW, status="VALID")


def signal(id, key, expiry, valid_until):
    plan = {"contract": {"instrument_key": key, "symbol": "AAA", "expiry": expiry.isoformat()}}
    return SignalRow(id=id, dedupe_key=id, symbol="AAA", decision="BUY CE", as_of=NOW,
                     expires_at=valid_until, payload={"plan": plan})  # fmt: skip


@pytest.fixture
def app(box, monkeypatch):
    asked = []

    def chain(symbol, key, expiry, contracts):
        asked.append((symbol, expiry, sorted(contracts)))

    app = cli.App.__new__(cli.App)
    app.config, app.log = box.config, box.log
    app.store = SimpleNamespace(sessions=session_factory(box.engine))
    app.client, app.asked = SimpleNamespace(chain=chain), asked
    monkeypatch.setattr(cli, "now", lambda: NOW)
    with app.store.sessions.begin() as session:
        for symbol in ("AAA", "BBB"):
            session.add(UniverseMember(trade_date=DAY, symbol=symbol, eligible=True, reason=None,
                                       instrument_key=f"NSE_EQ|{symbol}", **SOURCE))  # fmt: skip
            for expiry in (JAN, FEB, MAR):
                session.add(Contract(
                    instrument_key=f"{symbol}-{expiry:%b}", expiry=expiry, symbol=symbol, kind="CE",
                    strike=100, lot_size=10, tick_size=0.05, trading_symbol="x", first_seen=DAY,
                    last_seen=DAY, **SOURCE))  # fmt: skip
        session.add(signal("s1", "AAA-Jan", JAN, NOW - timedelta(minutes=1)))
    return app


def hold(app, key, expiry, quantity):
    with app.store.sessions.begin() as session:
        session.add(PositionRow(
            id="p1", signal_id="s1", symbol="AAA", instrument_key=key, option_type="CE",
            expiry=expiry, lot_size=10, quantity_opened=10, quantity_open=quantity, entry_price=5,
            stop_loss=4, opened_at=NOW, state={}))  # fmt: skip


def test_held_options_and_valid_signals_are_followed(app):
    assert app.paper_options() == []  # The only signal has expired.
    hold(app, "AAA-Mar", MAR, 10)
    with app.store.sessions.begin() as session:
        session.add(signal("s2", "AAA-Feb", FEB, NOW + timedelta(minutes=5)))
    assert app.paper_options() == [("AAA-Mar", "AAA", MAR), ("AAA-Feb", "AAA", FEB)]


def test_a_closed_position_is_not_followed(app):
    hold(app, "AAA-Mar", MAR, 0)
    assert app.paper_options() == []


def test_the_chain_of_a_held_option_is_refreshed_too(app):
    hold(app, "AAA-Mar", MAR, 10)
    app.refresh_chains()
    assert sorted(app.asked) == [
        ("AAA", JAN, ["AAA-Jan"]), ("AAA", MAR, ["AAA-Mar"]), ("BBB", JAN, ["BBB-Jan"]),
    ]  # fmt: skip


def test_near_an_expiry_the_next_month_is_stored_as_well(app, monkeypatch):
    monkeypatch.setattr(cli, "now", lambda: ist(JAN - timedelta(days=12), 11))
    app.refresh_chains()
    assert sorted((s, e) for s, e, _ in app.asked) == [
        ("AAA", JAN), ("AAA", FEB), ("BBB", JAN), ("BBB", FEB),
    ]  # fmt: skip
