import gzip
import json
from datetime import UTC, date, datetime, time, timedelta

import httpx
import pytest
from sqlalchemy import func, select

from falcon.contracts import DataStatus, Universe
from falcon.core.clock import IST
from falcon.core.db import Contract as ContractRow
from falcon.core.db import (
    DataQualityLog,
    ExternalEvent,
    UniverseMember,
    create_all,
    make_engine,
    session_factory,
)
from falcon.testing import FakeMarket
from falcon.universe import StoredUniverse, stock_liquidity
from falcon.universe.config import UniverseConfig, load
from falcon.universe.instruments import InstrumentFile, UniverseError, download, parse

MON, TUE, WED = (date(2026, 12, d) for d in (28, 29, 30))
JAN, FEB = date(2027, 1, 25), date(2027, 2, 23)
CONFIG = UniverseConfig(min_stocks=1, max_drop_pct=50)


def share(symbol):
    return {"segment": "NSE_EQ", "instrument_key": f"NSE_EQ|{symbol}", "trading_symbol": symbol}


def contract(symbol, kind="FUT", strike=0.0, expiry=JAN, lot=500, **changes):
    end = datetime.combine(expiry, time(23, 59, 59), IST)
    return {
        "segment": "NSE_FO", "underlying_type": "EQUITY", "underlying_symbol": symbol,
        "underlying_key": f"NSE_EQ|{symbol}", "instrument_type": kind, "strike_price": strike,
        "instrument_key": f"NSE_FO|{symbol}{kind}{strike:g}{expiry:%m}",
        "expiry": int(end.timestamp() * 1000), "lot_size": lot, "tick_size": 5.0,
        "trading_symbol": f"{symbol} {kind} {strike:g} {expiry}",
    } | changes  # fmt: skip


def stock(symbol, expiry=JAN, lot=500):
    legs = [contract(symbol, k, s, expiry, lot) for k in ("CE", "PE") for s in (100.0, 102.5)]
    return [share(symbol), contract(symbol, expiry=expiry, lot=lot), *legs]


def packed(records, day=TUE):
    stamp = datetime.combine(day, time(5, 24), IST)
    content = gzip.compress(json.dumps(records).encode())
    return InstrumentFile(content, stamp, stamp + timedelta(hours=1))


def snap(*groups, day=TUE):
    return parse(packed([r for g in groups for r in g], day))


@pytest.fixture
def engine(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'test.sqlite'}")
    create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def universe(engine):
    return StoredUniverse(engine, CONFIG)


def symbols(universe, on):
    return [s.symbol for s in universe.stocks(on)]


def count(engine, table):
    with session_factory(engine)() as session:
        return session.scalar(select(func.count()).select_from(table))


# Reading the file


def test_units_and_mapping_are_read_correctly():
    s = snap(stock("AAA"))
    assert s.trade_date == TUE and s.stocks["AAA"].instrument_key == "NSE_EQ|AAA"
    call = next(c for c in s.contracts.values() if c.kind == "CE" and c.strike == 102.5)
    assert (call.expiry, call.tick_size, call.lot_size) == (JAN, 0.05, 500)
    future = next(c for c in s.contracts.values() if c.kind == "FUT")
    assert future.strike is None


def test_index_contracts_never_get_in():
    index = {"underlying_type": "INDEX", "underlying_key": "NSE_INDEX|Nifty 50"}
    s = snap(
        stock("AAA"),
        [contract("NIFTY", **index)],
        [contract("NIFTYFPI", **index)],
        [contract("BANKNIFTY")],  # mislabelled as a stock
        [contract("NIFTYNEW", underlying_key="NSE_INDEX|New")],
    )
    assert set(s.stocks) == {"AAA"} and {c.symbol for c in s.contracts.values()} == {"AAA"}
    assert {issue for issue, _ in s.issues} == {"INDEX_CONTRACT", "INVALID"}


@pytest.mark.parametrize(
    "bad",
    [
        {"lot_size": 0}, {"lot_size": None}, {"tick_size": 0}, {"strike_price": 0.0},
        {"expiry": None}, {"expiry": "soon"}, {"instrument_type": "XX"}, {"underlying_key": None},
        {"instrument_key": "NSE_EQ|1"}, {"underlying_symbol": None},
    ],
)  # fmt: skip
def test_a_bad_record_is_left_out_and_counted(bad):
    s = snap(stock("AAA"), [contract("AAA", "CE", 110.0) | bad])
    assert len(s.contracts) == 5 and s.issues.total() == 1


def test_duplicates_are_dropped_and_conflicts_are_not_guessed():
    future = contract("AAA")
    s = snap(stock("AAA"), [future])
    assert len(s.contracts) == 5 and [i for i, _ in s.issues] == ["DUPLICATE"]
    s = snap(stock("AAA"), [future | {"lot_size": 999}, future])
    assert len(s.contracts) == 4 and "CONFLICT" in {i for i, _ in s.issues}


def test_expired_contracts_are_left_out_but_expiry_day_counts():
    s = snap(stock("OLD", MON), stock("LAST", TUE), stock("AAA"))
    assert set(s.stocks) == {"LAST", "AAA"}


def test_a_stock_needs_its_share_and_both_option_types():
    s = snap(stock("AAA"), stock("LOST")[1:], [share("FUTS"), contract("FUTS")])
    assert set(s.ineligible) == {"LOST", "FUTS"}


@pytest.mark.parametrize("content", [b"", b"not gzip", gzip.compress(b"{"), gzip.compress(b"{}")])
def test_a_damaged_file_is_refused(content):
    now = datetime.combine(TUE, time(6), IST)
    with pytest.raises(UniverseError):
        parse(InstrumentFile(content, now, now))


def test_a_cut_off_file_is_refused():
    whole = packed(stock("AAA"))
    with pytest.raises(UniverseError):
        parse(InstrumentFile(whole.content[:-20], whole.data_ts, whole.received_ts))


# Downloading


def client(*answers):
    answers = iter(answers)
    return httpx.Client(transport=httpx.MockTransport(lambda request: next(answers)))


def test_the_file_is_dated_in_indian_time(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    # 23:54 GMT on Monday is Tuesday morning in India.
    good = httpx.Response(
        200, content=b"x", headers={"last-modified": "Mon, 28 Dec 2026 23:54:19 GMT"}
    )
    file = download(CONFIG, client(httpx.Response(503), good))
    assert file.trade_date == TUE and file.data_ts.tzinfo is UTC


def test_download_failures_are_reported(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    for answers in ([httpx.Response(503)] * 3, [httpx.Response(403)], [httpx.Response(200)]):
        with pytest.raises(UniverseError):
            download(CONFIG, client(*answers))


# Storing and looking back


def test_it_follows_the_shared_interface(universe):
    assert isinstance(universe, Universe)


def test_lot_size_is_kept_per_contract(universe):
    universe.save(snap(stock("AAA", JAN, 500), stock("AAA", FEB, 400)))
    listed = universe.contracts("AAA", TUE)
    assert {(c.expiry, c.lot_size) for c in listed} == {(JAN, 500), (FEB, 400)}
    assert [c.kind for c in listed[:3]] == ["FUT", "CE", "PE"]


def test_past_dates_return_the_past_universe(universe, engine):
    universe.save(snap(stock("AAA"), stock("GONE"), day=MON))
    saved = universe.save(snap(stock("AAA"), stock("NEW"), day=TUE))
    assert (saved.added, saved.removed) == (("NEW",), ("GONE",))
    assert symbols(universe, MON) == ["AAA", "GONE"] and symbols(universe, TUE) == ["AAA", "NEW"]
    assert len(universe.contracts("GONE", MON)) == 5
    assert universe.contracts("NEW", MON) == () and universe.contracts("GONE", TUE) == ()
    universe.save(snap(stock("AAA"), stock("NEW"), day=WED))
    with session_factory(engine)() as session:
        row = session.get(UniverseMember, (WED, "GONE"))
        assert not row.eligible and row.reason == "No F&O contracts since the list of 2026-12-28."
        assert row.data_ts.date() == date(2026, 12, 29) and row.source == "upstox-instruments"


def test_nothing_is_known_before_the_first_list_or_long_after_the_last(universe):
    universe.save(snap(stock("AAA")))
    assert universe.stocks(MON) == () and universe.contracts("AAA", MON) == ()
    assert symbols(universe, TUE + timedelta(days=7)) == ["AAA"]
    assert universe.stocks(TUE + timedelta(days=8)) == ()
    assert universe.contracts("AAA", TUE + timedelta(days=8)) == ()


def test_expired_contracts_drop_out_before_the_next_list(universe):
    universe.save(snap(stock("AAA", TUE), stock("AAA", JAN), stock("LAST", TUE)))
    assert symbols(universe, TUE) == ["AAA", "LAST"]
    assert symbols(universe, WED) == ["AAA"] and universe.contracts("LAST", WED) == ()
    assert {c.expiry for c in universe.contracts("AAA", WED)} == {JAN}


def test_changed_terms_do_not_rewrite_the_past(universe, engine):
    universe.save(snap(stock("AAA", lot=500), day=MON))
    universe.save(snap(stock("AAA", lot=1000), day=TUE))
    saved = universe.save(snap(stock("AAA", lot=2000), day=WED))
    assert saved.changed_contracts == 5
    for day, lot in ((MON, 500), (TUE, 1000), (WED, 2000)):
        assert {c.lot_size for c in universe.contracts("AAA", day)} == {lot}


def test_a_renamed_stock_keeps_its_old_name_in_the_past(universe, engine):
    old = stock("OLDNAME")
    new = [r | {"underlying_symbol": "NEWNAME"} if "expiry" in r else r for r in old]
    universe.save(snap(old, stock("AAA"), day=MON))
    universe.save(snap(new, stock("AAA"), day=TUE))
    assert len(universe.contracts("OLDNAME", MON)) == 5
    assert universe.contracts("NEWNAME", MON) == ()
    assert len(universe.contracts("NEWNAME", TUE)) == 5
    assert universe.contracts("OLDNAME", TUE) == ()
    with session_factory(engine)() as session:
        assert "NEWNAME" in session.get(UniverseMember, (TUE, "OLDNAME")).reason


def test_a_reused_exchange_token_is_another_contract(universe):
    token = {"instrument_key": "NSE_FO|1"}
    universe.save(snap(stock("AAA"), [contract("AAA", "CE", 105.0, TUE) | token]))
    universe.save(snap(stock("AAA"), [contract("AAA", "PE", 95.0, JAN) | token], day=WED))
    first = [c for c in universe.contracts("AAA", TUE) if c.instrument_key == "NSE_FO|1"]
    later = [c for c in universe.contracts("AAA", WED) if c.instrument_key == "NSE_FO|1"]
    assert [(c.kind, c.strike) for c in first] == [("CE", 105.0)]
    assert [(c.kind, c.strike) for c in later] == [("PE", 95.0)]


def test_running_twice_adds_nothing(universe, engine):
    universe.save(snap(stock("AAA", lot=500), day=MON))
    tables = (UniverseMember, ContractRow, ExternalEvent, DataQualityLog)
    today = (stock("AAA", lot=600), [contract("BANKNIFTY")])
    universe.save(snap(*today))
    first = [count(engine, t) for t in tables]
    universe.save(snap(*today))
    assert [count(engine, t) for t in tables] == first
    assert {c.lot_size for c in universe.contracts("AAA", MON)} == {500}


def test_a_corrected_file_replaces_the_same_day(universe):
    universe.save(snap(stock("AAA"), stock("BBB"), day=MON))
    universe.save(snap(stock("AAA"), stock("BBB"), stock("WRONG")))
    universe.save(snap(stock("AAA")))
    assert symbols(universe, TUE) == ["AAA"]
    assert universe.contracts("WRONG", TUE) == () and universe.contracts("BBB", TUE) == ()
    assert len(universe.contracts("BBB", MON)) == 5


def test_an_older_or_shrunken_file_changes_nothing(universe):
    universe.save(snap(stock("AAA"), stock("BBB"), stock("CCC")))
    for bad in (snap(stock("AAA"), day=WED), snap(day=WED), snap(stock("ZZZ"), day=MON)):
        with pytest.raises(UniverseError):
            universe.save(bad)
    assert symbols(universe, WED) == ["AAA", "BBB", "CCC"]


# Liquidity and settings


def test_liquidity_is_the_median_turnover():
    market = FakeMarket()
    result = stock_liquidity(market.stock, market.end, market)
    assert result.status is DataStatus.VALID and result.turnover > 0


def test_liquidity_is_unknown_without_recent_data():
    gone, short = FakeMarket(missing=frozenset({"candles"})), FakeMarket(days=5)
    for market in (gone, short):
        result = stock_liquidity(market.stock, market.end, market)
        assert result.status is DataStatus.UNKNOWN and result.turnover is None
    late = stock_liquidity(short.stock, short.end + timedelta(days=30), FakeMarket())
    assert late.status is DataStatus.STALE and late.turnover is None


def test_the_settings_file_is_valid():
    assert load() == UniverseConfig()
