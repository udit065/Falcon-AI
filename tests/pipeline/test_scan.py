from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import func, select

from falcon.contracts import (
    Bias,
    Component,
    DataStatus,
    Decision,
    Evidence,
    Probability,
    Provenance,
    Timeframe,
)
from falcon.core.clock import IST, bar_close
from falcon.core.db import EvidenceRow, SignalRow, create_all, make_engine, session_factory
from falcon.core.registry import engines
from falcon.core.safety import SafetyViolation
from falcon.data.config import DataConfig
from falcon.data.market import DbMarketData
from falcon.data.quality import QualityLog
from falcon.data.store import Store
from falcon.decision import DecisionConfig, DecisionEngine
from falcon.pipeline import workers
from falcon.pipeline.__main__ import main, report
from falcon.pipeline.config import PipelineConfig, load
from falcon.pipeline.demo import DemoMarket
from falcon.pipeline.memo import Memo
from falcon.pipeline.scan import Scanner, scan_time
from falcon.pipeline.store import ScanStore
from falcon.start.processes import free_memory
from falcon.strikes import SELECTOR
from falcon.testing import FakeMarket
from falcon.traps import DETECTOR
from falcon.universe import StoredUniverse
from falcon.universe.config import UniverseConfig
from falcon.universe.instruments import Snapshot

RELEASE_1 = {
    Component.TREND_STRUCTURE, Component.SMC, Component.PRICE_MOMENTUM, Component.VOLUME_VWAP,
    Component.FUTURES_OI, Component.CHAIN_GREEKS, Component.LIQUIDITY,
}  # fmt: skip


def decider():
    return DecisionEngine(SELECTOR, DETECTOR)


@pytest.fixture
def db(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'scan.sqlite'}")
    create_all(engine)
    yield engine
    engine.dispose()


def counts(db):
    with session_factory(db)() as session:
        return tuple(
            session.scalar(select(func.count()).select_from(t)) for t in (SignalRow, EvidenceRow)
        )


class Steady:
    """An engine whose answer the test chooses."""

    name = "steady"
    components = (Component.TREND_STRUCTURE,)

    def __init__(self, answer=None, strength=1.0):
        self.answer = answer
        self.strength = strength

    def evaluate(self, stock, as_of, data, universe):
        if self.answer:
            return self.answer(stock, as_of)
        return (self.good(stock, as_of),)

    def good(self, stock, as_of, **changes):
        bar = Provenance(source="t", data_ts=as_of, received_ts=as_of, quality=0.9)
        values = dict(
            component=Component.TREND_STRUCTURE, engine=self.name, symbol=stock.symbol,
            as_of=as_of, status=DataStatus.VALID, bias=Bias.BULLISH, strength=self.strength,
            reasons=("up",), provenance=(bar,), invalidation=("it turns",),
        )  # fmt: skip
        return Evidence(**{**values, **changes})


def scanner(db, market, found, *, selector=SELECTOR, store=None, risk=None, chance=None, **config):
    easy = {"watch_min_score": 10, "watch_min_lead": 5, "watch_min_coverage": 10}
    decider = DecisionEngine(
        selector, DETECTOR, DecisionConfig(**easy | config), risk=risk, probability=chance
    )
    return Scanner(market, market, found, decider, store or ScanStore(db), PipelineConfig())


# The whole thing on made-up stocks


def test_full_scan_twice_stores_everything_once(db):
    market = DemoMarket.sample()
    scan = Scanner(market, market, engines(), decider(), ScanStore(db), load())
    first = scan.run(market.end)
    assert not first.failed_stocks and not first.failed_engines
    assert len(first.rows) == 6
    assert {r.signal.decision for r in first.rows} == {Decision.WATCH, Decision.NO_TRADE}
    for row in first.rows:
        assert {e.component for e in row.signal.evidence} >= RELEASE_1
        assert bool(row.signal.plan) is (row.signal.decision is Decision.WATCH)
    decisions = {r.signal.symbol: r.signal.decision for r in first.rows}
    assert decisions["DEMOUP"] is Decision.WATCH
    assert decisions["DEMOEMPTY"] is Decision.NO_TRADE

    before = counts(db)
    second = scan.run(market.end)
    assert counts(db) == before == (6, sum(len(r.signal.evidence) for r in first.rows))
    stored = {s.symbol: s for s in ScanStore(db).latest()}
    assert stored == {r.signal.symbol: r.signal for r in second.rows}
    assert "not a buy signal" in report(second, 2) and "4 more" in report(second, 2)


# Failures


def bad_answers():
    good = Steady().good

    def crash(stock, as_of):
        raise RuntimeError("broken")

    return {
        "raises": crash,
        "nothing": lambda s, t: (),
        "wrong time": lambda s, t: (good(s, t, as_of=t + timedelta(minutes=5)),),
        "wrong stock": lambda s, t: (good(s, t, symbol="OTHER"),),
        "cannot be stored": lambda s, t: (good(s, t, metrics={"x": object()}),),
        "wrong component": lambda s, t: (good(s, t, component=Component.SMC),),
    }


@pytest.mark.parametrize("kind", bad_answers())
def test_a_failing_engine_is_unknown_and_the_others_go_on(db, kind):
    market = FakeMarket(days=5)
    found = {"bad": Steady(bad_answers()[kind]), "good": Steady()}
    result = scanner(db, market, found).run(market.end)
    assert result.failed_engines == {"bad": 1} and not result.failed_stocks
    bad, good = result.rows[0].signal.evidence
    assert bad.status is DataStatus.UNKNOWN and "failed" in bad.warnings[0]
    assert good.status is DataStatus.VALID
    assert "PROBLEM: bad failed on 1 stocks" in report(result, 0)


def test_a_failing_stock_does_not_stop_the_scan(db):
    class Store(ScanStore):
        def save(self, signal):
            if signal.symbol == "DEMODOWN":
                raise OSError("disk")
            super().save(signal)

    market = DemoMarket.sample()
    result = scanner(db, market, {"steady": Steady()}, store=Store(db)).run(market.end)
    assert result.failed_stocks == {"DEMODOWN": "OSError"}
    assert len(result.rows) == 5 and counts(db) == (5, 5)


def test_failing_strike_selection_means_no_trade(db):
    def pick(*_):
        raise RuntimeError

    market = FakeMarket(days=30)
    result = scanner(db, market, {"s": Steady()}, selector=SimpleNamespace(pick=pick)).run(
        market.end
    )
    assert result.rows[0].signal.decision is Decision.NO_TRADE
    assert result.failed_engines == {"strikes": 1}


# When a stock is worth watching


def test_watch_needs_every_condition(db):
    market = FakeMarket(days=60)

    def decide(at=None, source=market, strength=1.0, **config):
        found = {"s": Steady(strength=strength)}
        return scanner(db, source, found, **config).run(at or market.end).rows[0].signal

    good = decide()
    assert good.decision is Decision.WATCH
    assert good.data_quality == 0.9 and good.invalidation[-1] == "trend_structure: it turns"
    assert any("Contract to watch: TESTCO" in r for r in good.reasons)

    monday = datetime(2026, 12, 28, 10, 0, tzinfo=IST)
    for signal, why in [
        (decide(watch_min_coverage=50), "valid data"),
        (decide(strength=0.5), "below 10"),
        (decide(watch_min_lead=16), "No clear direction"),
        (decide(at=monday), "STALE"),
        (decide(source=FakeMarket(days=5, missing=frozenset({"candles"}))), "UNKNOWN"),
        (decide(source=FakeMarket(days=60, missing=frozenset({"chain"}))), "No suitable CE"),
        (decide(source=FakeMarket(days=60, stale_minutes=60)), "No suitable CE"),
    ]:
        assert signal.decision is Decision.NO_TRADE
        assert any(why in reason for reason in signal.reasons), (why, signal.reasons)


@pytest.mark.parametrize(
    ("clock", "expected"),
    [
        ("10:07:59", "10:05"),
        ("15:36:00", "15:35"),
        ("15:42:00", "15:35"),  # The day's close is not known until 15:45.
        ("15:45:10", "15:45"),
        ("20:03:00", "20:00"),
    ],
)
def test_scan_time(clock, expected):
    day = "2026-12-28T"
    moment = datetime.fromisoformat(day + clock).replace(tzinfo=IST)
    assert scan_time(moment) == datetime.fromisoformat(day + expected).replace(tzinfo=IST)


def test_memo_reads_once_and_never_shortens_an_answer():
    market = FakeMarket(days=5)
    asked = []

    class Source:
        def candles(self, *arguments):
            asked.append(arguments[-1])
            return market.candles(*arguments)

    source = Source()
    memo = Memo(source)
    key = market.stock.instrument_key
    for limit in (10, 4, 30, 30, 0):
        want = market.candles(key, Timeframe.M5, market.end, limit)
        assert memo.candles(key, Timeframe.M5, market.end, limit) == want
    assert asked == [10, 30]
    assert memo.source is source


def test_a_buy_is_not_repeated_while_it_is_valid(db):
    """Every safeguard is passed by hand here, to follow a BUY through the store."""
    market = FakeMarket(days=60)
    ready = Probability(
        target1=0.6, target2=0.4, stop_loss=0.3, expected_pnl_per_lot=100,
        expected_holding_days=2, calibrated=True, sample_size=500,
    )  # fmt: skip
    scan = scanner(
        db, market, {"s": Steady()}, risk=lambda *_: (), chance=lambda *_: ready,
        min_buy_score=10, buy_min_lead=5, buy_min_coverage=10,
    )  # fmt: skip
    first = market.end.replace(hour=11, minute=0)

    def decision(minutes):
        return scan.run(first + timedelta(minutes=minutes)).rows[0].signal

    bought = decision(0)
    assert bought.decision is Decision.BUY_CE
    assert decision(0) == bought  # The same moment again is the same signal, not a repeat.
    repeat = decision(5)
    assert repeat.decision is Decision.WATCH
    assert any("still valid" in reason for reason in repeat.reasons)
    assert [s.id for s in ScanStore(db).live_buys(first + timedelta(minutes=5))] == [bought.id]
    assert ScanStore(db).live_buys(first - timedelta(minutes=5)) == []
    assert decision(15).decision is Decision.BUY_CE


# The real database classes and worker processes


def fill(db, market):
    """Stores one FakeMarket the way pieces A and B store real data."""
    clock = [market.end]
    store = Store(db, DataConfig(), QualityLog(session_factory(db)), lambda: clock[0])

    def known(key, start, timeframe):
        return bar_close(start, timeframe)

    stock, on = market.stock, market.end.date()
    contracts = market.contracts(stock.symbol, on)
    futures = [c.instrument_key for c in contracts if c.kind == "FUT"]
    for key in (stock.instrument_key, *futures):
        for timeframe in (Timeframe.M5, Timeframe.D1):
            bars = market.candles(key, timeframe, market.end, 10**6)
            store.save_candles(key, bars, "test", known=known)
    for minutes in (60, 0):
        clock[0] = market.end - timedelta(minutes=minutes)
        store.save_chain(market.chain(stock.symbol, market.expiry, clock[0]))
    return stock, contracts


def test_same_result_from_the_database_and_from_worker_processes(db):
    markets = [FakeMarket("ALPHA", trend=0.004, seed=1), FakeMarket("BETA", trend=-0.002, seed=2)]
    end = markets[0].end
    snapshot = Snapshot(end.date(), end, end)
    for market in markets:
        stock, contracts = fill(db, market)
        snapshot.stocks[stock.symbol] = stock.model_copy(update={"sector": None})
        snapshot.contracts |= {(c.instrument_key, c.expiry): c for c in contracts}
    universe = StoredUniverse(db, UniverseConfig(min_stocks=1))
    universe.save(snapshot)

    scan = Scanner(
        DbMarketData(db, DataConfig()), universe, engines(), decider(), ScanStore(db), load()
    )
    here = scan.run(end)
    assert not here.failed_engines and not here.failed_stocks
    with workers.pool(2, str(db.url)) as pool:
        there = scan.run(end, pool=pool)
    assert [r.signal for r in there.rows] == [r.signal for r in here.rows]

    joined = DemoMarket(markets)
    fake = Scanner(joined, joined, engines(), decider(), ScanStore(db), load()).run(end)
    for real, made_up in zip(here.rows, fake.rows, strict=True):
        assert real.signal.symbol == made_up.signal.symbol
        assert real.rating.coverage == made_up.rating.coverage
        # The databases hold two chains, the made-up market has one for every minute.
        assert real.rating.score == pytest.approx(made_up.rating.score, abs=1)


@pytest.mark.parametrize(
    ("free", "size"), [(None, 8), (4000, 8), (900, 6), (600, 3), (450, 1), (260, 1), (0, 1)]
)
def test_fewer_processes_when_memory_is_short(monkeypatch, free, size):
    monkeypatch.setattr(workers.os, "cpu_count", lambda: 12)
    monkeypatch.setattr(workers, "free_memory", lambda: free)
    assert workers.count(PipelineConfig(), 224) == size
    assert workers.count(PipelineConfig(workers=5), 224) == 5  # The owner's number stands.


def test_the_free_memory_of_this_computer_is_read():
    assert 0 < free_memory() < 10_000_000


# Command line


def test_command_line(monkeypatch, tmp_path, capsys):
    path = tmp_path / "real.sqlite"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{path}")
    assert main(["scan", "--demo", "demoup", "demoempty"]) == 0
    out = capsys.readouterr().out
    assert "made up" in out and "2 stocks" in out
    assert not path.exists()  # The demo keeps out of the real database.
    assert main(["scan"]) == 2
    assert "falcon.universe refresh" in capsys.readouterr().err
    assert main(["scan", "--demo", "NIFTY"]) == 2
    with pytest.raises(SystemExit):
        main(["scan", "--at", "2999-01-01T10:00"])
    monkeypatch.setenv("LIVE_TRADING", "true")
    with pytest.raises(SafetyViolation):
        main(["scan", "--demo"])
