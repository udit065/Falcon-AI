from datetime import date, datetime, timedelta

import pytest
from sqlalchemy import func, select

from falcon.contracts import (
    Bias,
    Component,
    Contract,
    DataStatus,
    Decision,
    Evidence,
    OptionType,
    PortfolioRisk,
    Probability,
    Provenance,
    ScenarioResult,
    Signal,
    TradePlan,
)
from falcon.core.clock import IST
from falcon.core.db import (
    EntryRow,
    FillRow,
    PositionRow,
    SignalRow,
    create_all,
    make_engine,
    session_factory,
)
from falcon.dashboard import outside, views
from falcon.dashboard.read import Reader, made_up
from falcon.news import ENGINE as NEWS
from falcon.pipeline.store import ScanStore, signal_id
from falcon.risk import RiskStore
from falcon.risk.config import load as load_risk
from falcon.testing import FakeMarket, WithExternal
from falcon.traps import DETECTOR

NOON = datetime(2026, 12, 28, 12, 0, tzinfo=IST)


def evidence(symbol, at, component=Component.SMC, source="upstox", **changes):
    values = dict(
        component=component, engine="test", symbol=symbol, as_of=at, status=DataStatus.VALID,
        bias=Bias.BULLISH, strength=0.5, reasons=("because",),
        provenance=(Provenance(source=source, data_ts=at, received_ts=at),),
    )  # fmt: skip
    return Evidence(**{**values, **changes})


def plan(symbol):
    return TradePlan(
        contract=Contract(
            instrument_key=f"NSE_FO|{symbol}", symbol=symbol, kind="CE", expiry=date(2027, 1, 25),
            strike=100, lot_size=500, tick_size=0.05, trading_symbol=f"{symbol} 100 CE",
        ),
        entry=10, entry_low=9.9, entry_high=10.1, stop_loss=7, target1=13, target2=16, target3=20,
        risk_reward=2, expected_holding="up to 3 days",
    )  # fmt: skip


def signal(symbol="AAA", decision=Decision.WATCH, at=NOON, score=30, found=None, **changes):
    values = dict(
        id=signal_id(symbol, at), symbol=symbol, decision=decision, as_of=at,
        expires_at=at + timedelta(minutes=15), score=score, coverage=60, data_quality=1,
        evidence=(evidence(symbol, at),) if found is None else found,
        reasons=("Good setup.", "Not a BUY: portfolio risk was not checked."),
        invalidation=("It falls.",),
        plan=None if decision is Decision.NO_TRADE else plan(symbol),
    )  # fmt: skip
    return Signal(**{**values, **changes})


@pytest.fixture
def db(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'x.sqlite'}")
    create_all(engine)
    yield engine
    engine.dispose()


def test_an_empty_database_is_not_ready(tmp_path, db):
    bare = make_engine(f"sqlite:///{tmp_path / 'bare.sqlite'}")
    assert not Reader(bare).ready()
    bare.dispose()
    assert not Reader(db).ready()
    assert Reader(db).scan() is None


def test_the_dashboard_shows_exactly_the_stored_signal(db):
    original = signal()
    ScanStore(db).save(original)
    assert Reader(db).scan().signals == (original,)


def test_a_scan_that_is_still_running_keeps_the_earlier_signals(db):
    store = ScanStore(db)
    for symbol in ("AAA", "BBB"):
        store.save(signal(symbol))
    store.save(signal("AAA", at=NOON + timedelta(minutes=5), score=40))
    scan = Reader(db).scan()
    assert {s.symbol: s.score for s in scan.signals} == {"AAA": 40, "BBB": 30}
    assert scan.waiting == 1
    assert scan.as_of == NOON + timedelta(minutes=5)


def test_yesterdays_signals_are_not_mixed_in(db):
    store = ScanStore(db)
    store.save(signal("OLD", at=NOON - timedelta(days=1)))
    store.save(signal("NEW"))
    assert [s.symbol for s in Reader(db).scan().signals] == ["NEW"]


def test_reading_writes_nothing(db):
    ScanStore(db).save(signal())
    with db.connect() as connection:
        before = connection.exec_driver_sql("PRAGMA data_version").scalar()
        reader = Reader(db)
        reader.scan(), reader.positions(), reader.history("AAA"), reader.prices("AAA", NOON)
        reader.stock_list(), reader.data_problems()
        assert connection.exec_driver_sql("PRAGMA data_version").scalar() == before
    with session_factory(db)() as session:
        assert session.scalar(select(func.count()).select_from(SignalRow)) == 1


def test_paper_trades_are_counted_after_costs(db):
    ScanStore(db).save(signal("AAA"))
    ScanStore(db).save(signal("BBB"))
    with session_factory(db).begin() as session:
        for symbol, left in (("AAA", 500), ("BBB", 0)):
            session.add(
                PositionRow(
                    id=symbol, signal_id=signal_id(symbol, NOON), symbol=symbol,
                    instrument_key=f"NSE_FO|{symbol}", option_type="CE", expiry=date(2027, 1, 25),
                    lot_size=500, quantity_opened=1000, quantity_open=left, entry_price=10,
                    stop_loss=7, opened_at=NOON, closed_at=None if left else NOON,
                    state={
                        "plan": {"contract": {"trading_symbol": f"{symbol} 100 CE"}},
                        "last_bid": 12, "last_bid_at": NOON.isoformat(), "targets_hit": 1,
                    },
                )
            )  # fmt: skip
        session.flush()
        for name, position, side, quantity, price in (
            ("1", "AAA", "OPEN", 1000, 10), ("2", "AAA", "CLOSE", 500, 13),
            ("3", "BBB", "OPEN", 1000, 10), ("4", "BBB", "CLOSE", 1000, 7),
        ):  # fmt: skip
            session.add(
                FillRow(
                    id=name, position_id=position, side=side, quantity=quantity, price=price,
                    costs=50, reason="stop", at=NOON,
                )
            )  # fmt: skip
    found = {p.symbol: p for p in Reader(db).positions()}
    assert found["AAA"].realised == 500 * 3 - 100
    assert found["AAA"].unrealised == 500 * 2  # at the bid, not the last trade
    assert found["BBB"].realised == -3000 - 100
    result = views.performance(list(found.values()))
    assert (result["trades"], result["won"], result["total"]) == (1, 0, -3100)
    assert result["profit_factor"] == 0
    assert list(views.open_trades(list(found.values()))["Option"]) == ["AAA 100 CE"]
    assert list(views.journal(list(found.values()))["Option"]) == ["BBB 100 CE"]


def test_a_buy_without_a_trade_keeps_its_reason(db):
    for symbol, outcome in (("AAA", "REFUSED"), ("BBB", "OPENED")):
        ScanStore(db).save(signal(symbol, Decision.BUY_CE))
        with session_factory(db).begin() as session:
            session.add(
                EntryRow(
                    signal_id=signal_id(symbol, NOON), at=NOON, outcome=outcome,
                    reason="Risk: 5 of 5 positions are open.", payload={},
                )
            )  # fmt: skip
    table = views.entries(Reader(db).entries())
    assert list(table["Stock"]) == ["AAA"]
    assert table["Why"][0].startswith("Risk")


def test_an_untested_chance_is_never_a_number():
    chance = Probability(
        target1=0.5, target2=0.3, stop_loss=0.4, expected_pnl_per_lot=100,
        expected_holding_days=2, calibrated=False, sample_size=0,
    )  # fmt: skip
    untested = signal("AAA").model_copy(update={"probability": chance})
    assert outside.chances([untested]).empty
    tested = chance.model_copy(update={"calibrated": True})
    table = outside.chances([untested.model_copy(update={"probability": tested})])
    assert table["Reaches target 1 %"][0] == 50


def test_world_news_is_one_row_a_story_and_only_web_links_open():
    def told(symbol, sentiment, url="javascript:alert(1)"):
        story = {
            "headline": "Oil jumps", "topic": "Crude oil shock", "sentiment": sentiment,
            "impact": "HIGH", "duration": "INTRADAY", "reliability": "UNVERIFIED",
            "published": NOON.isoformat(), "url": url,
        }  # fmt: skip
        found = Evidence.unknown(Component.EVENTS_NEWS, "news", symbol, NOON, "Too old.")
        return signal(symbol, found=(found.model_copy(update={"metrics": {"news": [story]}}),))

    signals = [told("AAA", "POSITIVE"), told("BBB", "NEGATIVE")]
    table = outside.world_news(signals)
    assert len(table) == 1
    assert (table["Helps"][0], table["Hurts"][0], table["Link"][0]) == ("AAA", "BBB", None)
    assert outside.company_news(signals).empty
    assert outside.problem(signals, "news") == "Too old."
    assert outside.problem(signals, "ai") == "Nothing was looked up yet."


def test_the_risk_page_shows_the_last_check_and_the_emergency_stop(db):
    assert Reader(db).risk() is None and Reader(db).stopped() is None
    store = RiskStore(db)
    for minutes, equity in ((0, 5_000_000), (5, 4_950_000)):
        store.record(
            PortfolioRisk(
                as_of=NOON + timedelta(minutes=minutes), capital=5_000_000, cash=equity,
                equity=equity, day_pnl=0, day_low_pnl=0, drawdown_pct=0, open_positions=1,
                premium_deployed=0, premium_at_risk=0, halted=False,
                scenarios=(ScenarioResult(name="gap_against_5", pnl=-9000),),
            )
        )  # fmt: skip
    risk = Reader(db).risk()
    assert risk.equity == 4_950_000
    assert views.scenarios(risk)["What happens"][0] == "Every stock moves 5% against its trade"
    store.halt("Checking a price", NOON)
    assert Reader(db).stopped() == "Checking a price"
    store.resume("Fine again", NOON)
    assert Reader(db).stopped() is None


def test_every_configured_scenario_has_plain_words():
    for name in load_risk().scenarios:
        assert views.scenario(name) != name.replace("_", " ").capitalize()
    assert views.scenario("gap_against_5_iv_crush_weekend") == (
        "Every stock moves 5% against its trade, option volatility (IV) drops sharply and "
        "a weekend passes"
    )
    assert views.scenario("iv_spike_30_market_down_5") == (
        "Option volatility (IV) jumps 30% and the market falls 5%"
    )
    assert views.scenario("new_name_7") == "New name 7"


def test_made_up_prices_are_recognised():
    assert not made_up([signal()])
    fake = signal(found=(evidence("AAA", NOON, source="synthetic"),))
    assert made_up([signal(), fake])


def test_ranking_puts_buys_first_and_marks_old_signals():
    signals = [
        signal("LOW", Decision.NO_TRADE, score=90),
        signal("SEEN", score=50),
        signal("BEST", Decision.BUY_CE, score=40),
    ]
    table = views.scanner(signals, NOON + timedelta(minutes=15))
    assert list(table["Stock"]) == ["BEST", "SEEN", "LOW"]
    assert set(table["Valid"]) == {"Expired"}
    assert set(views.scanner(signals, NOON)["Valid"]) == {"Yes"}
    assert [s.symbol for s in views.ideas(signals, "CE")] == ["BEST", "SEEN"]
    assert views.ideas(signals, "PE") == []


def test_the_score_table_has_all_eleven_parts_and_hides_no_gap():
    unknown = Evidence.unknown(Component.FUTURES_OI, "futures", "AAA", NOON, "No futures candles.")
    table = views.points(signal(found=(evidence("AAA", NOON), unknown))).set_index("Part")
    assert len(table) == 11 and table["Weight"].sum() == 100
    assert table.loc["Smart money (SMC)", "Strength"] == 50
    assert table.loc["Futures and OI", "View"] == "UNKNOWN"
    assert table.loc["Futures and OI", "Why"] == "No futures candles."
    assert table.loc["AI model", "View"] == "UNKNOWN"


def test_every_view_accepts_a_stock_without_any_evidence():
    bare = signal("AAA", Decision.NO_TRADE, found=())
    for view in (views.smc, views.futures, views.sectors, views.freshness, views.gaps):
        assert view([bare]).empty
    assert views.zones(bare).empty
    for view in (
        outside.holdings, outside.results, outside.due, outside.upcoming, outside.announced,
        outside.world_news, outside.company_news, outside.world_markets, outside.predictions,
        outside.chances,
    ):  # fmt: skip
        assert view([bare]).empty
    assert outside.flows([bare]) == {}
    assert views.chain(bare) is None and views.market([bare]) is None
    assert views.strikes({}).empty


@pytest.mark.parametrize(
    "value, text",
    [(0, "₹0"), (999, "₹999"), (100000, "₹1,00,000"), (-1234567, "-₹12,34,567"), (None, "UNKNOWN")],
)
def test_rupees(value, text):
    assert views.rupees(value) == text


def test_engine_names_become_words_only_as_labels():
    assert views.readable("price_momentum: up") == "Price momentum: up"
    assert views.readable("By fake_breakout (TRAP): x") == "By fake breakout (TRAP): x"
    assert views.readable("The regime changed") == "The regime changed"


@pytest.mark.parametrize("ages, about", [((200, 5), "News about TCS"), ((5, 200), "World news")])
def test_a_stock_blocked_for_old_news_is_recognised_in_the_engines_own_words(ages, about):
    checked = {
        key: NOON - timedelta(minutes=age)
        for key, age in zip((("news", "TCS"), ("world_news", None)), ages, strict=True)
    }
    market = WithExternal(FakeMarket("TCS", days=30), [], checked)
    told = NEWS.evaluate(market.stock, NOON, market, market)
    report = DETECTOR.check(market.stock, OptionType.CE, NOON, market, evidence=told)
    # As the decision engine writes it.
    reasons = [f"Blocked by {f.kind} ({f.state}): {f.detail}" for f in report.blockers]
    assert any(about in r for r in reasons) and views.old_news([reasons, ["x"], []]) == 1
    results = "Blocked by stale_data (TRAP): Company results are old (newest: Jun 2025)."
    assert views.old_news([[results]]) == 0
