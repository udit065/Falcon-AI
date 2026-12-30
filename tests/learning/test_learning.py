from datetime import datetime, timedelta

import numpy as np
import pytest
from sqlalchemy import delete, select, update

from falcon.contracts import Bias, Candle, Component, DataStatus, Probability, Timeframe
from falcon.core.clock import IST
from falcon.core.db import (
    Base,
    EvidenceRow,
    PositionRow,
    SignalRow,
    create_all,
    make_engine,
    session_factory,
)
from falcon.learning import Lesson, Verdict, demo, lessons, load, review
from falcon.learning.__main__ import main
from falcon.learning.report import render
from falcon.learning.stats import average, difference, t_quantile
from falcon.learning.trades import After, Signals, signals
from falcon.management import Reason
from falcon.paper import PaperStore
from falcon.paper import load as load_paper
from falcon.paper.journal import Trade, closed, summary

CFG = load()
MONDAY = datetime(2026, 6, 1, 10, 30, tzinfo=IST)
NONE = Signals()


@pytest.fixture
def engine():
    engine = make_engine("sqlite://")
    create_all(engine)
    yield engine
    engine.dispose()


def one(engine, number=0, opened=MONDAY, **values):
    demo.add(engine, PaperStore(engine), number, opened, **({"won": False} | values))


def read(engine, now=MONDAY + timedelta(days=20), data=None):
    return lessons(engine, now, CFG, load_paper(), data)


def lesson(r=1.0, week=0, day=0, side="CE", symbol="DEMOA", exit="STOP", **values):
    opened = MONDAY + timedelta(days=7 * week + day)
    trade = Trade(
        symbol=symbol, contract="x", option_type=side, opened_at=opened,
        closed_at=opened + timedelta(hours=3), quantity=100, paid=50, sold=50, costs=0,
        net=r * 1000, r=r, reasons=(exit,),
    )  # fmt: skip
    values = {"targets_hit": int(r > 0), "peak_r": 1} | values
    return Lesson(trade=trade, exit=exit, **values)


def many(weeks=24, per_week=5, seed=1, mean=0.0, **values):
    rng = np.random.default_rng(seed)
    return [
        lesson(r=float(rng.normal(mean, 1)), week=w, day=d % 5, **values)
        for w in range(weeks) for d in range(per_week)
    ]  # fmt: skip


def after(weeks):
    return MONDAY + timedelta(days=7 * weeks - 2)


# Statistics


@pytest.mark.parametrize(
    ("tail", "freedom", "expected"), [(0.025, 7, 2.3646), (0.025, 1, 12.706), (0.0005, 30, 3.6460)]
)
def test_the_t_values_match_the_tables(tail, freedom, expected):
    assert t_quantile(tail, freedom) == pytest.approx(expected, rel=1e-3)


def test_ten_equal_trades_in_a_week_prove_no_more_than_one():
    single = average([1.0, -1.0, 2.0, 0.0], [1, 2, 3, 4], 0.025)
    copied = average(np.repeat([1.0, -1.0, 2.0, 0.0], 10), np.repeat([1, 2, 3, 4], 10), 0.025)
    assert copied.low == pytest.approx(single.low) and copied.high == pytest.approx(single.high)


def test_nothing_is_said_from_one_week():
    assert average([1, 2, 3], [5, 5, 5], 0.025) is None
    assert difference([1, 2, 3], [True, True, False], [5, 5, 6], 0.025) is None


# Reading the trades


def test_results_are_those_of_the_journal(engine):
    one(engine, won=True, quick=0.2)
    one(engine, 1, MONDAY + timedelta(days=1), quick=0.2)
    found = read(engine)
    assert [x.trade for x in found] == closed(engine)
    win, loss = found
    assert (win.won, win.exit, win.targets_hit, win.false_signal) == (
        True, Reason.TRAILING, 2, False,
    )  # fmt: skip
    assert (loss.won, loss.exit, loss.targets_hit, loss.false_signal) == (
        False, Reason.STOP, 0, True,
    )  # fmt: skip
    assert win.peak_r == pytest.approx((74 - 50.25) / 10.25)
    assert win.supported == {Component.SMC: True, Component.REGIME: True}
    assert win.regime == ("BULLISH",) and win.score == 60
    assert signals(engine).outcomes == {"OPENED": 2}


def test_a_put_is_supported_by_bearish_evidence(engine):
    one(engine, kind="PE")
    assert read(engine)[0].supported == {Component.SMC: True, Component.REGIME: False}


def test_open_trades_and_later_exits_are_left_out(engine):
    one(engine)
    assert read(engine, now=MONDAY + timedelta(minutes=30)) == []


def test_missing_evidence_stays_unknown(engine):
    one(engine)
    with session_factory(engine).begin() as session:
        session.execute(delete(EvidenceRow))
    (found,) = read(engine)
    assert found.supported == {} and found.regime == ()


def test_stale_evidence_stays_unknown(engine):
    one(engine)
    with session_factory(engine).begin() as session:
        for row in session.scalars(select(EvidenceRow)):
            row.payload = row.payload | {
                "status": DataStatus.STALE, "bias": Bias.UNKNOWN, "strength": None,
            }  # fmt: skip
    (found,) = read(engine)
    assert found.supported == {} and found.regime == ()


def test_evidence_of_a_later_scan_of_the_same_moment_is_not_used(engine):
    one(engine)
    with session_factory(engine).begin() as session:
        row = session.scalar(select(SignalRow))
        row.payload = row.payload | {"score": 12.0}
    (found,) = read(engine)
    assert found.supported == {} and found.score == 60  # The score that it was bought on.


def test_two_engines_on_one_component_must_agree(engine):
    one(engine)
    with session_factory(engine).begin() as session:
        smc = session.scalar(select(EvidenceRow).where(EvidenceRow.component == "smc"))
        session.add(
            EvidenceRow(symbol=smc.symbol, component="smc", as_of=smc.as_of, status="VALID",
                        payload=smc.payload | {"bias": Bias.BEARISH})
        )  # fmt: skip
    assert read(engine)[0].supported[Component.SMC] is False


def test_one_unreadable_trade_is_reported_and_not_skipped(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'x.sqlite'}")
    engine = make_engine()
    create_all(engine)
    one(engine)
    with session_factory(engine).begin() as session:
        session.execute(update(PositionRow).values(state={}))
    engine.dispose()
    assert main(["report", "--out", str(tmp_path)]) == 1
    assert "cannot be read" in capsys.readouterr().err


# After the exit


class Bars:
    def __init__(self, bars):
        self.bars = bars

    def candles(self, key, timeframe, as_of, limit):
        assert key == "NSE_FO|DEMOACE" and timeframe is Timeframe.M5
        return tuple(b for b in self.bars if b.start + timedelta(minutes=5) <= as_of)[-limit:]


def bars(start, count, high=45.0, close=44.0):
    return [
        Candle(start=start + timedelta(minutes=5 * i), timeframe=Timeframe.M5, open=44, low=43,
               high=high, close=close, volume=10)
        for i in range(count)
    ]  # fmt: skip


def test_holding_on_is_measured_over_one_trading_day(engine):
    one(engine, quick=0.0)  # Stopped at 39.80 an hour after the entry.
    sold = MONDAY + timedelta(hours=1)
    before = bars(MONDAY, 12, high=90)  # A price from before the exit teaches nothing.
    (found,) = read(engine, data=Bars(before + bars(sold, CFG.follow_bars)))
    assert found.after.reached_target1 is False
    # 44 less half the spread and 0.5% slippage is 43.50.
    assert found.after.held_on_r == pytest.approx((43.50 - 39.8) / 10.25)


def test_too_few_bars_leave_it_unknown_unless_the_target_came(engine):
    one(engine, quick=0.0)
    sold = MONDAY + timedelta(hours=1)
    (found,) = read(engine, data=Bars(bars(sold, 10)))
    assert found.after == After()
    (found,) = read(engine, data=Bars(bars(sold, 10, high=61)))
    assert found.after == After(reached_target1=True)


def test_prices_later_than_now_are_not_used(engine):
    one(engine, quick=0.0)
    sold = MONDAY + timedelta(hours=1)
    (found,) = read(engine, now=sold + timedelta(hours=1), data=Bars(bars(sold, 75, high=61)[20:]))
    assert found.after == After()


# Too little to conclude


def test_no_trades(engine):
    report = review([], NONE, MONDAY, CFG)
    assert not report.enough and report.suggestions == []
    assert "nothing can be concluded" in render(report)


def test_too_few_trades_conclude_nothing_however_clear_they_look():
    found = [
        lesson(r=-1 if d < 3 else 2, week=w, day=d, side="CE" if d < 3 else "PE")
        for w in range(15) for d in range(6)
    ]  # fmt: skip
    report = review(found, NONE, after(15), CFG)
    assert report.trades == 90 and not report.enough
    assert {g.verdict for gs in report.groups.values() for g in gs} == {Verdict.TOO_FEW}
    assert report.overall is None and report.suggestions == []
    text = render(report)
    assert "90 closed trades; 100 needed" in text and "SUGGESTIONS" not in text


def test_many_trades_from_few_weeks_conclude_nothing():
    report = review(many(weeks=4, per_week=60), NONE, after(4), CFG)
    assert not report.enough and "4 separate weeks" in report.against[0]


def test_a_small_group_gets_no_verdict():
    found = many() + [lesson(r=-1, week=w, symbol="RARE") for w in range(20)]
    report = review(found, NONE, after(24), CFG)
    rare = next(g for g in report.groups["Stock"] if g.name == "RARE")
    assert report.enough and rare.verdict is Verdict.TOO_FEW


# Conclusions


def test_a_hidden_pattern_is_found_and_only_suggested(engine):
    now = demo.fill(engine, 200)
    tables = lambda: {  # noqa: E731
        t.name: [tuple(r) for r in engine.connect().execute(select(t))]
        for t in Base.metadata.sorted_tables
    }
    before = tables()
    report = review(read(engine, now), signals(engine), now, CFG)
    verdicts = {g.name: g.verdict for g in report.groups["Market regime"]}
    assert verdicts["SIDEWAYS"] is Verdict.WORSE
    assert "Market regime: SIDEWAYS" in [s.subject for s in report.suggestions]
    assert "you approve" in render(report)
    assert tables() == before
    assert report.summary == summary(closed(engine))


def test_trades_without_a_pattern_rarely_look_like_one():
    """A market move is shared by the trades of a week, which fools a test that counts trades."""
    alarms = 0
    for seed in range(150):
        rng = np.random.default_rng(seed)
        found = []
        for week in range(20):
            move, regime = rng.normal(0, 0.5), str(rng.choice(["SIDEWAYS", "BULLISH"]))
            for k in range(8):
                found.append(
                    lesson(
                        r=float(move + rng.choice([-1.0, 1.5], p=[0.6, 0.4])), week=week, day=k % 5,
                        side=str(rng.choice(["CE", "PE"])), symbol=f"S{rng.integers(4)}",
                        regime=(regime,), score=float(rng.integers(50, 80)),
                        supported={Component.SMC: bool(rng.random() < 0.5)},
                    )
                )  # fmt: skip
        report = review(found, NONE, after(20), CFG)
        verdicts = {g.verdict for gs in report.groups.values() for g in gs}
        alarms += bool(verdicts & {Verdict.BETTER, Verdict.WORSE})
    assert alarms / 150 < 0.10  # 5% is intended.


def test_a_group_that_is_worse_but_still_earns_is_not_left_out():
    found = many(mean=3, side="CE") + many(mean=1, side="PE", seed=2)
    report = review(found, NONE, after(24), CFG)
    puts = next(g for g in report.groups["Side"] if g.name == "BUY PE")
    assert puts.verdict is Verdict.WORSE
    assert not [s for s in report.suggestions if s.subject.startswith("Side")]


def test_unknown_groups_are_shown_and_never_judged():
    found = many(mean=1, regime=("BULLISH",)) + many(mean=-1, seed=2)
    groups = {g.name: g for g in review(found, NONE, after(24), CFG).groups["Market regime"]}
    assert groups["UNKNOWN"].trades == 120
    # The trades with an unknown regime are not "the rest" either.
    assert {g.verdict for g in groups.values()} == {Verdict.TOO_FEW}


def test_a_fading_strategy_is_seen():
    found = [x for x in many(weeks=30, mean=0.6) if x.trade.opened_at < after(20)]
    late = [lesson(r=x.trade.r, week=20 + i // 5, day=i % 5)
            for i, x in enumerate(many(weeks=10, mean=-0.8, seed=3))]  # fmt: skip
    report = review(found + late, NONE, after(30), CFG)
    assert report.fading.verdict is Verdict.WORSE and report.fading.recent == 50
    assert any("fading" in s.subject for s in report.suggestions)


def test_a_quiet_time_is_not_filled_with_older_trades():
    report = review(many(weeks=30), NONE, after(60), CFG)
    assert report.fading.recent == 0 and report.fading.verdict is Verdict.TOO_FEW


def test_an_exit_that_comes_too_early_is_seen():
    rng = np.random.default_rng(4)
    found = [
        x.model_copy(update={"after": After(held_on_r=float(rng.normal(0.8, 0.5)))})
        for x in many(exit="TIME")
    ]
    report = review(found, NONE, after(24), CFG)
    assert report.exits[0].too_early
    assert any("longer holding time" in s.test for s in report.suggestions)


def test_a_wrong_probability_model_is_seen_and_never_replaced():
    chance = Probability(
        target1=0.8, target2=0.4, stop_loss=0.2, expected_pnl_per_lot=1, expected_holding_days=1,
        calibrated=True, sample_size=500, model_id="m1",
    )  # fmt: skip
    report = review(many(probability=chance), NONE, after(24), CFG)
    assert report.model.off and report.model.happened < 0.65
    assert any("you approve it" in s.test for s in report.suggestions)
    unproven = chance.model_copy(update={"calibrated": False})
    assert review(many(probability=unproven), NONE, after(24), CFG).model is None


def test_corporate_actions_are_set_aside():
    found = [*many(), lesson(r=-9, exit=Reason.ADJUSTED)]
    report = review(found, NONE, after(24), CFG)
    assert (report.trades, report.set_aside) == (120, 1)


def test_the_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'x.sqlite'}")
    assert main(["report", "--demo", "--out", str(tmp_path / "demo")]) == 0
    assert "made up" in capsys.readouterr().out
    assert not (tmp_path / "demo").exists() and not (tmp_path / "x.sqlite").exists()
    assert main(["report", "--out", str(tmp_path / "real")]) == 0
    assert "NOT ENOUGH TRADES YET" in capsys.readouterr().out
    assert len(list((tmp_path / "real").iterdir())) == 1
