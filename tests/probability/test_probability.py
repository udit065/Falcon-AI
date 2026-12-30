from datetime import timedelta

import numpy as np
import pytest

from falcon.ai.config import ValidationConfig
from falcon.ai.store import ModelStore
from falcon.backtest.config import BacktestConfig
from falcon.backtest.trades import NO_MORE_PRICES
from falcon.contracts import (
    INITIAL_WEIGHTS,
    Bias,
    Component,
    DataStatus,
    Evidence,
    OptionType,
    Provenance,
    Stock,
    TradePlan,
)
from falcon.core.db import create_all, make_engine
from falcon.decision.config import DecisionConfig
from falcon.probability import ProbabilityEngine
from falcon.probability.__main__ import judge
from falcon.probability.demo import demo_setups
from falcon.probability.features import FEATURES, features, points_of
from falcon.probability.samples import build, ending, side_of, version

CFG, DECISION = BacktestConfig(), DecisionConfig()
RULES = ValidationConfig(
    test_days=20, min_test_samples=400, simulations=300, max_calibration_error=0.07,
    min_test_blocks=6,
)  # fmt: skip


@pytest.fixture(scope="module")
def setups():
    return demo_setups(prices="recorded", days=150)


@pytest.fixture(scope="module")
def judged(setups):
    return judge(setups, CFG, DECISION, RULES, 1)


def first(setups):
    setup = setups[0]
    side, candidate = next(iter(setup.candidates.items()))
    return setup, side, candidate, candidate.outcomes["standard"]


def closed_by(outcome, why):
    exit = outcome.exits[-1].model_copy(update={"reason": why})
    return outcome.model_copy(update={"exits": (exit,)})


def test_each_trade_has_one_ending(setups):
    outcome = first(setups)[3]

    def end(why, one, two):
        return ending(
            closed_by(outcome, why).model_copy(
                update={"reached_target1": one, "reached_target2": two}
            )
        )

    assert [
        end("TARGET 2", True, True), end("TRAILING STOP", True, False), end("TIME", True, False),
        end("STOP", False, False), end("EXPIRY NEAR", False, False),
        end("BREAKEVEN STOP", False, False),
    ] == [0, 1, 1, 2, 3, 3]  # fmt: skip


def test_only_trades_that_would_be_shown_are_learnt_from(setups):
    setup, side, candidate, outcome = first(setups)
    assert side_of(setup, DECISION) is side
    weak = setup.model_copy(update={"points": {Component.SMC: (10.0, 0.0)}})
    assert side_of(weak, DECISION) is None

    def count(*rows):
        return len(build(rows, CFG, DECISION))

    def with_(**changes):
        return setup.model_copy(
            update={"candidates": {side: candidate.model_copy(update=changes)}}
        )

    later = setup.model_copy(update={"as_of": setup.as_of + timedelta(hours=2)})
    ended = closed_by(outcome, NO_MORE_PRICES)
    assert count(setup) == 1 and count(setup, later) == 1  # the same trade, seen twice
    assert count(weak) == count(with_(traps=("vwap_trap",))) == 0
    assert count(with_(outcomes={})) == count(with_(outcomes={"standard": ended})) == 0


def test_results_are_after_costs(setups):
    data = build(setups[:1], CFG, DECISION)
    _, _, _, o = first(setups)
    assert data.values["r"][0] < data.values["move_r"][0]
    assert data.values["move_r"][0] == pytest.approx(
        (o.exits[0].price - o.entry) / (o.entry - o.stop)
    )
    assert data.end[0] == o.exit_at.date().toordinal()


def test_a_real_edge_is_calibrated(judged):
    report, model = judged
    assert report.validated, report.against
    assert report.walk_forward.promised < report.walk_forward.earned.high


def test_chances_that_stop_being_true_do_not_pass():
    turned = demo_setups(prices="recorded", edge=1.0, drift=0.6)
    report, _ = judge(turned, CFG, DECISION, RULES, 1)
    assert any("off by" in why or "It expects" in why for why in report.against)


def test_made_up_prices_and_later_stock_lists_never_pass(setups):
    few = [s.model_copy(update={"assumed_universe": True}) for s in demo_setups(days=5)]
    report, _ = judge(few, CFG, DECISION, RULES, 1)
    assert "made up" in report.against[0] and "survivorship" in report.against[1]


# Live use


def evidence(as_of, share, missing=(Component.AI_MODEL, Component.INSTITUTIONAL)):
    out = []
    for component in INITIAL_WEIGHTS:
        if component in missing:
            out.append(Evidence.unknown(component, "t", "TESTCO", as_of, "no data"))
            continue
        out.append(
            Evidence(
                component=component, engine="t", symbol="TESTCO", as_of=as_of,
                status=DataStatus.VALID, bias=Bias.BULLISH, strength=share, reasons=("r",),
                metrics={"liquidity": {"CE": {"score": share}, "PE": {"score": 0}}},
                provenance=(Provenance(source="t", data_ts=as_of, received_ts=as_of),),
            )
        )  # fmt: skip
    return out


@pytest.fixture
def live(tmp_path, judged, setups):
    engine = make_engine("sqlite://")
    create_all(engine)
    store = ModelStore(engine, tmp_path)
    report, model = judged
    as_of = setups[-1].as_of + timedelta(days=20)
    number = version(CFG, DECISION)
    name = store.save(report, model, number, as_of)
    return store, name, as_of, number


def plan(as_of):
    contract = next(iter(demo_setups(days=1)[0].candidates.values())).contract
    contract = contract.model_copy(
        update={"kind": "CE", "symbol": "TESTCO", "expiry": as_of.date() + timedelta(days=20)}
    )
    return TradePlan(
        contract=contract, entry=50, entry_low=49, entry_high=51, stop_loss=35, target1=65,
        target2=80, target3=95, risk_reward=2, expected_holding="3 days",
    )  # fmt: skip


STOCK = Stock(symbol="TESTCO", instrument_key="NSE_EQ|TESTCO")


def test_unknown_until_the_owner_approves(live):
    store, name, as_of, number = live

    def ask(share=0.7, at=as_of, **options):
        engine = ProbabilityEngine(lambda: store, number)
        return engine(STOCK, plan(at), evidence(at, share, **options), at)

    assert ask() is None
    assert store.approve(name, as_of) is None
    good, poor = ask(0.8), ask(0.45)
    assert good.calibrated and good.model_id == name and good.sample_size > 500
    assert good.target1 > poor.target1 and good.target2 > poor.target2
    assert good.stop_loss < poor.stop_loss and good.expectancy_r > poor.expectancy_r
    assert good.target2 <= good.target1 and good.target2 + good.stop_loss <= 1
    # 15 rupees of risk a share, 500 shares a lot.
    assert good.expected_pnl_per_lot == pytest.approx(good.expectancy_r * 15 * 500, abs=0.01)
    assert good.expected_move_pct / 100 * 50 / 15 > good.expectancy_r  # before costs
    # A component that never had data in training, and a past moment.
    assert ask(missing=()) is None
    assert ask(at=as_of - timedelta(days=60)) is None


def test_a_changed_plan_makes_the_model_unusable(live):
    store, name, as_of, number = live
    store.approve(name, as_of)
    tighter = CFG.model_copy(update={"slippage_pct": 1.0})
    changed = version(tighter, DECISION)
    assert changed != number
    other_exits = CFG.management.model_copy(update={"trail_r": 2.0})
    assert version(CFG.model_copy(update={"management": other_exits}), DECISION) != number
    assert version(CFG, DECISION.model_copy(update={"min_buy_score": 60.0})) == number
    engine = ProbabilityEngine(lambda: store, changed)
    assert engine(STOCK, plan(as_of), evidence(as_of, 0.7), as_of) is None


def test_no_store_and_wrong_evidence(live):
    store, name, as_of, number = live
    assert ProbabilityEngine(lambda: None)(STOCK, plan(as_of), [], as_of) is None
    store.approve(name, as_of)
    with pytest.raises(ValueError, match="later"):
        later = evidence(as_of + timedelta(hours=1), 0.7)
        ProbabilityEngine(lambda: store, number)(STOCK, plan(as_of), later, as_of)


def test_training_and_live_features_agree(setups):
    setup, side, candidate, _ = first(setups)
    share = 0.6
    points = points_of(evidence(setup.as_of, share))
    assert points == {
        c: (pytest.approx(w * share), 0.0)
        for c, w in INITIAL_WEIGHTS.items()
        if c not in (Component.AI_MODEL, Component.INSTITUTIONAL)
    }
    x = features(points, OptionType.CE, setup.as_of.date(), candidate.contract.expiry)
    row = dict(zip(FEATURES, x, strict=True))
    assert row["coverage"] == 85 and row["score"] == pytest.approx(85 * share)
    assert row["against_smc"] == 0 and row["is_call"] == 1 and np.isfinite(x).all()
