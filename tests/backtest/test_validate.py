import json

import numpy as np
import pytest
from backtest_helpers import FAST, config, setup, weekdays
from pydantic import ValidationError

from falcon.backtest import report
from falcon.backtest.config import ExitRule, load
from falcon.backtest.validate import split, suggested_score, validate
from falcon.contracts import INITIAL_WEIGHTS, Component
from falcon.risk.config import load as load_risk

CFG = config(validation=FAST)
DAYS = weekdays(120)
NAMES = ("S0", "S1", "S2")


def market(win_rate, *, seed=1, days=DAYS, **changes):
    rng = np.random.default_rng(seed)
    return [
        setup(d, 2 if rng.random() < win_rate else -1, symbol=s, **changes)
        for d in days
        for s in NAMES
    ]


def named(reports, name="Falcon base"):
    return next(r for r in reports if r.name == name)


def test_training_test_and_holdout_days_never_overlap():
    plan = split(DAYS, CFG)
    assert len(plan.folds) >= 3
    tested = [d for f in plan.folds for d in f.test]
    assert len(tested) == len(set(tested))
    assert plan.holdout == tuple(DAYS[-24:])
    for fold in plan.folds:
        gap = DAYS.index(fold.test[0]) - DAYS.index(fold.train[-1])
        assert gap == FAST.gap_days + 1
        assert max(fold.test) < min(plan.holdout)
    assert DAYS.index(plan.holdout[0]) - DAYS.index(plan.develop[-1]) == FAST.gap_days + 1


@pytest.mark.parametrize("count", [1, 2, 10, 40])
def test_too_few_days_prove_nothing(count):
    days = DAYS[:count]
    found = named(validate(market(0.9, days=days), days, CFG))
    assert not found.supported
    assert any("Too few trading days" in reason for reason in found.against)


def test_stocks_picked_by_hand_support_nothing():
    found = named(validate(market(0.6), DAYS, CFG, picked=True))
    assert not found.supported and len(found.against) == 1
    assert "picked by hand" in found.against[0]


def test_a_real_edge_is_supported():
    found = named(validate(market(0.6), DAYS, CFG))
    assert found.against == []
    assert found.supported
    assert found.monte_carlo.expectancy_r.low > 0


@pytest.mark.parametrize("seed", range(5))
def test_luck_is_not_supported(seed):
    """Wins at 2R a third of the time break even before costs."""
    assert not named(validate(market(1 / 3, seed=seed), DAYS, CFG)).supported


@pytest.mark.parametrize(
    ("changes", "reason"),
    [({"prices": "synthetic"}, "made up"), ({"assumed": True}, "survivorship")],
)
def test_biased_data_can_never_be_supported(changes, reason):
    found = named(validate(market(0.6, **changes), DAYS, CFG))
    assert not found.supported
    assert any(reason in r for r in found.against)


def test_the_holdout_never_influences_a_choice():
    plan = split(DAYS, CFG)
    before = [s for s in market(0.6) if s.as_of.date() not in plan.holdout]
    good = before + market(0.9, days=plan.holdout, seed=3)
    bad = before + market(0.0, days=plan.holdout, seed=3)
    a, b = named(validate(good, DAYS, CFG)), named(validate(bad, DAYS, CFG))
    assert (a.chosen, a.folds, a.out_of_sample) == (b.chosen, b.folds, b.out_of_sample)
    assert a.supported and not b.supported
    assert any("holdout" in reason for reason in b.against)


def test_test_days_never_influence_their_own_choice():
    plan = split(DAYS, CFG)
    first = plan.folds[0]
    setups = market(0.6)
    changed = [s for s in setups if s.as_of.date() not in first.test] + market(
        0.0, days=first.test
    )
    a, b = named(validate(setups, DAYS, CFG)).folds[0], named(validate(changed, DAYS, CFG)).folds[0]
    assert (a.min_score, a.exit, a.train) == (b.min_score, b.exit, b.train)
    assert a.test != b.test


def _with_smc(good):
    """SMC that agrees with the winners when `good`, and with a coin otherwise."""
    rng = np.random.default_rng(5)
    out = []
    for s in market(0.4, seed=8):
        won = next(iter(s.candidates.values())).outcomes["standard"].reached_target2
        says = won if good else rng.random() < 0.4
        points = {**s.points, Component.SMC: (10.0, 0.0) if says else (0.0, 10.0)}
        out.append(s.model_copy(update={"points": points}))
    return out


def test_a_module_must_beat_the_base_strategy():
    cfg = config(validation=FAST, min_scores=(0.25, 0.75))
    useful = named(validate(_with_smc(True), DAYS, cfg), "Falcon + SMC")
    noise = named(validate(_with_smc(False), DAYS, cfg), "Falcon + SMC")
    assert useful.module_verdict == "IMPROVES"
    assert useful.module_gain.low > 0
    assert noise.module_verdict != "IMPROVES"


def test_a_module_without_data_is_not_judged():
    found = named(validate(market(0.6), DAYS, CFG), "Falcon + News Intelligence")
    assert found.module_verdict == "NO DATA"
    assert not found.supported


def test_no_buy_score_without_support_for_the_complete_strategy():
    everything = {c: (w * 0.8, 0.0) for c, w in INITIAL_WEIGHTS.items()}
    assert suggested_score(validate(market(0.6, points=everything), DAYS, CFG)) is not None
    losing = validate(market(0.2, points=everything), DAYS, CFG)
    assert suggested_score(losing) is None
    assert suggested_score([]) is None


def test_report_is_written(tmp_path):
    setups = market(0.6)
    found = report.build(setups, DAYS, CFG, validate(setups, DAYS, CFG))
    page = report.write(found, tmp_path / "run").read_text(encoding="utf-8")
    assert "| Falcon base |" in page and "SUPPORTED" in page
    stored = json.loads((tmp_path / "run" / "report.json").read_text(encoding="utf-8"))
    assert stored["days"] == len(DAYS)
    assert stored["data_share"]["ai_model"] == 0
    assert "ASSUMPTION" not in page  # These prices were recorded.


def test_the_report_states_the_assumed_spread_and_shows_two_others():
    setups = market(0.6)
    for item in setups:
        for candidate in item.candidates.values():
            for name, out in candidate.outcomes.items():
                exits = tuple(e.model_copy(update={"half_spread": 2.0}) for e in out.exits)
                candidate.outcomes[name] = out.model_copy(
                    update={"prices": "rebuilt", "entry_half_spread": 2.0, "exits": exits}
                )
    reports = validate(setups, DAYS, CFG)
    base = named(reports)
    assert base.lower_spread.net > base.out_of_sample.net > base.higher_spread.net
    page = report.markdown(report.build(setups, DAYS, CFG, reports))
    assert "ASSUMPTION" in page and "2% from 0 lots" in page
    assert "| With a lower spread |" in page and "| With a higher spread |" in page


def test_same_input_same_report():
    a, b = (named(validate(market(0.5), DAYS, CFG)) for _ in range(2))
    assert a == b


def test_settings_file_is_valid_and_the_gap_covers_every_exit():
    cfg = load()
    limits = load_risk()
    assert cfg.portfolio.capital == limits.capital
    assert cfg.portfolio.max_open_positions == limits.max_open_positions
    assert cfg.standard_exit == "standard"
    with pytest.raises(ValidationError, match="gap_days"):
        config(exits={"standard": ExitRule(holding_days=30)})


def test_the_standard_exit_is_paper_trading():
    from falcon.management import load as load_management

    cfg = load()
    assert cfg.standard_exit == "standard"
    assert cfg.exits["standard"] == ExitRule()
    assert cfg.exits["standard"].management(cfg.management) == load_management()
