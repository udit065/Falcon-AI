from dataclasses import replace

import numpy as np
import pytest
from ai_helpers import RULES, START, ask, dataset, no_rule

from falcon.ai import validate as module
from falcon.ai.card import card
from falcon.ai.models import BASELINES, Dataset, fit, losses
from falcon.ai.validate import bootstrap, cut, reliability, validate


def judge(data, question=None, **options):
    return validate(data, question or ask(), RULES, threads=1, **options)


@pytest.fixture(scope="module")
def good():
    return judge(dataset())


def test_a_real_edge_is_found(good):
    report, model = good
    assert report.validated, report.against
    assert report.walk_forward.gain.low > 0 and report.holdout.gain.mean > 0
    chances = model.predict(np.array([[2.0, 0], [-2.0, 0]]))[:, 1]
    assert chances == pytest.approx([0.95, 0.05], abs=0.07)
    assert "VALIDATED" in card(report, "m") and "owner approves" in card(report, "m")


@pytest.mark.parametrize("seed", [2, 3, 4])
def test_noise_is_not_validated(seed):
    report, _ = judge(dataset(edge=0, seed=seed))
    assert any("baseline" in why for why in report.against)


def test_made_up_prices_never_pass():
    report, _ = judge(dataset(), problems=["The prices are made up."])
    assert not report.validated and report.against == ["The prices are made up."]


def test_too_little_data_says_how_much_is_needed():
    report, model = judge(dataset(days=20))
    assert model is None and "days" in report.against[0]
    empty = dataset().take(np.zeros(1500, dtype=bool))
    assert judge(empty)[1] is None


def test_training_never_overlaps_the_days_it_is_tested_on(monkeypatch):
    seen = []

    def spy(data, *rest):
        seen.append((data.day.max(), data.end.max()))
        return fit(data, *rest)

    monkeypatch.setattr(module, "fit", spy)
    data = dataset(per_day=5, ahead=4)
    judge(data)
    periods, held = cut(np.unique(data.day), RULES)
    assert len(seen) == len(periods) + 1
    for (_, end), start in zip(seen, [*(p[0] for p in periods), held[0]], strict=True):
        assert end < start


def test_the_holdout_chooses_nothing(good):
    data = dataset()
    _, held = cut(np.unique(data.day), RULES)
    flipped = replace(data, y=np.where(data.end >= held[0], 1 - data.y, data.y))
    report, _ = judge(flipped)
    assert report.losses == good[0].losses and report.chosen == good[0].chosen
    assert not report.validated and any("holdout" in why for why in report.against)


def test_wrong_chances_are_noticed():
    """The odds change after the training days, as when a market turns."""
    data = dataset(edge=0)
    rng = np.random.default_rng(0)
    turned = np.where(data.day > START + 45, rng.random(len(data)) < 0.85, data.y).astype(int)
    report, _ = judge(replace(data, y=turned), ask(needs_skill=False))
    assert any("chance of UP is off" in why for why in report.against)


def test_an_expectation_that_is_too_rosy_is_noticed():
    data = dataset(edge=0)
    late = data.day > START + 45
    data = replace(data, values={"r": np.where(late, -0.5, 0.5)})
    report, _ = judge(data, ask(needs_skill=False, result="r"))
    assert any("It expects" in why for why in report.against)


def test_honest_frequencies_can_be_enough():
    report, model = judge(dataset(edge=0), ask(needs_skill=False))
    assert report.validated, report.against
    assert report.chosen in BASELINES and model.predict(np.zeros((1, 2))).sum() == pytest.approx(1)


def test_a_class_that_training_never_saw_is_still_possible():
    data = dataset(per_day=5)
    three = Dataset(data.x, data.y, data.day, data.end, data.features, ("DOWN", "UP", "NEVER"))
    for name, model in fit(three, no_rule, RULES, 1).items():
        chances = model.predict(data.x[:5])
        assert chances.sum(axis=1) == pytest.approx(1), name
        assert (chances > 0).all(), name


def test_bins_and_bootstrap_by_hand():
    found = reliability(np.array([0.2, 0.2, 0.8, 0.8]), np.array([0, 0, 1, 0]), 2)
    assert [(b.predicted, b.actual) for b in found.bins] == [(0.2, 0.0), (0.8, 0.5)]
    assert found.error == pytest.approx(0.25)
    flat = bootstrap(np.ones(20), np.repeat(np.arange(10), 2), 3, RULES)
    assert flat.low == flat.mean == flat.high == 1
    assert losses(np.array([[0.25, 0.75]]), np.array([1]))[0] == pytest.approx(-np.log(0.75))
