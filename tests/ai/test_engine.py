from dataclasses import dataclass, replace
from datetime import timedelta

import numpy as np
import pytest
from ai_helpers import RULES, ask, dataset

from falcon.ai.config import AiConfig
from falcon.ai.engine import AiEngine, look
from falcon.ai.features import FEATURES, VERSION
from falcon.ai.models import Fitted
from falcon.ai.store import Loaded, ModelStore, default_store
from falcon.ai.tasks import TASKS
from falcon.ai.validate import validate
from falcon.contracts import Bias, DataStatus
from falcon.core.db import create_all, make_engine
from falcon.core.registry import engines
from falcon.testing import FakeMarket

MARKET = FakeMarket(days=90)
NOW = MARKET.end


@pytest.fixture(scope="module")
def trained():
    return validate(dataset(), ask(), RULES, threads=1)


@pytest.fixture
def store(tmp_path):
    engine = make_engine("sqlite://")
    create_all(engine)
    return ModelStore(engine, tmp_path)


def usable(store, as_of=NOW, version=VERSION):
    return store.usable(["direction"], as_of, version, 400)["direction"]


def test_only_an_approved_model_is_used(store, trained):
    name = store.save(*trained, VERSION, NOW)
    assert usable(store) == "no approved model"
    assert store.approve(name, NOW) is None
    loaded = usable(store)
    x = np.array([[1.0, 0.0]])
    np.testing.assert_allclose(loaded.fitted.predict(x), trained[1].predict(x))
    assert store.withdraw(name) and usable(store) == "no approved model"
    assert store.approve("nothing", NOW) and not store.withdraw("nothing")


def test_an_unvalidated_model_cannot_be_approved(store, trained):
    report = trained[0].model_copy(update={"against": ["The prices are made up."]})
    name = store.save(report, trained[1], VERSION, NOW)
    assert "made up" in store.approve(name, NOW)
    assert usable(store) == "no approved model"


def test_a_model_never_judges_days_it_learnt_from(store, trained):
    name = store.save(*trained, VERSION, NOW)
    store.approve(name, NOW)
    last = store.rows()[0].train_until
    assert "later days" in usable(store, last)
    assert isinstance(usable(store, last + timedelta(minutes=2)), Loaded)
    assert "too old" in usable(store, last + timedelta(days=401))
    assert "older version" in usable(store, version=VERSION + 1)


def test_a_changed_file_is_never_opened(store, trained, monkeypatch):
    name = store.save(*trained, VERSION, NOW)
    store.approve(name, NOW)
    store._opened.clear()  # as after a restart
    file = store.folder / f"{name}.joblib"
    file.write_bytes(file.read_bytes() + b"x")
    monkeypatch.setattr("joblib.load", lambda *_: pytest.fail("the file was opened"))
    assert "was changed" in usable(store)
    file.unlink()
    assert "missing" in usable(store) and "missing" in store.approve(name, NOW)


def test_trying_again_on_the_same_holdout_is_reported(store, trained):
    first, model = trained[0].model_copy(deep=True), trained[1]
    store.save(first, model, VERSION, NOW)
    assert not first.warnings
    again = trained[0].model_copy(deep=True)
    store.save(again, model, VERSION, NOW + timedelta(seconds=1))
    assert "1 earlier" in again.warnings[0]


def test_no_models_means_no_database(tmp_path, monkeypatch):
    monkeypatch.setenv("FALCON_MODEL_DIR", str(tmp_path / "none"))
    monkeypatch.chdir(tmp_path)
    assert default_store() is None
    (found,) = AiEngine().evaluate(MARKET.stock, NOW, MARKET, MARKET)
    assert found.status is DataStatus.UNKNOWN and "no approved model" in found.warnings[0]
    assert list(tmp_path.iterdir()) == []
    assert "ai" in engines()


@dataclass(frozen=True)
class Fixed(Fitted):
    """Always gives the same chances."""

    gives: tuple[float, ...] = ()

    def predict(self, x):
        return np.array([self.gives])


class Given:
    """A store whose models are made by hand."""

    def __init__(self, **chances):
        self.models = {}
        for name, gives in chances.items():
            task, size = TASKS[name], len(TASKS[name].features)
            fitted = Fixed(
                "x", task.features, task.classes, np.full(len(gives), 1 / len(gives)), 999,
                np.full(size, -99.0), np.full(size, 99.0), gives=gives,
            )  # fmt: skip
            self.models[name] = Loaded(f"{name}-1", None, fitted, NOW)

    def usable(self, purposes, *rest):
        return {p: self.models.get(p, "no approved model") for p in purposes}


def evidence(store, market=MARKET, as_of=NOW):
    engine = AiEngine(lambda: store, AiConfig())
    (found,) = engine.evaluate(market.stock, as_of, market, market)
    return found


def test_the_models_become_one_view():
    up = evidence(Given(direction=(0.2, 0.3, 0.5)))
    assert up.bias is Bias.BULLISH and up.strength == pytest.approx(1.0)
    mild = evidence(Given(direction=(0.3, 0.3, 0.4), trend=(1 / 3, 1 / 3, 1 / 3)))
    assert mild.bias is Bias.BULLISH and mild.strength == pytest.approx(0.05 / 0.3)
    assert mild.metrics["ai_confidence"] == pytest.approx(mild.strength, abs=1e-4)
    split = evidence(Given(direction=(0.2, 0.3, 0.5), trend=(0.5, 0.3, 0.2)))
    assert split.bias is Bias.NEUTRAL and split.strength == 0
    fight = evidence(Given(direction=(0.1, 0.3, 0.6), trend=(0.4, 0.3, 0.3)))
    assert "disagree" in fight.warnings[0]


def test_momentum_follows_the_direction_of_the_move():
    seen = look(MARKET, MARKET.stock.instrument_key, NOW)
    assert TASKS["momentum"].applies(seen)
    found = evidence(Given(momentum=(0.2, 0.8)))
    assert (found.bias is Bias.BULLISH) == (seen["ret_5"] > 0)


def test_a_model_without_direction_gives_no_score():
    assert evidence(Given(volatility=(0.1, 0.1, 0.8))).status is DataStatus.UNKNOWN
    both = evidence(Given(volatility=(0.1, 0.1, 0.8), direction=(0.2, 0.3, 0.5)))
    assert both.metrics["predictions"]["volatility"]["chances"]["WILDER"] == 0.8
    # There is no NIFTY in this market, so the market model stays silent.
    regime = evidence(Given(regime=(0.1, 0.1, 0.8), direction=(0.2, 0.3, 0.5)))
    assert "NIFTY" in regime.warnings[0] and "regime" not in regime.metrics["predictions"]


def test_missing_and_old_prices_are_unknown():
    models = Given(direction=(0.2, 0.3, 0.5))
    empty = FakeMarket(days=90, missing=frozenset({"candles"}))
    assert evidence(models, empty).status is DataStatus.UNKNOWN
    assert evidence(models, as_of=NOW + timedelta(hours=2)).status is DataStatus.STALE


def test_a_situation_never_seen_in_training_is_unknown():
    models = Given(direction=(0.2, 0.3, 0.5))
    kept = models.models["direction"]
    low = np.full(len(FEATURES), 98.0)
    models.models["direction"] = replace(kept, fitted=replace(kept.fitted, low=low))
    found = evidence(models)
    assert found.status is DataStatus.UNKNOWN and "never seen" in found.warnings[0]
