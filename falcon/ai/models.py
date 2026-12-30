"""Trains the candidate models and turns their scores into calibrated probabilities.

A model's own scores are not probabilities. The training days are cut into blocks; each block
is predicted by a model that did not see it, and those honest predictions teach a calibration
step. A model that has learnt nothing is pulled back to the plain frequencies by that step.

Deep learning (Layer 3) is not here. The document allows it only once it measurably beats
these models, which needs real data first; it would be one more entry in `MODELS`.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from falcon.ai.config import ValidationConfig

BASE, RULE, ENSEMBLE = "base_rate", "rule", "ensemble"
BASELINES = (BASE, RULE)
_PRIOR = 10  # A rare group or outcome is pulled to the average by this many samples.


@dataclass(frozen=True)
class Dataset:
    """Samples in time order. `end` is the day on which the answer was known."""

    x: np.ndarray
    y: np.ndarray
    day: np.ndarray
    end: np.ndarray
    features: tuple[str, ...]
    classes: tuple[str, ...]
    # Results of each sample whose average per class is wanted, such as the profit.
    values: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if np.any(np.diff(self.day) < 0) or np.any(self.end < self.day):
            raise ValueError("Samples must be in time order, and end after they start.")

    def __len__(self) -> int:
        return len(self.y)

    def take(self, rows: np.ndarray) -> Dataset:
        return replace(
            self, x=self.x[rows], y=self.y[rows], day=self.day[rows], end=self.end[rows],
            values={k: v[rows] for k, v in self.values.items()},
        )  # fmt: skip


Rule = Callable[[np.ndarray], np.ndarray]


def frequencies(y: np.ndarray, classes: int, prior: np.ndarray | None = None) -> np.ndarray:
    """The share of each class. Never exactly 0 or 1, because nothing is certain."""
    weight = 1 if prior is None else _PRIOR
    prior = np.full(classes, 1 / classes) if prior is None else prior
    return (np.bincount(y, minlength=classes) + weight * prior) / (len(y) + weight)


@dataclass(frozen=True)
class Fitted:
    """A trained model that answers with probabilities. What is stored and used live."""

    name: str
    features: tuple[str, ...]
    classes: tuple[str, ...]
    base: np.ndarray
    samples: int
    low: np.ndarray  # the range of each feature in training
    high: np.ndarray
    rule: Rule | None = None
    groups: dict[int, np.ndarray] = field(default_factory=dict)
    members: tuple[tuple[Any, np.ndarray, Any], ...] = ()  # model, its classes, calibration
    means: dict[str, np.ndarray] = field(default_factory=dict)  # average value per class

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.members:
            count = len(self.base)
            parts = [_calibrated(c, _raw(m, seen, x, count)) for m, seen, c in self.members]
            return np.mean(parts, axis=0)
        if self.rule is not None:
            return np.array([self.groups.get(int(g), self.base) for g in self.rule(x)])
        return np.tile(self.base, (len(x), 1))

    def expect(self, chances: np.ndarray, value: str) -> np.ndarray:
        """The average result, weighted by how likely each class is."""
        return chances @ self.means[value]


def _raw(model: Any, seen: np.ndarray, x: np.ndarray, classes: int) -> np.ndarray:
    out = np.zeros((len(x), classes))
    out[:, seen] = np.asarray(model.predict_proba(x)).reshape(len(x), -1)
    return out


def _calibrated(calibration: Any, raw: np.ndarray) -> np.ndarray:
    model, seen = calibration
    out = np.full(raw.shape, 1e-6)
    out[:, seen] = model.predict_proba(np.log(raw.clip(1e-4, 1)))
    return out / out.sum(axis=1, keepdims=True)


def _regression(strength: float) -> Any:
    """scikit-learn 1.10 renamed `C` to `alpha`, which is 1 / C."""
    from sklearn.linear_model import LogisticRegression

    new = "alpha" in LogisticRegression().get_params()
    return LogisticRegression(max_iter=500, **({"alpha": 1 / strength} if new else {"C": strength}))


def _logistic(seed: int, threads: int) -> Any:
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), _regression(0.1))


def _forest(seed: int, threads: int) -> Any:
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(
        200, max_depth=6, min_samples_leaf=25, max_samples=0.5, n_jobs=threads, random_state=seed
    )


def _xgboost(seed: int, threads: int) -> Any:
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=120, max_depth=3, learning_rate=0.05, subsample=0.7, colsample_bytree=0.7,
        min_child_weight=20, reg_lambda=5, n_jobs=threads, random_state=seed, verbosity=0,
    )  # fmt: skip


def _lightgbm(seed: int, threads: int) -> Any:
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=120, num_leaves=8, learning_rate=0.05, subsample=0.7, subsample_freq=1,
        colsample_bytree=0.7, min_child_samples=40, reg_lambda=5, n_jobs=threads,
        random_state=seed, deterministic=True, force_row_wise=True, verbosity=-1,
    )  # fmt: skip


# Layer 2, from the simplest to the most complex. Small on purpose: prices are mostly noise.
MODELS: dict[str, Callable[[int, int], Any]] = {
    "logistic": _logistic,
    "random_forest": _forest,
    "xgboost": _xgboost,
    "lightgbm": _lightgbm,
}
CANDIDATES = (*BASELINES, *MODELS, ENSEMBLE)  # Layer 4 is the ensemble.


def _train(make: Callable[[int, int], Any], x, y, seed: int, threads: int):
    seen, codes = np.unique(y, return_inverse=True)
    model = make(seed, threads)
    model.fit(x, codes)
    return model, seen


def losses(chances: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Log loss of each prediction: small when the true outcome was given a high chance."""
    return -np.log(chances[np.arange(len(y)), y].clip(1e-9))


def _honest_scores(make, data: Dataset, cfg: ValidationConfig, threads: int):
    """Raw predictions for each training row, from models that did not see its days."""
    raw = np.zeros((len(data), len(data.classes)))
    done = np.zeros(len(data), dtype=bool)
    for block in np.array_split(np.unique(data.day), cfg.inner_blocks):
        inside = (data.day >= block[0]) & (data.day <= block[-1])
        last = data.end[inside].max()
        # Rows whose answer comes from the block's days are left out, on both sides.
        others = (data.end < block[0]) | (data.day > last)
        if len(np.unique(data.y[others])) < 2:
            continue
        model, seen = _train(make, data.x[others], data.y[others], cfg.seed, threads)
        raw[inside] = _raw(model, seen, data.x[inside], len(data.classes))
        done |= inside
    return raw, done


def fit(data: Dataset, rule: Rule, cfg: ValidationConfig, threads: int = 0) -> dict[str, Fitted]:
    """Every candidate, trained on all of `data` and nothing else."""
    from threadpoolctl import threadpool_limits

    threads = threads or os.cpu_count() or 1
    with threadpool_limits(threads):
        return _fit(data, rule, cfg, threads)


def _fit(data: Dataset, rule: Rule, cfg: ValidationConfig, threads: int) -> dict[str, Fitted]:
    if not len(data):
        raise ValueError("There is nothing to train on.")
    count = len(data.classes)
    base = frequencies(data.y, count)
    means = {}
    for name, value in data.values.items():
        overall = value.mean()
        sums = np.bincount(data.y, weights=value, minlength=count)
        means[name] = (sums + _PRIOR * overall) / (np.bincount(data.y, minlength=count) + _PRIOR)
    plain = Fitted(
        BASE, data.features, data.classes, base, len(data), data.x.min(axis=0),
        data.x.max(axis=0), means=means,
    )  # fmt: skip
    groups = rule(data.x)
    found = {
        BASE: plain,
        RULE: replace(plain, name=RULE, rule=rule, groups={
            int(g): frequencies(data.y[groups == g], count, base) for g in np.unique(groups)
        }),
    }  # fmt: skip
    if len(np.unique(data.y)) < 2 or len(np.unique(data.day)) < cfg.inner_blocks:
        return found
    good = []
    for name, make in MODELS.items():
        raw, done = _honest_scores(make, data, cfg, threads)
        y = data.y[done]
        if len(np.unique(y)) < 2:
            continue
        calibration = _regression(1.0)
        calibration.fit(np.log(raw[done].clip(1e-4, 1)), y)
        step = (calibration, np.unique(y))
        model, seen = _train(make, data.x, data.y, cfg.seed, threads)
        found[name] = replace(plain, name=name, members=((model, seen, step),))
        own, usual = _calibrated(step, raw[done]), plain.predict(raw[done])
        if losses(own, y).mean() < losses(usual, y).mean():
            good += found[name].members
    if len(good) > 1:
        found[ENSEMBLE] = replace(plain, name=ENSEMBLE, members=tuple(good))
    return found


def single_thread(fitted: Fitted) -> Fitted:
    """One prediction at a time is faster without starting threads."""
    for model, _, _ in fitted.members:
        if "n_jobs" in model.get_params():
            model.set_params(n_jobs=1)
    return fitted
