"""Small, quick datasets and models."""

from datetime import date

import numpy as np

from falcon.ai.config import ValidationConfig
from falcon.ai.models import Dataset
from falcon.ai.validate import Question

RULES = ValidationConfig(
    train_days=40, test_days=20, min_test_samples=300, min_test_blocks=5, min_holdout_samples=80,
    simulations=300, max_calibration_error=0.08, max_holdout_error=0.15,
)  # fmt: skip
START = date(2026, 1, 5).toordinal()


def no_rule(x):
    return np.zeros(len(x), dtype=int)


def ask(**changes):
    values = dict(
        purpose="direction", about="a test", rule=no_rule, events={"UP": (1,)}, horizon=2
    )
    return Question(**{**values, **changes})


def dataset(edge=1.5, *, days=100, per_day=15, seed=1, ahead=2):
    """Two features, of which the first moves the odds of UP by `edge`."""
    rng = np.random.default_rng(seed)
    n = days * per_day
    x = rng.normal(size=(n, 2))
    y = (rng.random(n) < 1 / (1 + np.exp(-edge * x[:, 0]))).astype(int)
    day = START + np.repeat(np.arange(days), per_day)
    return Dataset(x, y, day, day + ahead, ("a", "b"), ("DOWN", "UP"))
