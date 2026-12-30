"""What the probability model sees of a planned trade: the points of every scoring component.

The backtest stores exactly these points for each past setup, so training and live use see
the same thing. A component without data has 0 points and lowers the coverage.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date

import numpy as np

from falcon.contracts import INITIAL_WEIGHTS, Component, Evidence, OptionType
from falcon.decision.score import rate

Points = Mapping[Component, tuple[float, float]]

FEATURES = (
    *(f"for_{c}" for c in INITIAL_WEIGHTS), *(f"against_{c}" for c in INITIAL_WEIGHTS),
    "coverage", "is_call", "days_to_expiry", "score",
)  # fmt: skip


def points_of(evidence: Sequence[Evidence]) -> dict[Component, tuple[float, float]]:
    """As in `falcon.backtest.collect`: the CE and PE points of components with valid data."""
    found = {}
    for component in Component:
        rating = rate([e for e in evidence if e.component is component])
        if rating.coverage:
            found[component] = (rating.bullish, rating.bearish)
    return found


def features(points: Points, side: OptionType, on: date, expiry: date) -> np.ndarray:
    own, other = (0, 1) if side is OptionType.CE else (1, 0)
    pairs = [points.get(c, (0.0, 0.0)) for c in INITIAL_WEIGHTS]
    favour, against = [p[own] for p in pairs], [p[other] for p in pairs]
    coverage = sum(w for c, w in INITIAL_WEIGHTS.items() if c in points)
    return np.array(
        [*favour, *against, coverage, side is OptionType.CE, (expiry - on).days, sum(favour)],
        dtype=float,
    )


def rule_score(x: np.ndarray) -> np.ndarray:
    """The fixed rule: how often trades with a similar total score worked."""
    return (x[:, FEATURES.index("score")] // 10).astype(int)
