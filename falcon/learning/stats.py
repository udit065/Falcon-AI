"""Whether an average result, or a difference between two, can be luck.

Trades of one week share the same market, so ten trades in a week are far from ten separate
proofs. The error is therefore worked out from weekly totals (cluster-robust), and the number
of weeks, not of trades, decides how wide the range is (Student's t).
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from pydantic import BaseModel


class Range(BaseModel):
    low: float
    mean: float
    high: float


@lru_cache
def t_quantile(tail: float, freedom: int) -> float:
    """The value that Student's t passes with probability `tail`, on one side."""
    # With t = sqrt(freedom) * tan(angle), the density over the angle is cos^(freedom - 1).
    angle = np.linspace(0, np.pi / 2, 200_001)
    density = np.cos(angle) ** (freedom - 1)
    area = np.concatenate([[0.0], np.cumsum((density[1:] + density[:-1]) / 2)])
    found = np.interp(1 - 2 * tail, area / area[-1], angle)
    return float(np.sqrt(freedom) * np.tan(found))


def _range(mean: float, pull: np.ndarray, weeks: np.ndarray, count: int, tail: float) -> Range:
    """`pull` is how far each trade moves the mean; `count` the weeks that inform it."""
    _, place = np.unique(weeks, return_inverse=True)
    totals = np.bincount(place, weights=pull)
    error = float(np.sqrt((totals**2).sum() * count / (count - 1)))
    margin = t_quantile(tail, count - 1) * error
    return Range(low=mean - margin, mean=mean, high=mean + margin)


def average(values: Sequence[float], weeks: Sequence[int], tail: float) -> Range | None:
    """None when everything is from one week: nothing can be said then."""
    v, w = np.asarray(values, float), np.asarray(weeks)
    count = len(np.unique(w))
    if count < 2:
        return None
    return _range(float(v.mean()), (v - v.mean()) / len(v), w, count, tail)


def difference(
    values: Sequence[float], inside: Sequence[bool], weeks: Sequence[int], tail: float
) -> Range | None:
    """The average of the trades inside a group less that of the others."""
    v, g, w = np.asarray(values, float), np.asarray(inside, bool), np.asarray(weeks)
    count = min(len(np.unique(w[g])), len(np.unique(w[~g])))
    if count < 2:
        return None
    own, other = float(v[g].mean()), float(v[~g].mean())
    pull = np.where(g, (v - own) / g.sum(), -(v - other) / (~g).sum())
    return _range(own - other, pull, w, count, tail)
