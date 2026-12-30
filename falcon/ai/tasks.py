"""What the models predict (Module 17), and how the true answer is read from later prices.

Each task has its own model, trained and validated by itself. A label is measured in the
instrument's usual daily moves over the closes of the next sessions. `rule` is Layer 1: a
fixed, readable rule that a trained model has to beat.

Trade quality is not here: it is the expectancy of Module 18 (`falcon.probability`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from falcon.ai.features import FEATURES, PRICE_FEATURES, Seen


@dataclass(frozen=True)
class Task:
    name: str
    about: str
    classes: tuple[str, ...]
    horizon: int  # trading sessions after today
    label: Callable[[Seen, np.ndarray], int]  # the closes of the next `horizon` sessions
    rule: Callable[[np.ndarray], np.ndarray]  # groups rows of the task's features
    # Which way a prediction points: +1 up, -1 down, for each class. None: it has no direction.
    points: Callable[[Seen], tuple[float, ...]] | None = None
    applies: Callable[[Seen], bool] = lambda seen: True
    features: tuple[str, ...] = FEATURES
    index: bool = False  # about NIFTY, as context only


def _column(x: np.ndarray, name: str) -> np.ndarray:
    return x[:, PRICE_FEATURES.index(name)]  # These come first in every task's features.


def _sides(value: np.ndarray, band: float) -> np.ndarray:
    return np.where(value > band, 1, np.where(value < -band, -1, 0))


def _total(seen: Seen, closes: np.ndarray) -> float:
    return math.log(closes[-1] / seen.price) / (seen.usual * math.sqrt(len(closes)))


# Provisional bands, in usual moves. They set what counts as a real move, not when to trade.
_MOVE = 0.4
_TRENDING = 1.0


def _three_way(seen: Seen, closes: np.ndarray) -> int:
    total = _total(seen, closes)
    return 2 if total > _MOVE else 0 if total < -_MOVE else 1


def _continues(seen: Seen, closes: np.ndarray) -> int:
    return int(_total(seen, closes) * math.copysign(1, seen["ret_5"]) > _MOVE)


def _breaks(seen: Seen, closes: np.ndarray) -> int:
    for close in closes:  # The first side to break counts.
        if close > seen.high_20:
            return 2
        if close < seen.low_20:
            return 0
    return 1


def _reverses(seen: Seen, closes: np.ndarray) -> int:
    return int(-_total(seen, closes) * math.copysign(1, seen["ret_20"]) > _MOVE)


def _volatility(seen: Seen, closes: np.ndarray) -> int:
    moves = np.diff(np.log(np.concatenate([[seen.price], closes])))
    ratio = math.sqrt(float((moves**2).mean())) / seen.usual
    return 2 if ratio > 1.25 else 0 if ratio < 0.8 else 1


def rule_trend(x: np.ndarray) -> np.ndarray:
    return _sides(_column(x, "ret_20"), 0.5) * 3 + _sides(_column(x, "ret_5"), 0.5)


def rule_momentum(x: np.ndarray) -> np.ndarray:
    return _sides(np.sign(_column(x, "ret_5")) * _column(x, "ret_20"), 0.5)


def rule_breakout(x: np.ndarray) -> np.ndarray:
    near_top = _column(x, "to_high_20") < 1
    return np.where(near_top, 1, np.where(_column(x, "to_low_20") < 1, -1, 0))


def rule_reversal(x: np.ndarray) -> np.ndarray:
    turning = np.sign(_column(x, "ret_20")) * _column(x, "ret_5")
    return _sides(turning, 0.5)


def rule_volatility(x: np.ndarray) -> np.ndarray:
    return _sides(_column(x, "vol_5_20"), 0.2)


def _up_down(seen: Seen) -> tuple[float, ...]:
    return (-1, 0, 1)


def _with_move(seen: Seen) -> tuple[float, ...]:
    return (0, math.copysign(1, seen["ret_5"]))


def _against_move(seen: Seen) -> tuple[float, ...]:
    return (0, -math.copysign(1, seen["ret_20"]))


def _moving(seen: Seen) -> bool:
    return abs(seen["ret_5"]) > 0.25


def _inside(seen: Seen) -> bool:
    return seen.low_20 < seen.price < seen.high_20


def _trending(seen: Seen) -> bool:
    return abs(seen["ret_20"]) > _TRENDING


_THREE = ("DOWN", "FLAT", "UP")
TASKS: dict[str, Task] = {
    t.name: t
    for t in (
        Task("direction", "where the stock closes after 3 sessions", _THREE, 3, _three_way,
             rule_trend, _up_down),
        Task("trend", "where the stock closes after 10 sessions", _THREE, 10, _three_way,
             rule_trend, _up_down),
        Task("momentum", "whether the move of the last week goes on in the next session",
             ("FADES", "CONTINUES"), 1, _continues, rule_momentum, _with_move, _moving),
        Task("breakout", "whether a close leaves the 20-day range within 3 sessions",
             ("BREAKS DOWN", "STAYS INSIDE", "BREAKS OUT"), 3, _breaks, rule_breakout, _up_down,
             _inside),
        Task("reversal", "whether a strong 20-day move turns within 5 sessions",
             ("HOLDS", "REVERSES"), 5, _reverses, rule_reversal, _against_move, _trending),
        Task("volatility", "how much the stock moves in the next 5 sessions, against the last 20",
             ("CALMER", "SAME", "WILDER"), 5, _volatility, rule_volatility),
        Task("regime", "where NIFTY closes after 5 sessions", ("BEARISH", "SIDEWAYS", "BULLISH"),
             5, _three_way, rule_trend, features=PRICE_FEATURES, index=True),
    )
}  # fmt: skip
