"""The calculations of Module 15. Closing prices in; every score runs from -1 to 1."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from falcon.sector.series import Series


class Phase(StrEnum):
    """Where a sector stands against the market. Money tends to move around in this order."""

    LEADING = "LEADING"  # stronger over the long window and over the last days
    WEAKENING = "WEAKENING"  # stronger, but losing ground lately
    LAGGING = "LAGGING"  # weaker, and still losing ground
    IMPROVING = "IMPROVING"  # weaker, but gaining lately


class Break(StrEnum):
    BREAKOUT = "BREAKOUT"
    BREAKDOWN = "BREAKDOWN"
    NONE = "NONE"


@dataclass(frozen=True)
class Relative:
    """One series against another."""

    long_pct: float
    short_pct: float
    score: float

    @property
    def phase(self) -> Phase:
        if self.long_pct > 0:
            return Phase.LEADING if self.short_pct > 0 else Phase.WEAKENING
        return Phase.IMPROVING if self.short_pct > 0 else Phase.LAGGING


def _squash(change: float, daily: float, sessions: int) -> float:
    """A move measured in the size that chance alone would usually give over that time."""
    return math.tanh(change / (daily * math.sqrt(sessions))) if daily > 1e-12 else 0.0


def relative(
    series: Series, against: Series, long: int, short: int, min_overlap: float, back: int = 0
) -> Relative | None:
    """How much more `series` moved than `against`, as it stood `back` sessions ago.

    None when either lacks the sessions that the comparison starts or ends on.
    """
    if len(against) < long + back + 1:
        return None
    stop = len(against) - back
    window = against.days[stop - long - 1 : stop]
    own, other = series.by_day, against.by_day
    first, middle, last = window[0], window[-1 - short], window[-1]
    common = [d for d in window if d in own]
    if any(d not in own for d in (first, middle, last)) or len(common) < min_overlap * len(window):
        return None
    line = {d: math.log(own[d] / other[d]) for d in common}
    daily = float(np.std(np.diff([line[d] for d in common])))
    long_move, short_move = line[last] - line[first], line[last] - line[middle]
    score = (_squash(long_move, daily, long) + _squash(short_move, daily, short)) / 2
    return Relative(math.expm1(long_move) * 100, math.expm1(short_move) * 100, score)


def daily_move(closes: np.ndarray) -> float:
    """The usual size of one session's move, as a fraction."""
    return float(np.std(np.diff(np.log(closes)))) if len(closes) > 2 else 0.0


def ema(closes: np.ndarray, length: int) -> float:
    value, step = float(closes[0]), 2 / (length + 1)
    for close in closes[1:]:
        value += step * (float(close) - value)
    return value


def trend(series: Series, sessions: int) -> float | None:
    """Half from the order of price, 20 EMA and 50 EMA; half from the size of the recent move.

    Gaps between the averages are measured in usual daily moves, so that averages lying on top
    of each other in a flat market do not count as an order.
    """
    closes = series.closes
    if len(closes) < max(50, sessions) + 1:
        return None
    stack = [series.last, ema(closes, 20), ema(closes, 50)]
    daily = daily_move(closes[-51:])
    order = sum(_squash(math.log(a / b), daily, 1) for a, b in zip(stack, stack[1:], strict=False))
    move = math.log(closes[-1] / closes[-1 - sessions])
    return (order / 2 + _squash(move, daily, sessions)) / 2


def find_break(
    series: Series, sessions: int, fresh: int, buffer: float
) -> tuple[Break, float | None]:
    """A close beyond every close of the sessions before it, within the last `fresh` ones.

    Price must still be beyond that level, so a failed breakout is not reported as one.
    """
    closes = series.closes
    if len(closes) < sessions + fresh:
        return Break.NONE, None
    margin = buffer * daily_move(closes[-51:])
    for i in range(len(closes) - fresh, len(closes)):
        before = closes[i - sessions : i]
        high, low = float(before.max()), float(before.min())
        if closes[i] > high * (1 + margin) and closes[-1] > high:
            return Break.BREAKOUT, high
        if closes[i] < low * (1 - margin) and closes[-1] < low:
            return Break.BREAKDOWN, low
    return Break.NONE, None
