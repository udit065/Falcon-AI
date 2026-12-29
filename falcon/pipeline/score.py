"""Adds up the evidence with the document's initial weights (Module 20).

A component adds weight x strength to the direction it supports, and nothing to the other.
Missing, stale or conflicting evidence adds 0 and lowers `coverage`; the score is never
rescaled to hide that. Liquidity has no direction, so it adds to both.

The score ranks stocks. It is not a probability, and the weights are not proven.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from falcon.contracts import (
    INITIAL_WEIGHTS,
    Bias,
    Component,
    DataStatus,
    Evidence,
    OptionType,
)

_SIDE = {OptionType.CE: Bias.BULLISH, OptionType.PE: Bias.BEARISH}


@dataclass(frozen=True)
class Rating:
    bullish: float
    bearish: float
    coverage: float

    @property
    def direction(self) -> OptionType | None:
        """The option type that the stronger side would buy. None when they are equal."""
        if self.bullish == self.bearish:
            return None
        return OptionType.CE if self.bullish > self.bearish else OptionType.PE

    @property
    def score(self) -> float:
        return max(self.bullish, self.bearish)

    @property
    def lead(self) -> float:
        return abs(self.bullish - self.bearish)


def rate(evidence: Sequence[Evidence]) -> Rating:
    totals = dict.fromkeys(OptionType, 0.0)
    coverage = 0.0
    for component, weight in INITIAL_WEIGHTS.items():
        valid = [
            e for e in evidence if e.component is component and e.status is DataStatus.VALID
        ]
        if not valid:
            continue
        coverage += weight
        for side in OptionType:
            # Several engines on one component: the weakest agreement counts, never the sum.
            totals[side] += weight * min(_support(e, side) for e in valid)
    return Rating(round(totals[OptionType.CE], 2), round(totals[OptionType.PE], 2), coverage)


def _support(evidence: Evidence, side: OptionType) -> float:
    strength = evidence.strength or 0.0
    if evidence.component is Component.LIQUIDITY:
        sides = evidence.metrics.get("liquidity")
        own = sides.get(side.value) if isinstance(sides, dict) else None
        return own["score"] if own else strength
    return strength if evidence.bias is _SIDE[side] else 0.0
