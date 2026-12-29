"""Historical check: what did price do after each concept was detected?

For every event the entry is the open of the next candle. It is a hit when price moves one
ATR in the event's direction before one ATR against it, within `horizon` candles. When one
candle touches both, it counts as a miss. Outcomes that are not reached are left out of the
rate and counted. `baseline` is the hit rate of an entry on every candle in the same
direction, so a concept is only informative when it beats that by more than its error.

This measures the stock, not option profit: no premium, spread or cost is included.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from falcon.contracts import Candle
from falcon.core.clock import bar_close
from falcon.smc.detector import Concept, Detector
from falcon.smc.settings import Settings


@dataclass(frozen=True)
class Outcome:
    concept: Concept
    side: int
    events: int
    decided: int
    hits: int
    baseline: float | None

    @property
    def hit_rate(self) -> float | None:
        return self.hits / self.decided if self.decided else None

    @property
    def error(self) -> float | None:
        """One standard error of the hit rate. Overlapping events make the true one larger."""
        rate = self.hit_rate
        return None if rate is None else math.sqrt(rate * (1 - rate) / self.decided)


def _hit(candles: Sequence[Candle], index: int, side: int, atr: float, horizon: int) -> bool | None:
    after = candles[index + 1 : index + 1 + horizon]
    if not after:
        return None
    entry = after[0].open
    for bar in after:
        against = bar.low <= entry - atr if side > 0 else bar.high >= entry + atr
        if against:
            return False
        if bar.high >= entry + atr if side > 0 else bar.low <= entry - atr:
            return True
    return None


def measure(candles: Sequence[Candle], settings: Settings, horizon: int = 20) -> list[Outcome]:
    detector = Detector(settings)
    atrs: list[float | None] = []
    for candle in candles:
        detector.step(candle)
        atrs.append(detector.atr)
    at = {bar_close(c.start, c.timeframe): i for i, c in enumerate(candles)}

    def score(entries: Sequence[int], side: int) -> tuple[int, int]:
        results = [_hit(candles, i, side, atr, horizon) for i in entries if (atr := atrs[i])]
        return sum(r is True for r in results), sum(r is not None for r in results)

    base = {side: score(range(len(candles)), side) for side in (1, -1)}
    out = []
    for concept in Concept:
        for side in (1, -1):
            found = [
                at[e.detected_at] for e in detector.events
                if e.concept is concept and e.side == side and e.action == "formed"
            ]  # fmt: skip
            # A pool's side says where it rests. As a target, price would move towards it.
            hits, decided = score(found, side)
            if found:
                every = base[side]
                out.append(
                    Outcome(
                        concept, side, len(found), decided, hits,
                        every[0] / every[1] if every[1] else None,
                    )
                )  # fmt: skip
    return out
