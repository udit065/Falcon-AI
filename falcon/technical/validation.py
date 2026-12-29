"""Tests each vote on its own against what the price did next.

The document asks for indicator signals to be validated independently. This measures
direction in the stock only: it knows nothing about option premiums, time decay or costs,
so a good result here is not proof of a profitable trade.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from falcon.contracts import EvidenceEngine, MarketData, Stock, Timeframe, Universe


@dataclass(frozen=True)
class VoteResult:
    vote: str
    samples: int
    hit_rate: float | None
    edge_pct: float | None  # Mean move in the vote's direction, less the average drift.
    t_stat: float | None


def validate_votes(
    engine: EvidenceEngine,
    stock: Stock,
    data: MarketData,
    universe: Universe,
    times: Sequence[datetime],
    horizon: timedelta,
) -> list[VoteResult]:
    """`times` must be at least `horizon` apart, or the samples would overlap.

    Moments whose outcome is not in the data yet are left out. Votes of 0 are not counted.
    """
    if any(b - a < horizon for a, b in zip(times, times[1:], strict=False)):
        raise ValueError("Times must be in order and at least one horizon apart.")

    def price(at: datetime):
        bar = data.candles(stock.instrument_key, Timeframe.M5, at, 1)
        return bar[-1] if bar else None

    moves: list[float] = []
    votes: dict[str, list[float]] = {}
    for at in times:
        now, later = price(at), price(at + horizon)
        if now is None or later is None or later.start <= now.start:
            continue
        # Without a bar near the end of the horizon, the outcome is not known.
        if at + horizon - later.start > timedelta(days=4):
            continue
        row = {
            name: value
            for evidence in engine.evaluate(stock, at, data, universe)
            for name, value in evidence.metrics.get("votes", {}).items()
        }
        for name in votes.keys() | row.keys():
            votes.setdefault(name, [0.0] * len(moves)).append(row.get(name) or 0.0)
        moves.append((later.close / now.close - 1) * 100)

    change = np.array(moves)
    out = []
    for name in sorted(votes):
        side = np.sign(votes[name])
        used = side != 0
        n = int(used.sum())
        if n == 0:
            out.append(VoteResult(name, 0, None, None, None))
            continue
        gains = side[used] * (change[used] - change.mean())
        spread = float(gains.std(ddof=1)) if n > 1 else 0.0
        out.append(
            VoteResult(
                name, n, float((side[used] * change[used] > 0).mean()), float(gains.mean()),
                float(gains.mean()) / spread * math.sqrt(n) if spread > 0 else None,
            )  # fmt: skip
        )
    return out
