"""How a stock moved since something was published, next to its usual moves."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from statistics import pstdev

from falcon.contracts import MarketData, Provenance, Timeframe
from falcon.core.clock import IST, bar_close

BENCHMARK = "NSE_INDEX|Nifty 50"


@dataclass(frozen=True)
class Reaction:
    move_pct: float  # of the stock, less that of NIFTY where it is known
    against_market: bool
    sessions: int
    usual_moves: float  # the move, in usual moves for this many sessions
    base: float
    provenance: Provenance


def reaction(
    data: MarketData, key: str, start: datetime, end: datetime, as_of: datetime, sessions: int
) -> Reaction | str:
    """From the last daily close before `start` to the newest price after `end`, or why not."""
    latest = data.candles(key, Timeframe.M5, as_of, 1)
    if not latest:
        return "the stock price is unknown"
    seen = bar_close(latest[-1].start, Timeframe.M5)
    if latest[-1].start < end:
        return "the stock has not traded since"
    daily = data.candles(key, Timeframe.D1, as_of, sessions + 60)
    before = [b for b in daily if bar_close(b.start, Timeframe.D1) <= start]
    if len(before) < sessions + 1:
        return "too little price history from before"
    window = [b.close for b in before[-sessions - 1 :]]
    moves = [math.log(b / a) for a, b in zip(window, window[1:], strict=False)]
    usual = pstdev(moves) * 100
    if usual <= 0:
        return "the price did not move before"
    base = window[-1]
    move = (latest[-1].close / base - 1) * 100
    market = _market_move(data, before[-1].start, seen, as_of, sessions)
    days = {b.start.astimezone(IST).date() for b in daily if b.start > before[-1].start}
    count = len(days | {seen.astimezone(IST).date()})
    move -= market or 0.0
    return Reaction(
        move_pct=move, against_market=market is not None, sessions=count,
        usual_moves=move / (usual * math.sqrt(count)), base=base,
        provenance=Provenance(source="stored-candles", data_ts=seen, received_ts=seen),
    )  # fmt: skip


def _market_move(
    data: MarketData, base_day: datetime, seen: datetime, as_of: datetime, sessions: int
) -> float | None:
    """None unless NIFTY has a price for the same two moments."""
    now = data.candles(BENCHMARK, Timeframe.M5, as_of, 1)
    if not now or bar_close(now[-1].start, Timeframe.M5) != seen:
        return None
    daily = data.candles(BENCHMARK, Timeframe.D1, as_of, sessions + 60)
    base = next((b.close for b in daily if b.start == base_day), None)
    return (now[-1].close / base - 1) * 100 if base else None
