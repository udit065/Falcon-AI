"""Module 5. Turns the smart money concepts on five timeframes into evidence for SMC.

Each timeframe gives four votes from -1 (bearish) to 1 (bullish):

- structure: the last break, while it is still valid. BOS counts more than CHOCH.
- zone: a recent return to an order block or fair value gap that has held.
- liquidity: a recent sweep or, for less, an inducement.
- location: discount in an up structure, or premium in a down structure.

The votes are weighted, then the timeframes are. A vote or a timeframe without data adds 0
and the weights are not rescaled.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from falcon.contracts import (
    Bias,
    Component,
    DataStatus,
    Evidence,
    MarketData,
    Stock,
    Timeframe,
    Universe,
)
from falcon.core import config
from falcon.smc.candles import Loaded, load, previous_session
from falcon.smc.detector import POOLS, ZONES, Concept, Detector, Event, Item, detect
from falcon.smc.settings import Settings

D1, H4, H1, M15, M5 = (
    Timeframe.D1, Timeframe.H4, Timeframe.H1, Timeframe.M15, Timeframe.M5,
)  # fmt: skip
ORDER = (D1, H4, H1, M15, M5)
# Without these there is no higher timeframe view to give.
REQUIRED = (D1, H4, H1)
WORD = {1: "bullish", -1: "bearish"}
LABEL = {
    Concept.BOS: "break of structure", Concept.CHOCH: "change of character",
    Concept.ORDER_BLOCK: "order block", Concept.FVG: "fair value gap",
    Concept.SWEEP: "liquidity sweep", Concept.INDUCEMENT: "inducement",
}  # fmt: skip


@dataclass(frozen=True)
class Reading:
    """What one timeframe says."""

    detector: Detector
    votes: Mapping[str, float]
    score: float
    trigger: Item | None
    """The sweep or inducement behind the liquidity vote."""
    retest: Item | None
    """The mitigation behind the zone vote."""


def newest(detector: Detector, max_age: int, match: Callable[[Event], bool]) -> Item | None:
    """The latest matching item that is still valid and at most `max_age` bars old."""
    oldest = len(detector.bars) - max_age
    items = [x for x in detector.live if x.index >= oldest and match(x.event)]
    return max(items, key=lambda x: x.index, default=None)


def read(detector: Detector, s: Settings) -> Reading:
    votes = dict.fromkeys(("structure", "zone", "liquidity", "location"), 0.0)
    last = detector.last_break
    if last is not None and detector.is_live(last):
        votes["structure"] = last.event.side * (
            (1.0 if last.event.concept is Concept.BOS else s.choch_vote)
            * (1.0 if last.event.displaced else s.no_displacement_factor)
        )
    retest = newest(detector, s.recent_bars, lambda e: e.concept is Concept.MITIGATION)
    if retest:
        votes["zone"] = float(retest.event.side)
    recent = s.recent_bars
    trigger = newest(detector, recent, lambda e: e.concept is Concept.SWEEP) or newest(
        detector, recent, lambda e: e.concept is Concept.INDUCEMENT
    )
    if trigger:
        full = trigger.event.concept is Concept.SWEEP
        votes["liquidity"] = trigger.event.side * (1.0 if full else s.inducement_vote)
    if votes["structure"] and detector.position is not None:
        lean = 1 - 2 * detector.position
        votes["location"] = lean if lean * votes["structure"] > 0 else 0.0
    weights = s.vote_weights.model_dump()
    score = sum(weights[name] * vote for name, vote in votes.items())
    return Reading(detector, votes, score, trigger, retest)


def confirms(readings: Mapping[Timeframe, Reading]) -> int:
    """1 or -1 when SMC confirms an entry on that side, else 0.

    The 4H and 1H structures must agree and be valid, and 15m or 5m must show a valid sweep,
    inducement or zone retest on the same side, with neither showing one against it.
    """
    larger = {readings[tf].votes["structure"] for tf in (H4, H1)}
    sides = {(v > 0) - (v < 0) for v in larger}
    if len(sides) != 1 or 0 in sides:
        return 0
    side = sides.pop()
    entries = [
        item.event.side for tf in (M15, M5) if tf in readings
        for item in (readings[tf].trigger, readings[tf].retest) if item
    ]  # fmt: skip
    return side if entries and set(entries) == {side} else 0


class SmartMoneyEngine:
    name = "smc"
    components = (Component.SMC,)

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings

    @property
    def settings(self) -> Settings:
        if self._settings is None:
            self._settings = config.load("smc", Settings)
        return self._settings

    def _load(self, stock: Stock, as_of: datetime, data: MarketData) -> dict[Timeframe, Loaded]:
        """Finest first, so that its sessions show which day the others should reach."""
        s = self.settings
        loaded: dict[Timeframe, Loaded] = {}
        previous = None
        for tf in reversed(ORDER):
            loaded[tf] = load(
                data, stock.instrument_key, tf, as_of, s.history, min_bars=s.min_bars,
                grace_minutes=s.grace_minutes, previous_session=previous,
            )  # fmt: skip
            previous = previous or previous_session(loaded[tf].candles, as_of)
        return loaded

    def evaluate(
        self, stock: Stock, as_of: datetime, data: MarketData, universe: Universe
    ) -> Sequence[Evidence]:
        s = self.settings
        loaded = self._load(stock, as_of, data)
        for tf in ORDER:
            item = loaded[tf]
            # A short 15m or 5m history only lowers the score. Stale or conflicting candles on
            # any timeframe mean the feed cannot be trusted, so nothing is concluded from it.
            untrusted = item.status in (DataStatus.STALE, DataStatus.CONFLICTING)
            if untrusted or (not item.candles and tf in REQUIRED):
                return (
                    Evidence.unknown(
                        Component.SMC, self.name, stock.symbol, as_of, item.warnings[0],
                        item.status,
                    ),
                )  # fmt: skip

        readings = {
            tf: read(detect(loaded[tf].candles, s), s) for tf in ORDER if loaded[tf].candles
        }
        score = sum(s.timeframe_weights[tf] * r.score for tf, r in readings.items())
        side = 0 if abs(score) < s.neutral_band else 1 if score > 0 else -1
        confirmed = confirms(readings)

        warnings = [w for tf in ORDER for w in loaded[tf].warnings]
        for tf, r in readings.items():
            if side and r.votes["structure"] * side < 0:
                warnings.append(f"Conflict: {tf} structure is {WORD[-side]}")
            if side and r.trigger and r.trigger.event.side == -side:
                warnings.append(
                    f"Conflict: recent {WORD[-side]} {LABEL[r.trigger.event.concept]} on {tf}"
                )
        metrics: dict[str, Any] = {
            "score": round(score, 4),
            "confirms": {1: "CE", -1: "PE"}.get(confirmed),
            "known_weight": round(sum(s.timeframe_weights[tf] for tf in readings), 4),
            "timeframes": {str(tf): describe(r, s) for tf, r in readings.items()},
        }
        return (
            Evidence(
                component=Component.SMC, engine=self.name, symbol=stock.symbol, as_of=as_of,
                status=DataStatus.VALID,
                bias={1: Bias.BULLISH, -1: Bias.BEARISH, 0: Bias.NEUTRAL}[side],
                strength=min(1.0, abs(score)) if side else 0.0,
                reasons=reasons(readings, side), warnings=tuple(warnings),
                invalidation=invalidation(readings, side), metrics=metrics,
                provenance=tuple(loaded[tf].provenance(as_of) for tf in readings),
            ),
        )  # fmt: skip


def reasons(readings: Mapping[Timeframe, Reading], side: int) -> tuple[str, ...]:
    out = []
    for tf, r in readings.items():
        last = r.detector.last_break
        if r.votes["structure"] and last and side in (0, last.event.side):
            by = " with displacement" if last.event.displaced else ""
            out.append(
                f"{tf}: {WORD[last.event.side]} {LABEL[last.event.concept]}{by}, "
                f"confirmed {last.event.detected_at:%d %b %H:%M}"
            )
        if r.retest and side in (0, r.retest.event.side):
            e = r.retest.event
            zone = LABEL[Concept((e.ref or "").split(":")[0])]
            out.append(f"{tf}: {WORD[e.side]} {zone} {e.low:.2f} to {e.high:.2f} held a retest")
        if r.trigger and side in (0, r.trigger.event.side):
            e = r.trigger.event
            level = e.low if (e.concept is Concept.SWEEP) == (e.side < 0) else e.high
            out.append(f"{tf}: {WORD[e.side]} {LABEL[e.concept]} at {level:.2f}")
    return tuple(out) or ("No valid smart money setup on any timeframe",)


def invalidation(readings: Mapping[Timeframe, Reading], side: int) -> tuple[str, ...]:
    """The levels that end the evidence behind `side`, larger timeframes first."""
    if not side:
        return ()
    word = "below" if side > 0 else "above"
    out = []
    for tf, r in readings.items():
        last = r.detector.last_break
        if last and r.votes["structure"] * side > 0:
            out.append(f"{tf} close {word} {last.event.invalidation:.2f}, the origin of its break")
        for item in (r.retest, r.trigger):
            if item and item.event.side == side:
                name = LABEL.get(item.event.concept, "retested zone")
                out.append(f"{tf} close {word} {item.event.invalidation:.2f}, the {name}")
    return tuple(out) or ("The combined smart money score turns neutral or reverses",)


def describe(r: Reading, s: Settings) -> dict[str, Any]:
    d = r.detector
    close = d.bars[-1].close
    last = d.last_break
    zones = [x for x in d.live if x.event.concept in ZONES]
    zones.sort(key=lambda x: max(x.event.low - close, close - x.event.high, 0.0))
    pools = [x.event for x in d.live if x.event.concept in POOLS]
    pools.sort(key=lambda e: abs(e.invalidation - close))
    oldest = d.bars[-min(s.recent_bars, len(d.bars))].start
    return {
        "structure": {1: "BULLISH", -1: "BEARISH"}.get(d.structure, "UNKNOWN"),
        "score": round(r.score, 4),
        "votes": {name: round(vote, 4) for name, vote in r.votes.items()},
        "last_break": {**record(last.event), "valid": d.is_live(last)} if last else None,
        "range_position": None if d.position is None else round(d.position, 4),
        "zones": [{**record(x.event), "mitigated": x.mitigated} for x in zones[:4]],
        "buy_side_liquidity": [record(e) for e in pools if e.side > 0][:2],
        "sell_side_liquidity": [record(e) for e in pools if e.side < 0][:2],
        "recent_events": [record(e) for e in d.events if e.detected_at > oldest],
    }


def record(e: Event) -> dict[str, Any]:
    """An event as plain data, ready to be stored as JSON."""
    return {
        "id": e.id, "concept": e.concept.value, "action": e.action, "side": e.side,
        "origin": e.origin.isoformat(), "detected_at": e.detected_at.isoformat(),
        "low": round(e.low, 4), "high": round(e.high, 4),
        "invalidation": None if e.invalidation is None else round(e.invalidation, 4),
        "ref": e.ref,
    }  # fmt: skip
