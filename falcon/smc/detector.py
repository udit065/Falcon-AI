"""The 14 smart money concepts as fixed rules over closed candles.

`Detector.step` takes one closed candle at a time and appends to `events`. It never reads
ahead and never edits or removes an event, so a live run and a replay give the same events.
A pattern that needs later candles to be confirmed (a swing point) is dated at the close of
the candle that confirms it; `origin` says where on the chart it sits.

Bullish rules are given; bearish ones mirror them. "ATR" is the simple average true range of
the `atr_period` candles before the current one. A level is "broken" by a close beyond it.

SWING (helper): a high above the `swing_span` highs before it and not below the
    `swing_span` highs after it. Known only after those later candles have closed.
BOS: close above the latest unbroken swing high while the structure is already up.
    Invalid: close below the lowest low between that swing high and the break.
CHOCH: the same close while the structure was down. It turns the structure up.
DISPLACEMENT: body at least `displacement_atr` ATRs and at least `displacement_body` of the
    range. Invalid: close below its low.
FVG: the low of candle 3 is above the high of candle 1 by `fvg_min_atr` ATRs, and rising
    candle 2 traded across the whole gap. An overnight opening gap therefore does not count.
    Invalid: close below the bottom of the gap.
ORDER_BLOCK: when structure breaks up through a leg that holds a displacement candle, the
    last falling candle before the first such candle, high to low. Known at the break.
    Invalid: close below its low.
BUY_SIDE_LIQUIDITY / SELL_SIDE_LIQUIDITY: the stops assumed to rest above a swing high /
    below a swing low. Invalid (taken): close beyond the level. Used up by a sweep.
EQUAL_HIGHS / EQUAL_LOWS: a new swing within `level_tolerance_atr` ATRs of an untaken pool on
    the same side. The two become one pool at the outer price.
SWEEP: a candle trades beyond a pool by more than that tolerance but does not close beyond
    it. Below sell-side liquidity this is bullish. Invalid: close below the sweep's low.
PREMIUM / DISCOUNT: the close is in the upper / lower half of the current range, leaving out
    `equilibrium_band` around the middle. The range is the extremes since the start of the leg
    that last broke structure. Invalid: the close leaves that half.
INDUCEMENT: with structure up, a minor swing low forms above an untouched bullish order block
    or FVG, no more than `inducement_max_atr` ATRs away, and price then trades below it.
    Invalid: close below that zone.
MITIGATION: price first returns to an order block's edge, or fills `fvg_mitigation_depth` of
    an FVG, without closing through it. Invalid: with its zone.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Literal

from falcon.contracts import Candle
from falcon.core.clock import bar_close
from falcon.smc.settings import Settings


class Concept(StrEnum):
    BOS = "bos"
    CHOCH = "choch"
    ORDER_BLOCK = "order_block"
    FVG = "fvg"
    SWEEP = "sweep"
    BUY_SIDE_LIQUIDITY = "buy_side_liquidity"
    SELL_SIDE_LIQUIDITY = "sell_side_liquidity"
    EQUAL_HIGHS = "equal_highs"
    EQUAL_LOWS = "equal_lows"
    PREMIUM = "premium"
    DISCOUNT = "discount"
    DISPLACEMENT = "displacement"
    INDUCEMENT = "inducement"
    MITIGATION = "mitigation"


BREAKS = frozenset({Concept.BOS, Concept.CHOCH})
ZONES = frozenset({Concept.ORDER_BLOCK, Concept.FVG})
POOLS = frozenset({
    Concept.BUY_SIDE_LIQUIDITY, Concept.SELL_SIDE_LIQUIDITY,
    Concept.EQUAL_HIGHS, Concept.EQUAL_LOWS,
})  # fmt: skip
Side = Literal[1, -1]


@dataclass(frozen=True, slots=True)
class Event:
    """`side` is 1 for bullish and -1 for bearish. For a pool it says which side of price
    the pool is on: 1 above (buy-side), -1 below (sell-side)."""

    concept: Concept
    action: Literal["formed", "invalidated"]
    side: Side
    origin: datetime
    detected_at: datetime
    low: float
    high: float
    invalidation: float | None
    """A close beyond this price ends it. None for premium and discount, which follow price."""
    ref: str | None = None
    """The zone that a mitigation or inducement belongs to."""
    displaced: bool = False
    """For a break: the leg had a displacement candle."""

    @property
    def id(self) -> str:
        return f"{self.concept}:{self.side:+d}:{self.origin.isoformat()}"


@dataclass(slots=True)
class Item:
    """A formed event that is still valid, and what has happened to it."""

    event: Event
    index: int
    fails: Side
    """The direction of a close that ends it."""
    mitigated: bool = False


@dataclass(frozen=True, slots=True)
class Swing:
    index: int
    price: float


@dataclass
class Detector:
    settings: Settings
    bars: list[Candle] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    live: list[Item] = field(default_factory=list)
    structure: Literal[1, 0, -1] = 0
    last_break: Item | None = None
    position: float | None = None
    """Where the last close is in the current range: 0 at its low, 1 at its high."""

    _ranges: list[float] = field(default_factory=list)
    _swings: dict[int, Swing | None] = field(default_factory=lambda: {1: None, -1: None})
    _minor: dict[int, Swing | None] = field(default_factory=lambda: {1: None, -1: None})
    _impulses: list[tuple[int, Side]] = field(default_factory=list)
    _range: tuple[float, float] | None = None
    _location: Event | None = None

    def run(self, candles: Iterable[Candle]) -> Detector:
        for candle in candles:
            self.step(candle)
        return self

    def step(self, bar: Candle) -> None:
        if self.bars and bar.start <= self.bars[-1].start:
            raise ValueError("Candles must be in time order without duplicates.")
        atr = self.atr
        previous = self.bars[-1].close if self.bars else bar.open
        self.bars.append(bar)
        self._ranges.append(max(bar.high, previous) - min(bar.low, previous))
        self._expire()
        if atr:
            self._pools(bar, atr)
            self._induce(bar, atr)
        self._review(bar)
        if atr:
            self._displacement(bar, atr)
            self._gap(bar, atr)
        # Breaks use the swings known before this candle, so they come before new swings.
        self._break(bar)
        self._confirm(atr)
        self._locate(bar)

    @property
    def atr(self) -> float | None:
        """Over the newest candles only, so that it does not depend on where history starts."""
        n = self.settings.atr_period
        return sum(self._ranges[-n:]) / n if len(self._ranges) >= n else None

    # Bookkeeping

    @property
    def _now(self) -> datetime:
        return bar_close(self.bars[-1].start, self.bars[-1].timeframe)

    def _form(
        self, concept: Concept, side: Side, origin: int, low: float, high: float,
        invalidation: float | None, *, fails: Side | None = None, ref: str | None = None,
        displaced: bool = False,
    ) -> Item:  # fmt: skip
        event = Event(
            concept, "formed", side, self.bars[origin].start, self._now, low, high, invalidation,
            ref, displaced,
        )  # fmt: skip
        self.events.append(event)
        item = Item(event, len(self.bars) - 1, fails or (-1 if side > 0 else 1))
        if invalidation is not None:
            self.live.append(item)
        return item

    def _end(self, event: Event) -> None:
        self.events.append(
            Event(
                event.concept, "invalidated", event.side, event.origin, self._now, event.low,
                event.high, event.invalidation, event.ref, event.displaced,
            )
        )  # fmt: skip

    def _expire(self) -> None:
        oldest = len(self.bars) - 1 - self.settings.max_age
        self.live = [item for item in self.live if item.index >= oldest]
        self._impulses = [x for x in self._impulses if x[0] >= oldest]

    def is_live(self, item: Item | None) -> bool:
        return item is not None and any(x is item for x in self.live)

    # Rules, in the order that `step` applies them

    def _pools(self, bar: Candle, atr: float) -> None:
        reach = self.settings.level_tolerance_atr * atr
        for side in (1, -1):
            extreme = bar.high if side > 0 else bar.low
            swept = [
                item for item in self.live
                if item.event.concept in POOLS and item.event.side == side
                and side * (extreme - item.event.invalidation) > reach
                and side * (bar.close - item.event.invalidation) <= 0
            ]  # fmt: skip
            if not swept:
                continue
            self.live = [x for x in self.live if not any(x is y for y in swept)]
            # One candle is one sweep, however many pools it takes. Keep the furthest level.
            level = max((x.event.invalidation for x in swept), key=lambda p: side * p)
            low, high = sorted((level, extreme))
            self._form(Concept.SWEEP, -side, len(self.bars) - 1, low, high, extreme)

    def _induce(self, bar: Candle, atr: float) -> None:
        side = self.structure
        bait = self._minor[-side] if side else None
        if bait is None:
            return
        extreme = bar.low if side > 0 else bar.high
        if side * (bait.price - extreme) <= 0:
            return
        self._minor[-side] = None
        near = []
        for item in self.live:
            e = item.event
            if e.concept not in ZONES or e.side != side or item.mitigated:
                continue
            distance = side * (bait.price - (e.high if side > 0 else e.low))
            if item.index < bait.index and 0 < distance <= self.settings.inducement_max_atr * atr:
                near.append((distance, item))
        if near:
            zone = min(near, key=lambda x: x[0])[1].event
            low, high = sorted((bait.price, extreme))
            self._form(
                Concept.INDUCEMENT, side, bait.index, low, high, zone.invalidation, ref=zone.id
            )

    def _review(self, bar: Candle) -> None:
        """Ends what this close invalidates, and marks zones that price came back to."""
        kept, ended, touched = [], [], []
        for item in self.live:
            e = item.event
            if item.fails * (bar.close - e.invalidation) > 0:
                ended.append(e)
                continue
            kept.append(item)
            if e.concept in ZONES and not item.mitigated:
                depth = self.settings.fvg_mitigation_depth if e.concept is Concept.FVG else 0.0
                size = depth * (e.high - e.low)
                reached = bar.low <= e.high - size if e.side > 0 else bar.high >= e.low + size
                if reached:
                    item.mitigated = True
                    touched.append(e)
        self.live = kept
        for e in ended:
            self._end(e)
        here = len(self.bars) - 1
        for e in touched:
            self._form(Concept.MITIGATION, e.side, here, e.low, e.high, e.invalidation, ref=e.id)

    def _displacement(self, bar: Candle, atr: float) -> None:
        s = self.settings
        body = bar.close - bar.open
        big = abs(body) >= s.displacement_atr * atr
        if big and abs(body) >= s.displacement_body * (bar.high - bar.low):
            side = 1 if body > 0 else -1
            here = len(self.bars) - 1
            self._impulses.append((here, side))
            stop = bar.low if side > 0 else bar.high
            self._form(Concept.DISPLACEMENT, side, here, bar.low, bar.high, stop)

    def _gap(self, bar: Candle, atr: float) -> None:
        if len(self.bars) < 3:
            return
        first, middle = self.bars[-3], self.bars[-2]
        for side in (1, -1):
            low, high = (first.high, bar.low) if side > 0 else (bar.high, first.low)
            if high <= low or high - low < self.settings.fvg_min_atr * atr:
                continue
            crossed = middle.low <= low and middle.high >= high
            if crossed and side * (middle.close - middle.open) > 0:
                stop = low if side > 0 else high
                self._form(Concept.FVG, side, len(self.bars) - 2, low, high, stop)

    def _break(self, bar: Candle) -> None:
        for side in (1, -1):
            swing = self._swings[side]
            if swing is None or side * (bar.close - swing.price) <= 0:
                continue
            self._swings[side] = None
            here = len(self.bars) - 1
            span = range(swing.index, here + 1)
            if side > 0:
                start = min(reversed(span), key=lambda i: self.bars[i].low)
                origin = self.bars[start].low
            else:
                start = max(reversed(span), key=lambda i: self.bars[i].high)
                origin = self.bars[start].high
            impulse = next((i for i, d in self._impulses if d == side and i >= start), None)
            low, high = sorted((origin, swing.price))
            if self.structure:
                self.last_break = self._form(
                    Concept.BOS if self.structure == side else Concept.CHOCH, side, swing.index,
                    low, high, origin, displaced=impulse is not None,
                )  # fmt: skip
            # The very first break only sets the direction: there is nothing to continue or change.
            self.structure = side
            leg = self.bars[start:]
            self._range = (min(b.low for b in leg), max(b.high for b in leg))
            if impulse is not None:
                self._order_block(side, impulse)

    def _order_block(self, side: Side, impulse: int) -> None:
        for i in range(impulse - 1, max(-1, impulse - 1 - self.settings.order_block_lookback), -1):
            block = self.bars[i]
            if side * (block.close - block.open) >= 0:
                continue
            stop = block.low if side > 0 else block.high
            known = any(
                e.concept is Concept.ORDER_BLOCK and e.side == side and e.origin == block.start
                for e in reversed(self.events)
            )
            failed = any(side * (b.close - stop) < 0 for b in self.bars[i + 1 :])
            if not known and not failed:
                self._form(Concept.ORDER_BLOCK, side, i, block.low, block.high, stop)
            return

    def _swing(self, side: int, span: int) -> Swing | None:
        """The swing point that the newest candle confirms, if any."""
        middle = len(self.bars) - 1 - span
        if middle < span:
            return None
        prices = [side * (b.high if side > 0 else b.low) for b in self.bars[middle - span :]]
        price = prices[span]
        if price > max(prices[:span]) and price >= max(prices[span + 1 :]):
            return Swing(middle, side * price)
        return None

    def _confirm(self, atr: float | None) -> None:
        for side in (1, -1):
            self._minor[side] = self._swing(side, self.settings.minor_span) or self._minor[side]
            swing = self._swing(side, self.settings.swing_span)
            if swing is None:
                continue
            self._swings[side] = swing
            if atr is None:
                continue
            equal = [
                x for x in self.live
                if x.event.concept in POOLS and x.event.side == side
                and abs(x.event.invalidation - swing.price)
                <= self.settings.level_tolerance_atr * atr
            ]  # fmt: skip
            if equal:
                self.live = [x for x in self.live if not any(x is y for y in equal)]
                prices = [swing.price, *(p for x in equal for p in (x.event.low, x.event.high))]
                level = max(prices) if side > 0 else min(prices)
                concept = Concept.EQUAL_HIGHS if side > 0 else Concept.EQUAL_LOWS
                self._form(concept, side, swing.index, min(prices), max(prices), level, fails=side)
            else:
                concept = Concept.BUY_SIDE_LIQUIDITY if side > 0 else Concept.SELL_SIDE_LIQUIDITY
                self._form(
                    concept, side, swing.index, swing.price, swing.price, swing.price, fails=side
                )

    def _locate(self, bar: Candle) -> None:
        if self._range is None:
            return
        low, high = min(self._range[0], bar.low), max(self._range[1], bar.high)
        self._range = (low, high)
        if high <= low:
            return
        self.position = (bar.close - low) / (high - low)
        away = self.position - 0.5
        concept = None
        if abs(away) > self.settings.equilibrium_band:
            concept = Concept.PREMIUM if away > 0 else Concept.DISCOUNT
        if self._location is not None and self._location.concept is concept:
            return
        if self._location is not None:
            self._end(self._location)
            self._location = None
        if concept is not None:
            middle = (low + high) / 2
            part = (middle, high) if concept is Concept.PREMIUM else (low, middle)
            side = -1 if concept is Concept.PREMIUM else 1
            self._location = self._form(concept, side, len(self.bars) - 1, *part, None).event


def detect(candles: Sequence[Candle], settings: Settings) -> Detector:
    return Detector(settings).run(candles)
