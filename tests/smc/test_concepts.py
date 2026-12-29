"""A hand-made chart for each concept. Prices are chosen so that the answer can be read off."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from falcon.contracts import Candle, Timeframe
from falcon.core import config
from falcon.core.clock import IST, bar_close
from falcon.smc.detector import Concept, Detector, Event, detect
from falcon.smc.settings import Settings

# Swings need one bar on each side and ATR three bars, so that the charts stay short.
S = config.load("smc", Settings).model_copy(update={"swing_span": 1, "atr_period": 3})
START = datetime(2026, 12, 1, 9, 15, tzinfo=IST)
FLIP = {
    Concept.BUY_SIDE_LIQUIDITY: Concept.SELL_SIDE_LIQUIDITY,
    Concept.EQUAL_HIGHS: Concept.EQUAL_LOWS,
    Concept.PREMIUM: Concept.DISCOUNT,
}
FLIP |= {b: a for a, b in FLIP.items()}

QUIET = [(100, 101, 99, 100)] * 4  # No swing: equal highs are not above each other. ATR is 2.
PEAK = [(100, 104, 99.5, 102), (102, 103, 100, 101)]  # Swing high 104, bar 4, known at bar 5.
DIP = [(101, 101.5, 97, 98), (98, 100, 97.5, 99.5)]  # Swing low 97, bar 6, known at bar 7.
RISE = [(99.5, 107, 99, 106.5)]  # Bar 8 closes above 104 with a large body.


def chart(rows) -> list[Candle]:
    return [
        Candle(
            start=START + timedelta(minutes=5 * i), timeframe=Timeframe.M5,
            open=o, high=h, low=low, close=c, volume=1,
        ) for i, (o, h, low, c) in enumerate(rows)
    ]  # fmt: skip


def mirror(rows):
    return [(200 - o, 200 - low, 200 - h, 200 - c) for o, h, low, c in rows]


def at(index: int) -> datetime:
    return START + timedelta(minutes=5 * index)


def closed(index: int) -> datetime:
    return bar_close(at(index), Timeframe.M5)


def run(rows, up: bool) -> Detector:
    return detect(chart(rows if up else mirror(rows)), S)


def find(d: Detector, concept: Concept, up: bool, side: int, action="formed") -> list[Event]:
    """Events for the chart as drawn, also when it was run upside down."""
    if not up:
        concept, side = FLIP.get(concept, concept), -side
    return [e for e in d.events if (e.concept, e.side, e.action) == (concept, side, action)]


def zone(e: Event, up: bool) -> tuple[float, float]:
    return (e.low, e.high) if up else (200 - e.high, 200 - e.low)


def stop(e: Event, up: bool) -> float:
    return e.invalidation if up else 200 - e.invalidation


both = pytest.mark.parametrize("up", [True, False], ids=["as drawn", "upside down"])


@both
def test_quiet_market_has_no_events(up):
    assert run(QUIET * 5, up).events == []


@both
def test_liquidity_rests_at_a_swing_and_is_known_only_after_it(up):
    assert run([*QUIET, PEAK[0]], up).events == []
    (pool,) = find(run([*QUIET, *PEAK], up), Concept.BUY_SIDE_LIQUIDITY, up, 1)
    assert zone(pool, up) == (104, 104)
    assert (pool.origin, pool.detected_at) == (at(4), closed(5))


@both
def test_liquidity_is_taken_by_a_close_beyond_it(up):
    d = run([*QUIET, *PEAK, (101, 105, 100, 104.5)], up)
    (taken,) = find(d, Concept.BUY_SIDE_LIQUIDITY, up, 1, "invalidated")
    assert taken.detected_at == closed(6)
    assert not find(d, Concept.SWEEP, up, -1)


@both
def test_sweep_trades_beyond_liquidity_and_closes_back(up):
    rows = [*QUIET, *PEAK, (101, 105, 100, 103)]
    (sweep,) = find(run(rows, up), Concept.SWEEP, up, -1)
    assert zone(sweep, up) == (104, 105)
    assert stop(sweep, up) == 105
    d = run([*rows, (103, 106, 102, 105.5)], up)
    assert find(d, Concept.SWEEP, up, -1, "invalidated")
    # The pool was used up, so it is neither swept nor taken again.
    assert len(find(d, Concept.SWEEP, up, -1)) == 1
    assert not find(d, Concept.BUY_SIDE_LIQUIDITY, up, 1, "invalidated")


@both
def test_a_poke_within_tolerance_is_not_a_sweep(up):
    d = run([*QUIET, *PEAK, (101, 104.1, 100, 103)], up)
    assert not find(d, Concept.SWEEP, up, -1)


@both
def test_equal_highs_merge_into_one_pool(up):
    rows = [*QUIET, *PEAK, (101, 102, 100, 101), (101, 104.1, 100, 102), (102, 103, 100, 101)]
    d = run(rows, up)
    (equal,) = find(d, Concept.EQUAL_HIGHS, up, 1)
    assert zone(equal, up) == pytest.approx((104, 104.1))
    assert equal.detected_at == closed(8)
    kind = Concept.EQUAL_HIGHS if up else Concept.EQUAL_LOWS
    side = 1 if up else -1
    assert [x.event.concept for x in d.live if x.event.side == side] == [kind]


@both
def test_different_highs_are_not_equal_highs(up):
    rows = [*QUIET, *PEAK, (101, 102, 100, 101), (101, 103.4, 100, 102), (102, 103, 100, 101)]
    d = run(rows, up)
    assert not find(d, Concept.EQUAL_HIGHS, up, 1)
    assert len(find(d, Concept.BUY_SIDE_LIQUIDITY, up, 1)) == 2


@both
def test_displacement_needs_a_large_body(up):
    d = run([*QUIET, (100, 104, 99.8, 103.5)], up)
    (big,) = find(d, Concept.DISPLACEMENT, up, 1)
    assert big.detected_at == closed(4)
    assert stop(big, up) == pytest.approx(99.8)
    # Same range, small body.
    assert not find(run([*QUIET, (100, 104, 99.8, 101)], up), Concept.DISPLACEMENT, up, 1)
    # A body of 2 ATRs, but only 40% of a very wide candle.
    assert not find(run([*QUIET, (100, 108, 98, 104)], up), Concept.DISPLACEMENT, up, 1)


GAP = [*QUIET, (100, 104, 99.8, 103.5), (103.5, 105, 103, 104.5)]  # 101 to 103 is left open.


@both
def test_fair_value_gap(up):
    assert not find(run(GAP[:-1], up), Concept.FVG, up, 1)
    (gap,) = find(run(GAP, up), Concept.FVG, up, 1)
    assert zone(gap, up) == (101, 103)
    assert (gap.origin, gap.detected_at) == (at(4), closed(5))
    failed = run([*GAP, (104, 104, 100, 100.5)], up)
    assert find(failed, Concept.FVG, up, 1, "invalidated")
    assert not find(failed, Concept.MITIGATION, up, 1)


@both
def test_an_opening_gap_is_not_a_fair_value_gap(up):
    # Price jumps from 101 to 103 between candles, so no candle traded through the gap.
    rows = [*QUIET, (103.2, 104, 103, 103.8), (103.8, 105, 103.4, 104.5)]
    assert not find(run(rows, up), Concept.FVG, up, 1)


@both
def test_mitigation_is_the_first_return_and_happens_once(up):
    assert not find(run([*GAP, (104.5, 105, 102.5, 104)], up), Concept.MITIGATION, up, 1)
    rows = [*GAP, (104.5, 105, 101.9, 104), (104, 105, 101.5, 104)]  # The middle is 102.
    (back,) = find(run(rows, up), Concept.MITIGATION, up, 1)
    assert back.detected_at == closed(6)
    assert back.ref == find(run(rows, up), Concept.FVG, up, 1)[0].id
    assert stop(back, up) == 101


@both
def test_first_break_sets_direction_then_bos_and_choch(up):
    rows = [*QUIET, *PEAK, *DIP, *RISE]
    d = run(rows, up)
    assert d.structure == (1 if up else -1)
    assert not find(d, Concept.BOS, up, 1) and not find(d, Concept.CHOCH, up, 1)

    # Swing high 109 at bar 9, low 104 at bar 11, close above 109 at bar 13.
    rows += [(106.5, 109, 106, 108), (108, 108.5, 105, 105.5), (105.5, 106, 104, 105.8)]
    rows += [(105.8, 108, 105, 107.5)]
    assert not find(run([*rows, (107.5, 110, 107, 108.9)], up), Concept.BOS, up, 1)  # Wick only.
    rows += [(107.5, 110, 107, 109.5)]
    (bos,) = find(run(rows, up), Concept.BOS, up, 1)
    assert (bos.origin, bos.detected_at) == (at(9), closed(13))
    assert zone(bos, up) == (104, 109)
    assert stop(bos, up) == 104

    # A close below the swing low at 104 turns the structure and ends the BOS.
    rows += [(109.5, 109.8, 103, 103.5)]
    d = run(rows, up)
    (choch,) = find(d, Concept.CHOCH, up, -1)
    assert choch.detected_at == closed(14)
    assert stop(choch, up) == 110
    assert find(d, Concept.BOS, up, 1, "invalidated")
    assert d.structure == (-1 if up else 1)


@both
def test_order_block_is_the_last_opposite_candle_before_displacement(up):
    rows = [*QUIET, *PEAK, *DIP]
    assert not find(run(rows, up), Concept.ORDER_BLOCK, up, 1)
    d = run([*rows, *RISE], up)
    (block,) = find(d, Concept.ORDER_BLOCK, up, 1)
    assert zone(block, up) == (97, 101.5)  # Bar 6, the falling candle.
    assert (block.origin, block.detected_at) == (at(6), closed(8))
    assert stop(block, up) == 97


@both
def test_a_break_without_displacement_leaves_no_order_block(up):
    slow = [(99.5, 101.5, 99, 101), (101, 103, 100.5, 102.5), (102.5, 104.6, 102, 104.4)]
    d = run([*QUIET, *PEAK, *DIP, *slow], up)
    assert d.structure == (1 if up else -1)
    assert not find(d, Concept.ORDER_BLOCK, up, 1)


@both
def test_premium_and_discount_follow_the_current_range(up):
    rows = [*QUIET, *PEAK, *DIP, *RISE]  # Range 97 to 107, middle 102.
    d = run(rows, up)
    (premium,) = find(d, Concept.PREMIUM, up, -1)
    assert zone(premium, up) == (102, 107)
    d = run([*rows, (106.5, 106.8, 98, 99)], up)
    assert find(d, Concept.PREMIUM, up, -1, "invalidated")
    assert zone(find(d, Concept.DISCOUNT, up, 1)[0], up) == (97, 102)
    assert (d.position if up else 1 - d.position) == pytest.approx(0.2)
    # In the middle it is neither.
    d = run([*rows, (106.5, 106.8, 101, 102)], up)
    assert not find(d, Concept.DISCOUNT, up, 1)


@both
def test_inducement_is_a_small_low_taken_above_an_untouched_zone(up):
    # Order block 97 to 101.5. Bar 10 is a small low at 103.5, taken at bar 12 by 103.
    rows = [*QUIET, *PEAK, *DIP, *RISE]
    rows += [(106.5, 107.5, 105, 105.5), (105.5, 106, 103.5, 105), (105, 107, 104.5, 106)]
    d = run(rows, up)
    assert not find(d, Concept.INDUCEMENT, up, 1)
    rows += [(106, 106.5, 103, 104)]
    d = run(rows, up)
    (bait,) = find(d, Concept.INDUCEMENT, up, 1)
    assert zone(bait, up) == (103, 103.5)
    assert (bait.origin, bait.detected_at) == (at(10), closed(12))
    assert bait.ref in {x.event.id for x in d.live}


def test_old_items_are_dropped():
    s = S.model_copy(update={"max_age": 10})
    d = detect(chart([*QUIET, *PEAK, *([(101, 102, 100, 101)] * 12)]), s)
    assert d.live == []


def test_candles_must_be_in_order():
    bars = chart(QUIET)
    with pytest.raises(ValueError, match="time order"):
        detect([*bars, bars[-1]], S)
