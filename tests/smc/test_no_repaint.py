"""The acceptance test of piece D: later candles never change what was reported earlier."""

from __future__ import annotations

from collections import Counter

import pytest

from falcon.contracts import Timeframe
from falcon.core import config
from falcon.core.clock import bar_close
from falcon.smc.detector import Concept, Detector, detect
from falcon.smc.settings import Settings
from falcon.smc.validation import measure
from falcon.testing.market import FakeMarket

S = config.load("smc", Settings)


def history(seed: int, timeframe: Timeframe = Timeframe.M15, limit: int = 1200, **options):
    market = FakeMarket(seed=seed, **options)
    return market.candles(market.stock.instrument_key, timeframe, market.end, limit)


@pytest.mark.parametrize("seed", range(3))
def test_every_shorter_history_gives_the_same_events(seed):
    candles = history(seed, limit=400)
    full = detect(candles, S).events
    for n in range(1, len(candles) + 1, 7):
        now = bar_close(candles[n - 1].start, candles[n - 1].timeframe)
        assert detect(candles[:n], S).events == [e for e in full if e.detected_at <= now]


def test_each_event_is_dated_at_the_candle_that_revealed_it():
    detector = Detector(S)
    for candle in history(1):
        seen = len(detector.events)
        detector.step(candle)
        now = bar_close(candle.start, candle.timeframe)
        assert all(e.detected_at == now and e.origin < now for e in detector.events[seen:])


@pytest.mark.parametrize("seed", range(6))
def test_a_sliding_window_reports_the_same_recent_events(seed):
    """A live run reads only the last `history` candles. Where they start must not matter."""
    candles = history(seed)
    full = detect(candles, S).events
    for end in range(S.history + 50, len(candles), 90):
        window = candles[end - S.history : end]
        since, now = candles[end - S.max_age].start, bar_close(window[-1].start, Timeframe.M15)
        recent = [e for e in detect(window, S).events if e.detected_at > since]
        assert recent == [e for e in full if since < e.detected_at <= now]


def test_all_concepts_occur_on_both_sides():
    found = Counter()
    for seed in range(4):
        found.update((e.concept, e.side) for e in detect(history(seed), S).events)
    assert {concept for concept, _ in found} == set(Concept)
    for concept in (Concept.BOS, Concept.CHOCH, Concept.ORDER_BLOCK, Concept.FVG, Concept.SWEEP):
        assert found[concept, 1] and found[concept, -1]


def test_a_random_walk_shows_no_edge():
    """If a rule peeked at the future, it would beat the baseline where nothing can."""
    decided, excess = Counter(), Counter()
    for seed in range(12):
        for o in measure(history(seed, Timeframe.M5, 4000), S):
            if o.decided:
                decided[o.concept] += o.decided
                excess[o.concept] += o.hits - o.baseline * o.decided
    for concept in Concept:
        n = decided[concept]
        assert n > 200, concept
        # Four standard errors, doubled in variance because events overlap.
        assert abs(excess[concept] / n) < 4 * (0.25 * 2 / n) ** 0.5, concept
