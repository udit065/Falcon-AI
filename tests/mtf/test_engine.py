import json
from datetime import timedelta

import numpy as np
import pytest

from falcon.contracts import Bias, DataStatus, Timeframe
from falcon.core import config
from falcon.mtf import ENGINE
from falcon.mtf.engine import Trend, average_trend, entry_state, find_conflicts
from falcon.mtf.settings import Settings
from falcon.technical.bars import Bars
from falcon.testing import FakeMarket

MARKET = FakeMarket(days=80)
UP, DOWN, FLAT = Bias.BULLISH, Bias.BEARISH, Bias.NEUTRAL
D1, H4, H1, M15, M5 = reversed(list(Timeframe))


class Edited(FakeMarket):
    def __init__(self, edit, **kwargs):
        super().__init__(**kwargs)
        self.edit = edit

    def candles(self, key, timeframe, as_of, limit):
        return self.edit(timeframe, list(super().candles(key, timeframe, as_of, limit)))


def run(market, as_of=None):
    (evidence,) = ENGINE.evaluate(market.stock, as_of or market.end, market, market)
    return evidence


def trends(**bias):
    return {Timeframe(k[1:]): Trend(0, b, {}, 30) for k, b in bias.items()}


@pytest.mark.parametrize(("trend", "bias"), [(0.02, UP), (-0.02, DOWN)])
def test_aligned_trend(trend, bias):
    e = run(FakeMarket(days=80, trend=trend, volatility=0.08))
    # The move is so steep that 1d and 4h have no swings, which must cost strength.
    assert e.metrics["timeframes"]["1d"]["structure"] is None
    assert "1d structure is unknown: too few confirmed swings" in e.warnings
    assert e.bias is bias and 0.7 < e.strength < 0.85 and e.invalidation
    assert e.metrics["higher_timeframe_bias"] == bias.value
    assert e.metrics["aligned"] == ["1d", "4h", "1h", "15m", "5m"] and not e.metrics["conflicts"]
    json.dumps(e.metrics)


def test_conflicts_are_found_and_neutral_is_not_a_conflict():
    found = find_conflicts(trends(_1d=UP, _4h=UP, _1h=FLAT, _15m=DOWN, _5m=UP))
    assert found == [(D1, M15), (H4, M15), (M15, M5)]


def mirrored(timeframes, seed=7):
    """An uptrend in which the chosen timeframes are turned upside down."""

    def edit(tf, candles):
        if tf not in timeframes or not candles:
            return candles
        top = 2 * candles[0].open
        return [
            c.model_copy(update={"open": top**2 / 4 / c.open, "high": top**2 / 4 / c.low,
                                 "low": top**2 / 4 / c.high, "close": top**2 / 4 / c.close})
            for c in candles
        ]  # fmt: skip

    return Edited(edit, days=80, trend=0.02, volatility=0.08, seed=seed)


def test_conflicts_are_reported_and_lower_the_strength():
    calm = run(mirrored(()))
    mixed = run(mirrored((M15, M5)))
    assert mixed.bias is UP and mixed.strength < calm.strength
    assert ["1d", "15m"] in mixed.metrics["conflicts"]
    assert any(w.startswith("Conflict: 1d (major trend) is bullish") for w in mixed.warnings)
    assert mixed.metrics["entry"] == "NO SETUP"
    split = run(mirrored((D1, H4)))
    assert split.metrics["higher_timeframe_bias"] == "BEARISH"
    assert ["4h", "1h"] in split.metrics["conflicts"]


def test_one_hour_momentum_against_the_trend_is_flagged():
    e = run(mirrored((H1,), seed=0))
    assert not e.metrics["momentum_confirms"]
    assert "1h momentum is against the trend" in e.warnings


def test_entry_states():
    rising = {M5: Bars.of(M5, MARKET.candles(MARKET.stock.instrument_key, M5, MARKET.end, 60))}
    rising[M5].close[:] = np.arange(60) + 100
    good = trends(_15m=UP, _5m=UP)
    assert entry_state(UP, good, rising) == "CONFIRMED"
    assert entry_state(UP, trends(_15m=UP, _5m=FLAT), rising) == "WAITING"
    assert entry_state(DOWN, trends(_15m=DOWN, _5m=DOWN), rising) == "WAITING"
    assert entry_state(UP, trends(_15m=DOWN, _5m=UP), rising) == "NO SETUP"
    assert entry_state(UP, trends(_15m=UP), rising) == "UNKNOWN"
    assert entry_state(FLAT, good, rising) == "NONE"


def test_average_trend():
    assert average_trend(4, [3, 2, 1]) == 1
    assert average_trend(1, [2, 3, 4]) == -1
    assert average_trend(4, [3, 2, None]) == 1
    assert average_trend(2.5, [3, 2, None]) == 0


def test_levels_surround_the_price():
    e = run(MARKET)
    price = MARKET.candles(MARKET.stock.instrument_key, M5, MARKET.end, 1)[-1].close
    support, resistance = e.metrics["support"], e.metrics["resistance"]
    assert support["price"] < price < resistance["price"]
    assert set(support["timeframes"]) <= {"1d", "4h", "1h"}


def test_same_answer_when_later_candles_exist():
    for minutes in (0, 95, 24 * 60, 5 * 24 * 60 + 37):
        as_of = MARKET.end - timedelta(minutes=minutes)
        cut = Edited(lambda tf, c, t=as_of: [b for b in c if b.start < t], days=80)
        assert run(MARKET, as_of) == run(cut, as_of)


@pytest.mark.parametrize("gone", [D1, H4, H1])
def test_unknown_without_a_higher_timeframe(gone):
    e = run(Edited(lambda tf, c: [] if tf is gone else c, days=80))
    assert e.status is DataStatus.UNKNOWN and e.strength is None


def test_missing_entry_timeframe_lowers_coverage_without_rescaling():
    e = run(Edited(lambda tf, c: [] if tf is M5 else c, days=80, trend=0.02, volatility=0.08))
    assert e.status is DataStatus.VALID and e.metrics["known_weight"] == pytest.approx(0.9)
    assert e.strength <= 0.9 and e.metrics["entry"] == "UNKNOWN"


def test_a_stopped_feed_is_stale_even_while_hourly_bars_look_current():
    now = MARKET.end.replace(hour=11, minute=5)
    stop = now.replace(hour=10, minute=20)
    e = run(Edited(lambda tf, c: [b for b in c if b.start < stop], days=80), now)
    assert e.status is DataStatus.STALE


def test_conflicting_candles_give_no_opinion():
    clash = Edited(lambda tf, c: [*c, c[-1].model_copy(update={"volume": 1.0})], days=80)
    assert run(clash).status is DataStatus.CONFLICTING


def test_settings_must_cover_every_timeframe():
    good = config.load("mtf", Settings).model_dump()
    with pytest.raises(ValueError, match="all five"):
        Settings.model_validate(good | {"weights": {"1d": 1.0}})
