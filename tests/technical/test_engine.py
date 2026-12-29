import json
from datetime import timedelta

import numpy as np
import pytest

from falcon.contracts import Bias, Component, DataStatus, Timeframe
from falcon.core import config
from falcon.technical import ENGINE
from falcon.technical.bars import Bars
from falcon.technical.engine import (
    exhaustion,
    find_breakouts,
    momentum_vote,
    rejection_vote,
    volume_votes,
    vwap_vote,
)
from falcon.technical.settings import Settings
from falcon.technical.validation import validate_votes
from falcon.testing import FakeMarket

S = config.load("technical", Settings)
MARKET = FakeMarket(days=60)


class Edited(FakeMarket):
    def __init__(self, edit, **kwargs):
        super().__init__(**kwargs)
        self.edit = edit

    def candles(self, key, timeframe, as_of, limit):
        return self.edit(timeframe, list(super().candles(key, timeframe, as_of, limit)))


def run(market, as_of=None):
    result = ENGINE.evaluate(market.stock, as_of or market.end, market, market)
    return {e.component: e for e in result}


def m15(closes, volumes=None, o=None, h=None, low=None):
    """Bars on the last session of MARKET, with the given closes."""
    source = MARKET.candles(MARKET.stock.instrument_key, Timeframe.M15, MARKET.end, 25)
    b = Bars.of(Timeframe.M15, source[: len(closes)])
    c = np.array(closes, dtype=float)
    v = np.array(volumes or [100] * len(c), dtype=float)
    pick = lambda x, default: default if x is None else np.array(x, dtype=float)  # noqa: E731
    return Bars(b.timeframe, b.start, pick(o, c), pick(h, c + 1), pick(low, c - 1), c, v)


@pytest.mark.parametrize(("trend", "bias"), [(0.02, Bias.BULLISH), (-0.02, Bias.BEARISH)])
def test_strong_trends(trend, bias):
    out = run(FakeMarket(days=60, trend=trend, volatility=0.1))
    for e in out.values():
        assert e.status is DataStatus.VALID and e.bias is bias and 0 < e.strength <= 1
        assert e.reasons and e.invalidation
        json.dumps(e.metrics)


def test_all_module_3_indicators_are_reported():
    metrics = run(FakeMarket(days=260))[Component.PRICE_MOMENTUM].metrics
    assert set(metrics["indicators"]) == {"15m", "1h", "1d"}
    assert all(v is not None for v in metrics["indicators"]["1d"].values())
    assert metrics["volatility"]["historical_20d"] == pytest.approx(0.25, abs=0.12)
    assert metrics["volatility"]["india_vix"] is None


def test_same_answer_when_later_candles_exist():
    for minutes in (0, 95, 24 * 60, 5 * 24 * 60 + 37):
        as_of = MARKET.end - timedelta(minutes=minutes)
        cut = Edited(lambda tf, c, t=as_of: [b for b in c if b.start < t], days=60)
        assert run(MARKET, as_of) == run(cut, as_of)


def test_stale_and_conflicting_data_give_no_opinion():
    end = MARKET.end - timedelta(hours=3)
    old = Edited(lambda tf, c: [b for b in c if b.start < end], days=60)
    clash = Edited(lambda tf, c: [*c, c[-1].model_copy(update={"volume": 1.0})], days=60)
    for market, status in ((old, DataStatus.STALE), (clash, DataStatus.CONFLICTING)):
        for e in run(market).values():
            assert e.status is status and e.strength is None and e.warnings


def test_duplicates_do_not_change_the_answer():
    double = Edited(lambda tf, c: c + c[-5:], days=60)
    for component, e in run(double).items():
        clean = run(MARKET)[component]
        assert (e.bias, e.strength) == (clean.bias, clean.strength)
        assert any("duplicate" in w for w in e.warnings)


def test_one_missing_timeframe_only_affects_what_needs_it():
    def without(*gone):
        return run(Edited(lambda tf, c: [] if tf in gone else c, days=60))

    no_m5 = without(Timeframe.M5)
    assert no_m5[Component.PRICE_MOMENTUM].status is DataStatus.VALID
    assert no_m5[Component.VOLUME_VWAP].status is DataStatus.UNKNOWN
    no_h1 = without(Timeframe.H1)
    assert no_h1[Component.PRICE_MOMENTUM].status is DataStatus.UNKNOWN
    assert no_h1[Component.VOLUME_VWAP].status is DataStatus.VALID
    no_daily = without(Timeframe.D1)[Component.PRICE_MOMENTUM]
    assert no_daily.status is DataStatus.VALID
    assert "Previous day high and low are unknown" in no_daily.warnings


def test_no_volume_and_no_movement_are_unknown():
    silent = Edited(lambda tf, c: [b.model_copy(update={"volume": 0}) for b in c], days=60)
    assert run(silent)[Component.VOLUME_VWAP].status is DataStatus.UNKNOWN
    level = {k: 100.0 for k in ("open", "high", "low", "close")}
    flat = Edited(lambda tf, c: [b.model_copy(update=level) for b in c], days=60)
    assert all(e.status is DataStatus.UNKNOWN for e in run(flat).values())


def test_related_oscillators_share_one_vote():
    base = {"rsi": 90, "macd_histogram": 9.0, "roc": 9.0, "cci": 300, "atr": 1.0, "close": 100.0}
    assert momentum_vote(base, Timeframe.H1, S).value == 1
    # One indicator out of step cannot swing the vote.
    assert momentum_vote({**base, "cci": -300}, Timeframe.H1, S).value == 1
    assert momentum_vote({**base, "rsi": None}, Timeframe.H1, S).value is None


def test_breakout_held_failed_and_old():
    levels = {"previous day high": 105.0}
    held = find_breakouts(m15([100, 101, 104, 106, 107]), levels, 0.2, 4)
    assert held.up == levels and held.bars_ago == 1 and not held.failed
    failed = find_breakouts(m15([100, 101, 106, 104, 103]), levels, 0.2, 4)
    assert not failed.up and failed.failed == ["Breakout above previous day high 105.00 failed"]
    old = find_breakouts(m15([100, 106, 107, 107, 107, 107, 107]), levels, 0.2, 4)
    assert not old.up and not old.failed
    down = find_breakouts(m15([110, 110, 104]), {"support": 105.0}, 0.2, 4)
    assert down.down == {"support": 105.0} and down.bars_ago == 0


def test_rejection_needs_a_level_and_a_long_wick():
    hammer = m15([100, 109], o=[100, 108], h=[101, 110], low=[99, 100])
    assert rejection_vote(hammer, {"support": 100.2}, 4, S).value == 1
    assert rejection_vote(hammer, {"support": 95}, 4, S).value == 0
    star = m15([100, 101], o=[100, 102], h=[101, 110], low=[99, 100])
    assert rejection_vote(star, {"resistance": 109.8}, 4, S).value == -1


def test_exhaustion_is_symmetric():
    assert exhaustion({"rsi": 80, "ema20": 100, "close": 103, "atr": 1}, S) == 1
    assert exhaustion({"rsi": 20, "ema20": 100, "close": 97, "atr": 1}, S) == -1
    assert exhaustion({"rsi": 80, "ema20": 100, "close": 101, "atr": 1}, S) == 0


def test_vwap_needs_a_complete_session():
    source = MARKET.candles(MARKET.stock.instrument_key, Timeframe.M5, MARKET.end, 75)
    full = Bars.of(Timeframe.M5, source)
    typical = (full.high + full.low + full.close) / 3
    vote = vwap_vote(full, 5.0, 0.9)
    expected = (typical * full.volume).sum() / full.volume.sum()
    assert vote.metrics["vwap"] == pytest.approx(expected, abs=1e-3)
    assert vwap_vote(full.take(slice(20, None)), 5.0, 0.9).value is None


def test_volume_is_compared_with_the_same_time_of_day():
    bars = Bars.of(
        Timeframe.M15, MARKET.candles(MARKET.stock.instrument_key, Timeframe.M15, MARKET.end, 600)
    )
    slot = np.array([(s.hour * 60 + s.minute - 555) // 15 for s in bars.start])
    # Every day has the same U shape, so nothing is unusual even though slots differ widely.
    shape = 100.0 + (slot - 12) ** 2
    today = np.array([s.date() == bars.last_session for s in bars.start])

    def with_volume(v):
        return Bars(bars.timeframe, bars.start, bars.open, bars.high, bars.low, bars.close, v)

    level = {"resistance": float(bars.close[-1]) - 0.01}
    found = find_breakouts(bars, level, 0, 4)
    normal, _ = volume_votes(with_volume(shape), found, S)
    assert normal.metrics["relative_volume"] == 1 and normal.value == 0
    busy, _ = volume_votes(with_volume(np.where(today, 2 * shape, shape)), found, S)
    assert busy.metrics["relative_volume"] == 2 and abs(busy.value) == 1
    few, _ = volume_votes(with_volume(shape).take(slice(-100, None)), found, S)
    assert few.value is None


def test_breakout_volume():
    base = MARKET.candles(MARKET.stock.instrument_key, Timeframe.M15, MARKET.end, 600)
    b = Bars.of(Timeframe.M15, base)
    close, volume = np.full(len(b), 100.0), np.full(len(b), 100.0)
    close[-1] = 102
    for burst, value in ((300, 1), (110, 0)):
        volume[-1] = burst
        bars = Bars(b.timeframe, b.start, close, close, close, close, volume.copy())
        found = find_breakouts(bars, {"resistance": 101.0}, 0.1, 4)
        vote = volume_votes(bars, found, S)[1]
        assert vote.value == value
        assert vote.warnings == ([] if value else ["Low-volume breakout: 1.1 times normal volume"])


def test_neutral_adds_nothing_to_a_score():
    seen = 0
    for seed in range(12):
        for e in run(FakeMarket(days=40, seed=seed)).values():
            if e.bias is Bias.NEUTRAL:
                seen += 1
                assert e.strength == 0 and not e.invalidation
    assert seen


def test_validation_measures_each_vote_on_its_own():
    market = FakeMarket(days=60)
    times = [market.end - timedelta(days=k, hours=2) for k in range(25, 0, -1)]
    result = validate_votes(ENGINE, market.stock, market, market, times, timedelta(hours=1))
    assert {r.vote for r in result} == set(S.price_weights) | set(S.volume_weights)
    momentum = next(r for r in result if r.vote == "momentum")
    assert 5 < momentum.samples <= 25 and 0 <= momentum.hit_rate <= 1
    with pytest.raises(ValueError, match="horizon apart"):
        validate_votes(ENGINE, market.stock, market, market, times, timedelta(days=2))


def test_bad_weights_are_refused():
    bad = S.model_dump() | {"price_weights": {"momentum": 1, "breakout": 1, "rejection": 0}}
    with pytest.raises(ValueError, match="add up to 1"):
        Settings.model_validate(bad)
