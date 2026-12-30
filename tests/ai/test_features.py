import math
from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import pytest

from falcon.ai.config import AiConfig
from falcon.ai.dataset import build
from falcon.ai.engine import look
from falcon.ai.features import FEATURES, VOLUME_FEATURES, Bars, features
from falcon.ai.tasks import TASKS
from falcon.contracts import Timeframe
from falcon.core.clock import IST
from falcon.testing import FakeMarket

MARKET = FakeMarket(days=90, trend=0.002)
KEY = MARKET.stock.instrument_key
DAYS = sorted({c.start.date() for c in MARKET.candles(KEY, Timeframe.D1, MARKET.end, 999)})


def bars(timeframe, market=MARKET):
    return Bars.of(market.candles(KEY, timeframe, market.end, 99_999), timeframe)


DAILY, QUARTERS = bars(Timeframe.D1), bars(Timeframe.M15)


def moment(day, hour=12, minute=30):
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=IST)


def test_live_and_training_see_the_same():
    for as_of in (moment(DAYS[-5]), moment(DAYS[-1], 15, 30), moment(DAYS[-9], 10, 37)):
        live, trained = look(MARKET, KEY, as_of), features(DAILY, QUARTERS, as_of)
        np.testing.assert_array_equal(live.values, trained.values)
        assert np.isfinite(live.values).all() and live.price_at <= as_of


def test_later_prices_change_nothing():
    as_of = moment(DAYS[-5])

    def spoil(b, later):
        return replace(b, close=np.where(later, b.close * 3, b.close), high=np.where(
            later, b.high * 3, b.high), volume=np.where(later, 1.0, b.volume))  # fmt: skip

    # Also today's own daily bar, which is only complete in the evening.
    daily = spoil(DAILY, DAILY.day >= as_of.date().toordinal())
    quarters = spoil(QUARTERS, QUARTERS.closed > as_of.timestamp())
    np.testing.assert_array_equal(
        features(daily, quarters, as_of).values, features(DAILY, QUARTERS, as_of).values
    )


def test_a_few_values_by_hand():
    as_of = moment(DAYS[-5])
    seen = features(DAILY, QUARTERS, as_of)
    close = DAILY.close[:-5]
    usual = np.diff(np.log(close))[-20:].std()
    assert seen.usual == pytest.approx(usual)
    assert seen.price == MARKET.candles(KEY, Timeframe.M5, as_of, 1)[-1].close
    assert seen["ret_5"] == pytest.approx(
        math.log(seen.price / close[-5]) / usual / math.sqrt(5)
    )
    assert seen["to_high_20"] == pytest.approx(math.log(DAILY.high[-25:-5].max() / seen.price)
                                               / usual)  # fmt: skip
    assert seen["time_of_day"] == pytest.approx(195 / 375)


def test_missing_data_gives_nothing():
    as_of = moment(DAYS[-5])
    assert features(DAILY.part(40, 90), QUARTERS, as_of) is None  # too short a history
    assert features(DAILY.part(0, 75), QUARTERS, as_of) is None  # days missing before today
    assert features(DAILY, QUARTERS.part(0, 500), as_of) is None  # nothing from today
    assert look(FakeMarket(days=90, missing=frozenset({"candles"})), KEY, as_of) is None
    split = replace(DAILY, close=np.where(np.arange(90) < 70, DAILY.close * 2, DAILY.close))
    assert features(split, QUARTERS, as_of) is None


def test_a_crash_during_the_session_is_kept():
    before = np.arange(90) < 70
    changes = {k: np.where(before, getattr(DAILY, k) * 2, getattr(DAILY, k))
               for k in ("open", "high", "low", "close")}  # fmt: skip
    as_of = moment(DAYS[-5])
    assert features(replace(DAILY, **changes), QUARTERS, as_of) is None
    changes["open"][70] = changes["high"][70] = changes["close"][69]
    assert features(replace(DAILY, **changes), QUARTERS, as_of) is not None


def test_an_index_has_no_volume_features():
    quarters = replace(QUARTERS, volume=np.zeros(len(QUARTERS)))
    seen = features(DAILY, quarters, moment(DAYS[-5]))
    missing = {n for n, v in zip(FEATURES, seen.values, strict=True) if math.isnan(v)}
    assert missing == set(VOLUME_FEATURES)
    assert not missing & set(TASKS["regime"].features)


def test_labels_by_hand():
    seen = features(DAILY, QUARTERS, moment(DAYS[-5]))
    usual = math.exp(seen.usual)

    def path(*moves):
        return seen.price * np.array([usual**m for m in moves])

    direction, breakout = TASKS["direction"], TASKS["breakout"]
    assert [direction.label(seen, path(0, 0, m)) for m in (-2, 0.1, 2)] == [0, 1, 2]
    over, under = seen.high_20 * 1.01, seen.low_20 * 0.99
    assert breakout.label(seen, np.array([over, under, under])) == 2  # the first side counts
    assert breakout.label(seen, np.array([seen.price] * 3)) == 1
    up = math.copysign(1, seen["ret_5"])
    assert TASKS["momentum"].label(seen, path(up)) == 1
    assert TASKS["momentum"].label(seen, path(-up)) == 0
    back = -math.copysign(1, seen["ret_20"])
    assert TASKS["reversal"].label(seen, path(0, 0, 0, 0, 3 * back)) == 1
    volatility = TASKS["volatility"]
    assert volatility.label(seen, path(0, 0, 0, 0, 0)) == 0
    assert volatility.label(seen, path(3, 0, 3, 0, 3)) == 2


def test_samples_know_when_their_answer_was_known():
    cfg = AiConfig()
    tasks = [TASKS["direction"], TASKS["trend"]]
    found = build(MARKET, {KEY: DAYS}, MARKET.end, cfg, tasks)
    direction, trend = found["direction"], found["trend"]
    place = {d.toordinal(): i for i, d in enumerate(DAYS)}
    for data, horizon in ((direction, 3), (trend, 10)):
        assert all(place[e] - place[d] == horizon
                   for d, e in zip(data.day, data.end, strict=True))  # fmt: skip
        assert data.end.max() == DAYS[-1].toordinal()
    assert len(direction) == (90 - 61 - 3) * 3
    # The days the stock was not listed are left out.
    assert set(build(MARKET, {KEY: DAYS[-6:]}, MARKET.end, cfg, tasks)["direction"].day) == {
        d.toordinal() for d in DAYS[-6:-3]
    }
    # Nothing after the end is read.
    early = moment(DAYS[-10], 23, 0)
    assert build(MARKET, {KEY: DAYS}, early, cfg, tasks)["direction"].end.max() <= DAYS[
        -10].toordinal()  # fmt: skip
    assert timedelta(0) < MARKET.end - early
