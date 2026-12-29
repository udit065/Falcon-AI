from datetime import date, datetime, timedelta

import numpy as np
import pytest

from falcon.contracts import Candle, DataStatus, Timeframe
from falcon.core.clock import IST
from falcon.technical.bars import Bars, load
from falcon.technical.levels import cluster, nearest, pivots, reference_levels, structure
from falcon.testing import FakeMarket

MARKET = FakeMarket(days=30)
KEY = MARKET.stock.instrument_key
M5, M15, H4, D1 = Timeframe.M5, Timeframe.M15, Timeframe.H4, Timeframe.D1


class Edited:
    """FakeMarket with its candle list changed on the way out."""

    def __init__(self, edit):
        self.edit = edit

    def candles(self, key, timeframe, as_of, limit):
        return self.edit(list(MARKET.candles(key, timeframe, as_of, limit)))


def at(day, hour, minute=0):
    return datetime(2026, 12, day, hour, minute, tzinfo=IST)


def bars(prices, timeframe=M15, first=date(2026, 12, 21)):
    """Bars whose high and low are 1 either side of the given closes."""
    start = datetime(first.year, first.month, first.day, 9, 15, tzinfo=IST)
    step = timedelta(days=1) if timeframe is D1 else timedelta(minutes=timeframe.minutes)
    return Bars.of(timeframe, [
        Candle(start=start + i * step, timeframe=timeframe, open=p, high=p + 1, low=p - 1,
               close=p, volume=100)
        for i, p in enumerate(prices)
    ])  # fmt: skip


def test_clean_data_is_valid():
    x = load(MARKET, KEY, M15, MARKET.end, 100)
    assert (x.status, x.quality, x.warnings, len(x.bars)) == (DataStatus.VALID, 1, (), 100)
    assert x.provenance(MARKET.end).data_ts == MARKET.end


def test_duplicates_are_dropped_and_conflicts_refused():
    same = load(Edited(lambda c: c + c[-3:]), KEY, M15, MARKET.end, 100)
    assert len(same.bars) == 100 and "3 duplicate" in same.warnings[0]
    changed = Edited(lambda c: [*c, c[-1].model_copy(update={"volume": 1.0})])
    x = load(changed, KEY, M15, MARKET.end, 100)
    assert x.bars is None and x.status is DataStatus.CONFLICTING


def test_a_bar_that_has_not_closed_is_ignored():
    class Leaky:
        def candles(self, key, timeframe, as_of, limit):
            return MARKET.candles(key, timeframe, MARKET.end, limit)

    x = load(Leaky(), KEY, M15, at(24, 12), 100)
    assert x.bars.end == at(24, 12) and "unclosed" in x.warnings[0]


@pytest.mark.parametrize(
    ("minutes_late", "status"), [(5, DataStatus.VALID), (30, DataStatus.STALE)]
)
def test_late_candles_during_the_session(minutes_late, status):
    now = at(24, 12)
    cut = now - timedelta(minutes=minutes_late)
    market = Edited(lambda c: [b for b in c if b.start + timedelta(minutes=5) <= cut])
    assert load(market, KEY, M5, now, 100).status is status


def test_weekend_is_fine_but_a_long_silence_is_not():
    # MARKET ends on Thursday 24 December.
    assert load(MARKET, KEY, M5, at(26, 11), 10).status is DataStatus.VALID
    assert load(MARKET, KEY, M5, at(25, 11), 10).status is DataStatus.STALE
    assert load(MARKET, KEY, M5, at(31, 8), 10).status is DataStatus.STALE


def test_daily_must_reach_the_previous_session():
    without_wednesday = Edited(lambda c: [b for b in c if b.start.date() != date(2026, 12, 23)])
    now = at(24, 12)
    assert load(MARKET, KEY, D1, now, 5, previous_session=date(2026, 12, 23)).bars
    x = load(without_wednesday, KEY, D1, now, 5, previous_session=date(2026, 12, 23))
    assert x.status is DataStatus.STALE
    # If intraday data shows that Wednesday was a holiday, Tuesday is up to date.
    assert load(without_wednesday, KEY, D1, now, 5, previous_session=date(2026, 12, 22)).bars


def test_gaps_lower_quality():
    x = load(Edited(lambda c: c[:-20] + c[-10:]), KEY, M15, MARKET.end, 100)
    assert x.quality == pytest.approx(65 / 75) and "10 bars missing" in x.warnings[0]


def test_empty_and_short():
    assert load(Edited(lambda c: []), KEY, M5, MARKET.end, 9).status is DataStatus.UNKNOWN
    assert load(MARKET, KEY, D1, MARKET.end, 9, min_bars=20).status is DataStatus.UNKNOWN


def test_pivots_wait_for_confirmation_and_never_change():
    prices = [10, 12, 15, 12, 10, 8, 11, 13]
    found = pivots(bars(prices), 2)
    assert [(p.index, p.price, p.kind) for p in found] == [(2, 16, "high"), (5, 7, "low")]
    assert pivots(bars(prices[:4]), 2) == []
    walk = 100 + np.cumsum(np.random.default_rng(3).normal(0, 1, 25))
    full = pivots(bars(walk), 2)
    for cut in range(5, 25):
        assert pivots(bars(walk[:cut]), 2) == [p for p in full if p.index + 2 < cut]


def test_structure():
    up = [10, 14, 10, 8, 12, 18, 14, 12, 16, 20]
    assert structure(bars([12, 11, 10, *up[1:]]), 1) == 1
    assert structure(bars([40 - x for x in [12, 11, 10, *up[1:]]]), 1) == -1
    assert structure(bars([12, 11, 10, *up[1:-1], 9]), 1) == 0
    assert structure(bars([10, 11, 12]), 1) is None


def test_cluster_and_nearest():
    levels = cluster([(100, "1h"), (100.4, "1d"), (105, "1h"), (95, "4h")], 0.5)
    assert [(x.price, x.touches) for x in levels] == [(95, 1), (100.2, 2), (105, 1)]
    below, above = nearest(levels, 101)
    assert below.sources == ("1d", "1h") and above.price == 105
    assert nearest([], 1) == (None, None)


def test_reference_levels_match_the_candles():
    now = at(24, 12)
    daily = load(MARKET, KEY, D1, now, 30).bars
    m15 = load(MARKET, KEY, M15, now, 300).bars
    found, missing = reference_levels(daily, m15, 2)
    assert missing == []
    wednesday = daily.between(date(2026, 12, 23), date(2026, 12, 23))
    week = daily.between(date(2026, 12, 14), date(2026, 12, 18))
    opening = m15.between(date(2026, 12, 24), date(2026, 12, 24)).take(slice(0, 2))
    assert found == {
        "previous day high": wednesday.high[0], "previous day low": wednesday.low[0],
        "previous week high": week.high.max(), "previous week low": week.low.min(),
        "opening range high": opening.high.max(), "opening range low": opening.low.min(),
    }  # fmt: skip


def test_reference_levels_are_left_out_when_a_day_is_missing():
    now = at(24, 12)
    m15 = load(MARKET, KEY, M15, now, 300).bars
    daily = load(MARKET, KEY, D1, now, 30).bars
    no_wednesday = daily.take([i for i, s in enumerate(daily.start) if s.day != 23])
    assert "previous day high" not in reference_levels(no_wednesday, m15, 2)[0]
    no_16th = daily.take([i for i, s in enumerate(daily.start) if s.day != 16])
    assert "previous week high" not in reference_levels(no_16th, m15, 2)[0]
    early = load(MARKET, KEY, M15, at(24, 9, 45), 300).bars
    assert "opening range high" not in reference_levels(daily, early, 2)[0]
    assert reference_levels(None, m15, 2)[1][:2] == [
        "Previous day high and low are unknown", "Previous week high and low are unknown",
    ]  # fmt: skip
