from datetime import date, timedelta

import pytest
from data_helpers import FUTURE, KEY, bar, day_bars, ist

from falcon.contracts import DataStatus, Timeframe
from falcon.data.quality import freshness
from falcon.data.sessions import day_final_time, last_trade_time
from falcon.data.upstox import FEED, HISTORY
from falcon.testing import FakeMarket

MON = date(2026, 12, 28)


def closes(box):
    return [c.close for c in box.market.candles(KEY, Timeframe.M5, box.clock(), 1000)]


def test_saving_twice_changes_nothing(box):
    bars = day_bars(MON)
    assert box.store.save_candles(KEY, bars, HISTORY).new == 75
    again = box.store.save_candles(KEY, bars, HISTORY)
    assert (again.new, again.changed, again.duplicate) == (0, 0, 75)
    assert len(closes(box)) == 75


def test_duplicates_inside_one_batch_are_dropped(box):
    one = bar(ist(MON, 10))
    saved = box.store.save_candles(KEY, [one, one], HISTORY)
    assert (saved.new, saved.duplicate) == (1, 1)
    assert box.issues() == {"DUPLICATE": 1}


def test_history_replaces_live_bars_and_a_difference_is_flagged(box):
    box.store.save_candles(KEY, [bar(ist(MON, 10), 100), bar(ist(MON, 10, 5), 100)], FEED)
    better = [bar(ist(MON, 10), 100.01), bar(ist(MON, 10, 5), 103)]
    assert box.store.save_candles(KEY, better, HISTORY).changed == 2
    assert closes(box) == [100.01, 103]
    assert box.issues() == {"CONFLICT": 1}


def test_live_bars_never_replace_history(box):
    box.store.save_candles(KEY, [bar(ist(MON, 10), 100)], HISTORY)
    box.store.save_candles(KEY, [bar(ist(MON, 10), 150)], FEED)
    assert closes(box) == [100]


def test_a_correction_by_the_exchange_is_kept_and_logged(box):
    box.store.save_candles(KEY, [bar(ist(MON, 10), 100)], HISTORY)
    assert box.store.save_candles(KEY, [bar(ist(MON, 10), 101)], HISTORY).changed == 1
    assert closes(box) == [101] and box.issues() == {"REVISED": 1}


@pytest.mark.parametrize(
    ("start", "issue"),
    [
        (ist(MON, 9, 0), "OUTSIDE_SESSION"),
        (ist(MON, 16, 0), "OUTSIDE_SESSION"),
        (ist(MON, 10, 2), "INVALID"),
    ],
)
def test_bars_at_impossible_times_are_refused(box, start, issue):
    assert box.store.save_candles(KEY, [bar(start)], HISTORY).rejected == 1
    assert box.issues() == {issue: 1} and closes(box) == []


def test_a_bar_still_forming_is_not_saved(box):
    box.clock.now = ist(MON, 10, 4, 59)
    assert box.store.save_candles(KEY, [bar(ist(MON, 10))], HISTORY).skipped == 1
    box.clock.now = ist(MON, 10, 5)
    assert box.store.save_candles(KEY, [bar(ist(MON, 10))], HISTORY).new == 1


def test_closing_auction_bars_are_skipped_without_an_error(box):
    auction = [bar(ist(MON, 15, m)) for m in (25, 30, 40)]
    saved = box.store.save_candles(KEY, auction, HISTORY)
    assert (saved.new, saved.skipped, saved.rejected) == (1, 2, 0)
    assert box.issues() == {}


def test_quote_checks(box):
    fake = FakeMarket(days=5)
    good = fake.quote(fake.stock.instrument_key, fake.end)
    ahead = good.provenance.model_copy(update={"data_ts": fake.end + timedelta(seconds=6)})
    assert box.store.save_quotes([good.model_copy(update={"provenance": ahead})]).rejected == 1
    assert box.store.save_quotes([good, good]).new == 1
    assert box.store.save_quotes([good]).duplicate == 1
    odd = good.model_copy(update={"instrument_key": KEY, "ask": good.bid - 1})
    box.store.save_quotes([odd])
    assert box.market.quote(KEY, fake.end).provenance.status is DataStatus.CONFLICTING
    assert box.issues() == {"FUTURE_TIME": 1, "CONFLICT": 1}


def test_a_chain_is_saved_once(box):
    fake = FakeMarket(days=5)
    chain = fake.chain("TESTCO", fake.expiry, fake.end)
    assert box.store.save_chain(chain).new == 1
    assert box.store.save_chain(chain).duplicate == 1


def test_trading_hours_follow_the_2026_changes():
    old, autumn, current = date(2026, 7, 31), date(2026, 8, 3), date(2026, 12, 7)

    def hours(day):
        times = (
            last_trade_time(KEY, day), last_trade_time(FUTURE, day), day_final_time(KEY, day),
        )  # fmt: skip
        return [f"{t:%H:%M}" for t in times]

    assert hours(old) == ["15:30", "15:30", "15:30"]
    assert hours(autumn) == ["15:15", "15:40", "15:35"]
    assert hours(current) == ["15:30", "15:45", "15:45"]


def test_freshness_over_a_weekend():
    friday = date(2026, 12, 25)
    close = ist(friday, 15, 30)
    assert freshness(KEY, close, ist(friday + timedelta(days=2), 12), 120) is DataStatus.VALID
    assert freshness(KEY, close, ist(MON, 9, 15), 120) is DataStatus.STALE
