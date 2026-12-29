"""The database must answer exactly as FakeMarket does for the same bars."""

from datetime import date, timedelta
from itertools import product

import pytest
from data_helpers import FUTURE, KEY, bar, by_bar_close, day_bars, ist

from falcon.contracts import DataStatus, MarketData, Timeframe
from falcon.core.db import Contract as ContractRow
from falcon.data.upstox import FEED, HISTORY
from falcon.testing import FakeMarket

DAYS = 12
MON = date(2026, 12, 28)


@pytest.fixture
def pair(box):
    fake = FakeMarket(days=DAYS, oi_growth=0.01)
    future = next(c for c in fake.contracts("TESTCO", fake.end.date()) if c.kind == "FUT")
    for key in (fake.stock.instrument_key, future.instrument_key):
        for tf in (Timeframe.M5, Timeframe.D1):
            bars = fake.candles(key, tf, fake.end, 10_000)
            box.store.save_candles(key, bars, HISTORY, known=by_bar_close)
    return fake, box.market, future.instrument_key


def test_follows_the_interface(box):
    assert isinstance(box.market, MarketData)


def same(ours, theirs):
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs, strict=True):
        assert (a.start, a.timeframe) == (b.start, b.timeframe)
        for name in ("open", "high", "low", "close", "volume", "oi"):
            assert getattr(a, name) == pytest.approx(getattr(b, name)), name


@pytest.mark.parametrize("tf", list(Timeframe))
def test_candles_match_fake_market(pair, tf):
    fake, market, future = pair
    keys = (fake.stock.instrument_key, future)
    for key, limit, back in product(keys, (1, 3, 40, 10_000), (0, 1, 93, 375, 24 * 60 + 7)):
        as_of = fake.end - timedelta(minutes=back)
        same(market.candles(key, tf, as_of, limit), fake.candles(key, tf, as_of, limit))


def test_quotes_and_chains_match_fake_market(box, pair):
    fake, market, future = pair
    key = fake.stock.instrument_key
    times = [fake.end - timedelta(minutes=m) for m in (45, 30, 15, 0)]
    for t in times:
        box.store.save_quotes([fake.quote(key, t), fake.quote(future, t)])
        box.store.save_chain(fake.chain("TESTCO", fake.expiry, t))
    for t in times:
        for k in (key, future):
            ours, theirs = market.quote(k, t), fake.quote(k, t)
            assert ours.model_copy(update={"provenance": theirs.provenance}) == theirs
            assert ours.provenance.status is DataStatus.VALID
            assert ours.provenance.data_ts == theirs.provenance.data_ts
        ours, theirs = (m.chain("TESTCO", fake.expiry, t) for m in (market, fake))
        assert ours.spot == theirs.spot and len(ours.legs) == len(theirs.legs)
        for a, b in zip(ours.legs, theirs.legs, strict=True):
            assert (a.contract, a.greeks, a.prev_oi) == (b.contract, b.greeks, b.prev_oi)
            assert a.quote.model_copy(update={"provenance": b.quote.provenance}) == b.quote
    history = market.chain_history("TESTCO", fake.expiry, times[2], 2)
    assert [c.provenance.data_ts for c in history] == times[1:3]
    assert all(c.provenance.status is DataStatus.VALID for c in history)


def test_an_option_quote_comes_from_its_chain(box):
    fake = FakeMarket(days=5)
    chain = fake.chain("TESTCO", fake.expiry, fake.end)
    c = chain.legs[4].contract
    origin = dict(source="t", data_ts=fake.end, received_ts=fake.end, status="VALID")
    with box.store.sessions.begin() as session:
        session.add(
            ContractRow(
                **c.model_dump(), first_seen=fake.end.date(), last_seen=fake.end.date(), **origin
            )
        )
    box.store.save_chain(chain)
    quote = box.market.quote(c.instrument_key, fake.end)
    assert quote.ltp == chain.legs[4].quote.ltp
    late = box.market.quote(c.instrument_key, fake.end + timedelta(days=5))
    assert late.provenance.status is DataStatus.STALE


def test_missing_data_is_empty_not_invented(box):
    assert box.market.candles(KEY, Timeframe.H1, box.clock(), 10) == ()
    assert box.market.candles(KEY, Timeframe.M5, box.clock(), 0) == ()
    assert box.market.quote(KEY, box.clock()) is None
    assert box.market.chain("TESTCO", date(2027, 1, 25), box.clock()) is None
    assert box.market.candle_age(KEY, Timeframe.M5, box.clock()) is DataStatus.UNKNOWN


def test_a_quote_turns_stale(box):
    fake = FakeMarket(days=5)
    key = fake.stock.instrument_key
    morning = fake.end.replace(hour=11, minute=0)
    box.store.save_quotes([fake.quote(key, morning)])

    def status(moment):
        return box.market.quote(key, moment).provenance.status

    assert status(morning + timedelta(seconds=120)) is DataStatus.VALID
    assert status(morning + timedelta(seconds=121)) is DataStatus.STALE
    box.store.save_quotes([fake.quote(key, fake.end)])
    # Thursday's close is still the newest price that evening, but not on Friday morning.
    assert status(fake.end + timedelta(hours=5)) is DataStatus.VALID
    assert status(fake.end + timedelta(hours=17, minutes=44)) is DataStatus.VALID
    assert status(fake.end + timedelta(hours=17, minutes=45)) is DataStatus.STALE


def test_a_chain_turns_stale_with_all_its_legs(box):
    fake = FakeMarket(days=5)
    morning = fake.end.replace(hour=11, minute=0)
    box.store.save_chain(fake.chain("TESTCO", fake.expiry, morning))
    late = box.market.chain("TESTCO", fake.expiry, morning + timedelta(minutes=16))
    assert late.provenance.status is DataStatus.STALE
    assert {leg.quote.provenance.status for leg in late.legs} == {DataStatus.STALE}


def test_a_snapshot_is_not_visible_before_it_arrived(box):
    fake = FakeMarket(days=5)
    quote = fake.quote(fake.stock.instrument_key, fake.end)
    late = quote.provenance.model_copy(update={"received_ts": fake.end + timedelta(seconds=9)})
    box.store.save_quotes([quote.model_copy(update={"provenance": late})])
    assert box.market.quote(quote.instrument_key, fake.end) is None
    assert box.market.quote(quote.instrument_key, fake.end + timedelta(seconds=9)) is not None


def test_a_bar_with_a_hole_is_left_out(box):
    bars = day_bars(MON)
    del bars[14]  # 10:25
    box.store.save_candles(KEY, bars, FEED)
    hours = box.market.candles(KEY, Timeframe.H1, box.clock(), 10)
    assert [c.start.hour for c in hours] == [9, 11, 12, 13, 14, 15]
    # Once history has been fetched, a missing bar means that nothing traded.
    box.store.save_candles(KEY, bars, HISTORY)
    assert len(box.market.candles(KEY, Timeframe.H1, box.clock(), 10)) == 7


def test_history_fetched_early_does_not_cover_a_later_hole(box):
    box.clock.now = ist(MON, 11, 16)
    box.store.save_candles(KEY, day_bars(MON, 0, 24), HISTORY)
    box.clock.now = ist(MON, 20)
    late = day_bars(MON, 24)
    del late[2]
    box.store.save_candles(KEY, late, FEED)
    hours = box.market.candles(KEY, Timeframe.H1, box.clock(), 10)
    assert [c.start.hour for c in hours] == [9, 10, 12, 13, 14, 15]


def test_the_august_to_december_session_ends_at_1515_for_stocks(box):
    day = date(2026, 10, 5)
    box.store.save_candles(KEY, day_bars(day, 0, 72), FEED)
    assert box.market.candles(KEY, Timeframe.H4, box.clock(), 5)[-1].start == ist(day, 13, 15)
    assert len(box.market.candles(KEY, Timeframe.H1, box.clock(), 9)) == 6


def test_futures_bars_after_1530_are_stored_but_not_shown(box):
    late = [bar(ist(MON, 15, m)) for m in (25, 30, 35, 40)]
    assert box.store.save_candles(FUTURE, late, HISTORY).new == 4
    shown = box.market.candles(FUTURE, Timeframe.M5, box.clock(), 10)
    assert [c.start.minute for c in shown] == [25]
    # The stock has no such bars.
    assert box.store.save_candles(KEY, late, HISTORY).rejected == 3


def test_a_daily_close_is_not_known_before_the_auction_ends(box):
    box.store.save_candles(KEY, [bar(ist(MON, 9, 15), timeframe=Timeframe.D1)], HISTORY)
    assert box.market.candles(KEY, Timeframe.D1, ist(MON, 15, 44), 5) == ()
    assert len(box.market.candles(KEY, Timeframe.D1, ist(MON, 15, 45), 5)) == 1
