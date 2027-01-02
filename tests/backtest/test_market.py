from datetime import date, datetime, timedelta

import pytest
from backtest_helpers import ist

from falcon.backtest.config import SpreadConfig
from falcon.backtest.market import REBUILT, AssumedUniverse, GuardedMarket, LookAheadError
from falcon.backtest.market import RebuiltMarket as Rebuilt
from falcon.backtest.options import near_strikes
from falcon.contracts import Candle, DataStatus, Timeframe
from falcon.core.db import CandleRow, UniverseMember, create_all, make_engine, session_factory
from falcon.data.config import DataConfig
from falcon.data.market import DbMarketData
from falcon.data.sessions import known_at
from falcon.testing import FakeMarket

DAY = date(2026, 12, 22)
STOCK = "NSE_EQ|TESTCO"


class Late:
    """A broken source that answers from `ahead` minutes in the future."""

    def __init__(self, ahead):
        self.market, self.ahead = FakeMarket(), timedelta(minutes=ahead)

    def __getattr__(self, name):
        method = getattr(self.market, name)

        def call(*arguments):
            return method(
                *(a + self.ahead if isinstance(a, datetime) else a for a in arguments)
            )

        return call


@pytest.mark.parametrize(
    "ask",
    [
        lambda m, t: m.candles(STOCK, Timeframe.M5, t, 5),
        lambda m, t: m.quote(STOCK, t),
        lambda m, t: m.chain("TESTCO", date(2027, 1, 25), t),
        lambda m, t: m.chain_history("TESTCO", date(2027, 1, 25), t, 3),
    ],
)
def test_data_from_the_future_stops_the_backtest(ask):
    moment = ist(DAY, 11)
    ask(GuardedMarket(FakeMarket()), moment)
    with pytest.raises(LookAheadError):
        ask(GuardedMarket(Late(30)), moment)


def test_daily_close_is_known_only_after_the_auction():
    market = GuardedMarket(FakeMarket())
    before = market.candles(STOCK, Timeframe.D1, ist(DAY, 15, 35), 1)
    after = market.candles(STOCK, Timeframe.D1, ist(DAY, 15, 45), 1)
    assert [c.start.date() for c in before] != [DAY]
    assert [c.start.date() for c in after] == [DAY]


def test_a_longer_question_after_a_shorter_one():
    market = GuardedMarket(FakeMarket())
    moment = ist(DAY, 11)
    assert len(market.candles(STOCK, Timeframe.M5, moment, 2)) == 2
    longer = market.candles(STOCK, Timeframe.M5, moment, 50)
    assert len(longer) == 50
    assert tuple(market.candles(STOCK, Timeframe.M5, moment, 2)) == longer[-2:]
    assert market.candles(STOCK, Timeframe.M5, moment, 0) == ()


@pytest.fixture
def stored(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'b.sqlite'}")
    create_all(engine)
    fake = FakeMarket()
    option = next(c for c in fake.contracts("TESTCO", DAY) if c.kind == "CE")

    def add(key, start, price, volume, oi):
        end = known_at(key, start, Timeframe.M5)
        return CandleRow(
            instrument_key=key, timeframe="5m", start=start, open=price, high=price, low=price,
            close=price, volume=volume, oi=oi, source="upstox-history", data_ts=end,
            received_ts=ist(date(2026, 12, 29), 20), status="VALID",
        )  # fmt: skip

    key = option.instrument_key
    with session_factory(engine).begin() as session:
        session.add_all(
            [
                add(STOCK, ist(DAY, 10, 55), 1000, 5, None),
                add(key, ist(DAY - timedelta(days=1), 15, 40), 48, 900, 7000),
                add(key, ist(DAY, 10, 50), 50, 300, 8000),
                add(key, ist(DAY, 10, 55), 52, 200, 8100),
                add(key, ist(DAY, 11, 0), 60, 100, 8200),
            ]
        )
    base = DbMarketData(engine, DataConfig())
    yield GuardedMarket(Rebuilt(base, fake, engine, SpreadConfig(), 15)), option, fake
    engine.dispose()


def test_chain_is_rebuilt_from_candles_known_then(stored):
    market, option, _ = stored
    chain = market.chain("TESTCO", option.expiry, ist(DAY, 11))
    (leg,) = chain.legs
    assert chain.spot == 1000
    assert chain.provenance.source == REBUILT
    assert leg.quote.ltp == 52  # not 60, whose bar closes at 11:05
    assert (leg.quote.bid, leg.quote.ask) == pytest.approx((51.48, 52.52))
    assert (leg.quote.volume, leg.quote.oi, leg.prev_oi) == (500, 8100, 7000)
    assert market.quote(option.instrument_key, ist(DAY, 11)) == leg.quote


def quoted(stored, spread, moment, *more):
    """The rebuilt quote of the option, after storing more bars (start, volume) of it."""
    _, option, fake = stored
    engine = make_engine("sqlite://")
    create_all(engine)
    bars = [(ist(DAY, 10, 55), 2 * option.lot_size), *more]
    with session_factory(engine).begin() as session:
        for key, rows in ((STOCK, [(ist(DAY, 10, 55), 5)]), (option.instrument_key, bars)):
            session.add_all(
                CandleRow(
                    instrument_key=key, timeframe="5m", start=start, open=100, high=100, low=100,
                    close=100, volume=volume, oi=None, source="upstox-history",
                    data_ts=known_at(key, start, Timeframe.M5),
                    received_ts=ist(date(2026, 12, 29), 20), status="VALID",
                )
                for start, volume in rows
            )  # fmt: skip
    market = Rebuilt(DbMarketData(engine, DataConfig()), fake, engine, spread, 15)
    (leg,) = market.chain("TESTCO", option.expiry, moment).legs
    engine.dispose()
    return leg.quote


BY_LOTS = SpreadConfig(by_lots={0: 10, 5: 4, 50: 1}, opening_minutes=15, opening_times=2)


def test_an_option_that_trades_more_has_a_smaller_assumed_spread(stored):
    lot, eleven = stored[1].lot_size, ist(DAY, 11)
    assert quoted(stored, BY_LOTS, eleven).spread_pct == pytest.approx(10)
    today = (ist(DAY, 10, 50), 3 * lot)
    assert quoted(stored, BY_LOTS, eleven, today).spread_pct == pytest.approx(4)
    later = (ist(DAY, 11), 90 * lot)  # not known yet at 11:00
    assert quoted(stored, BY_LOTS, eleven, later).spread_pct == pytest.approx(10)


def test_the_session_before_counts_when_it_was_busier(stored):
    lot, eleven, before = stored[1].lot_size, ist(DAY, 11), DAY - timedelta(days=1)
    two = [(ist(before, 11), 30 * lot), (ist(before, 12), 20 * lot)]
    assert quoted(stored, BY_LOTS, eleven, *two).spread_pct == pytest.approx(1)
    older = (ist(before - timedelta(days=1), 11), 90 * lot)  # not the session before
    assert quoted(stored, BY_LOTS, eleven, older, (ist(before, 11), lot)).spread_pct == (
        pytest.approx(10)
    )


def test_the_spread_is_wider_in_the_first_minutes():
    assert (BY_LOTS.percent(0, 14), BY_LOTS.percent(0, 15)) == (20, 10)


def test_the_spread_table_must_start_at_zero():
    with pytest.raises(ValueError, match="start at 0"):
        SpreadConfig(by_lots={10: 2})


def test_old_rebuilt_prices_are_stale(stored):
    market, option, _ = stored
    chain = market.chain("TESTCO", option.expiry, ist(DAY, 12))
    assert chain.provenance.status is DataStatus.STALE


def test_nothing_is_rebuilt_without_candles(stored):
    market, option, _ = stored
    assert market.chain("TESTCO", option.expiry, ist(DAY, 10, 30)) is None
    assert market.chain("TESTCO", option.expiry, ist(date(2026, 12, 18), 11)) is None


def test_recorded_chain_wins_over_a_rebuilt_one(stored):
    _, option, fake = stored
    engine = make_engine("sqlite://")
    create_all(engine)
    market = Rebuilt(fake, fake, engine, SpreadConfig(), 15)
    assert market.chain("TESTCO", option.expiry, ist(DAY, 11)).provenance.source == "synthetic"


def test_assumed_universe_marks_the_days_it_guessed(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'u.sqlite'}")
    create_all(engine)
    with session_factory(engine).begin() as session:
        session.add(
            UniverseMember(
                trade_date=DAY, symbol="TESTCO", instrument_key=STOCK, eligible=True, reason=None,
                source="t", data_ts=ist(DAY, 6), received_ts=ist(DAY, 6), status="VALID",
            )
        )  # fmt: skip
    asked = []

    class Stored:
        def stocks(self, on):
            asked.append(on)
            return ()

        def contracts(self, symbol, on):
            asked.append(on)
            return ()

    universe = AssumedUniverse(Stored(), engine)
    early = DAY - timedelta(days=30)
    universe.stocks(early)
    universe.contracts("TESTCO", DAY + timedelta(days=1))
    assert asked == [DAY, DAY + timedelta(days=1)]
    assert universe.assumed(early) and not universe.assumed(DAY)
    engine.dispose()


def test_strikes_are_chosen_from_the_whole_range():
    def daily(day, low, high):
        return Candle(
            start=ist(day, 9, 15), timeframe=Timeframe.D1, open=low, high=high, low=low,
            close=high, volume=1,
        )  # fmt: skip

    listed = FakeMarket(price=1000).contracts("TESTCO", DAY)
    bars = [daily(DAY, 900, 950), daily(DAY + timedelta(days=1), 1000, 1100)]
    strikes = {c.strike for c in near_strikes(listed, bars, near=0)}
    assert min(strikes) <= 920 and max(strikes) >= 1080
    assert None not in strikes
    assert near_strikes(listed, []) == []
