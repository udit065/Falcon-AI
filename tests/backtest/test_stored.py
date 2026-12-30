"""Backtests read prices in a faster way than live runs, so both must give the same answers."""

import random
from datetime import date, timedelta

import numpy as np
import pytest
from backtest_helpers import ist

from falcon.backtest.stored import StoredList, StoredMarket
from falcon.contracts import Candle, Timeframe
from falcon.core.db import CandleRow, PastBarsRow, create_all, make_engine, session_factory
from falcon.data.config import DataConfig
from falcon.data.market import DbMarketData
from falcon.data.past import PastBars, pack
from falcon.data.sessions import known_at
from falcon.data.upstox import FEED, HISTORY

STOCK, OPTION = "NSE_EQ|INE1", "NSE_FO|1|23-11-2026"
FIRST, DAYS = date(2026, 7, 13), 45  # Trading hours change on 3 August.


def bars(key, rng):
    """Random prices with holes, whole days without trades, and trades after 15:30."""
    price = 100.0
    for n in range(DAYS):
        day = FIRST + timedelta(days=n)
        if day.weekday() > 4 or rng.random() < 0.05:
            continue
        holes = rng.choice([0, 0, 0.02, 0.3])
        for slot in range(78 if key == OPTION else 75):
            if rng.random() < holes:
                continue
            start = ist(day, 9, 15) + timedelta(minutes=5 * slot)
            opened, price = price, price * (1 + rng.gauss(0, 0.002))
            yield Candle(
                start=start, timeframe=Timeframe.M5, open=opened, high=max(opened, price) * 1.001,
                low=min(opened, price) * 0.999, close=price, volume=rng.random() * 1000,
                oi=rng.choice([None, rng.random() * 1e6]) if key == OPTION else None,
            )  # fmt: skip


def row(key, candle, rng):
    source = rng.choice([FEED, HISTORY])
    known = known_at(key, candle.start, candle.timeframe)
    late = rng.choice([1, 1, 400]) if source == HISTORY else 1
    return CandleRow(
        instrument_key=key, timeframe=candle.timeframe.value, start=candle.start,
        open=candle.open, high=candle.high, low=candle.low, close=candle.close,
        volume=candle.volume, oi=candle.oi, source=source, data_ts=known,
        received_ts=known + timedelta(minutes=late), status="VALID",
    )  # fmt: skip


@pytest.fixture(params=[1, 2])
def markets(request, tmp_path):
    rng = random.Random(request.param)
    engine = make_engine(f"sqlite:///{tmp_path / 's.sqlite'}")
    create_all(engine)
    with session_factory(engine).begin() as session:
        for key in (STOCK, OPTION):
            made = list(bars(key, rng))
            daily = [
                c.model_copy(update={"timeframe": Timeframe.D1})
                for c in made if (c.start.hour, c.start.minute) == (9, 45)
            ]  # fmt: skip
            for timeframe, all_ in ((Timeframe.M5, made), (Timeframe.D1, daily)):
                single = all_
                if key == OPTION:  # Most bars are packed; some are stored in both ways.
                    packed = [c for c in all_ if rng.random() < 0.8]
                    starts = {c.start for c in packed}
                    single = [c for c in all_ if c.start not in starts or rng.random() < 0.05]
                    single = [c.model_copy(update={"volume": c.volume + 1}) for c in single]
                    session.add(
                        PastBarsRow(
                            instrument_key=key, timeframe=timeframe.value, bars=len(packed),
                            data=pack(packed), received_ts=ist(date(2026, 9, 1), 20),
                        )
                    )  # fmt: skip
                session.add_all([row(key, c, rng) for c in single])
    config = DataConfig()
    yield (
        DbMarketData(engine, config, PastBars(engine)),
        StoredMarket(engine, config, PastBars(engine)),
        rng,
    )
    engine.dispose()


def test_the_same_bars_as_the_live_reader(markets):
    slow, fast, rng = markets
    moments = [
        ist(FIRST + timedelta(days=n), rng.randrange(8, 18), rng.randrange(60))
        for n in range(-1, DAYS + 3)
    ]
    # Mostly forward in time as in a backtest, with some steps back.
    asked = sorted(moments) + rng.sample(moments, 15)
    found = 0
    for number, moment in enumerate(asked):
        if number % 20 == 19:
            fast.forget()
        for key in (STOCK, OPTION):
            for timeframe in Timeframe:
                limit = rng.choice([0, 1, 2, 7, 30, 120, 400])
                expected = tuple(slow.candles(key, timeframe, moment, limit))
                answer = fast.candles(key, timeframe, moment, limit)
                assert answer == expected, (key, timeframe, moment, limit)
                assert [str(c.start) for c in answer] == [str(c.start) for c in expected]
                found += len(answer)
    assert found > 5_000


def test_long_runs_keep_only_what_is_asked_for(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'l.sqlite'}")
    create_all(engine)
    first = date(2024, 1, 1)
    days = [first + timedelta(days=n) for n in range(400)]
    made = [
        Candle(
            start=ist(day, 9, 15) + timedelta(minutes=5 * n), timeframe=Timeframe.M5,
            open=1, high=1, low=1, close=1, volume=1,
        )
        for day in days if day.weekday() < 5 for n in range(75)
    ]  # fmt: skip
    rng = random.Random(1)
    with session_factory(engine).begin() as session:
        session.add_all([row(STOCK, c, rng) for c in made])
    slow, fast = (kind(engine, DataConfig()) for kind in (DbMarketData, StoredMarket))
    for day in days[60:]:
        moment = ist(day, 12, 2)
        answer = fast.candles(STOCK, Timeframe.H1, moment, 30)
        if day.day == 1:
            assert answer == slow.candles(STOCK, Timeframe.H1, moment, 30)
        assert len(fast._bars[STOCK, Timeframe.M5].rows) <= 4200
    engine.dispose()


def test_known_times_match_bar_by_bar():
    from falcon.backtest.stored import known_times

    made = [c.start for key in (STOCK, OPTION) for c in bars(key, random.Random(4))]
    for key in (STOCK, OPTION):
        found = known_times(key, np.array([s.timestamp() for s in made]), Timeframe.M5)
        assert found.tolist() == [known_at(key, s, Timeframe.M5).timestamp() for s in made]


def test_the_list_of_contracts_is_remembered():
    from falcon.testing import FakeMarket

    class Counted(FakeMarket):
        asked = 0
        assumed = frozenset({"x"})

        def contracts(self, symbol, on):
            self.asked += 1
            return super().contracts(symbol, on)

    source, day = Counted(), date(2026, 12, 21)
    listed = StoredList(source)
    assert tuple(listed.contracts("TESTCO", day)) == tuple(source.contracts("TESTCO", day))
    listed.contracts("TESTCO", day)
    assert source.asked == 2
    listed.forget()
    listed.contracts("TESTCO", day)
    assert source.asked == 3
    assert listed.assumed == {"x"}
