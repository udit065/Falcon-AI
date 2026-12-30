"""Which bars should exist, on days when stocks stopped trading before 15:30."""

from datetime import date, datetime, timedelta

import pytest

from falcon.contracts import Candle, DataStatus, Timeframe
from falcon.core.clock import IST, bar_close
from falcon.data.sessions import at, bar_starts, last_trade_time
from falcon.smc import candles as smc
from falcon.technical import bars as technical

STOCK, FUTURE, INDEX = "NSE_EQ|X", "NSE_FO|1", "NSE_INDEX|Nifty 50"
DIWALI = date(2026, 11, 8)  # a Sunday, from 14:20
M15, H1 = Timeframe.M15, Timeframe.H1


class Stored:
    """Every bar in which a stock could trade from July to December 2026, as Upstox has them."""

    def __init__(self, lost=()):
        self.lost = lost

    def candles(self, key, timeframe, as_of, limit):
        out = []
        day = date(2026, 7, 1)
        while day <= as_of.date():
            opening = datetime(day.year, day.month, day.day, 9, 15, tzinfo=IST)
            first = opening.replace(hour=14, minute=20) if day == DIWALI else opening
            for m in range(0, 375, timeframe.minutes):
                start = opening + timedelta(minutes=m)
                traded = bar_close(start, timeframe) > first and start < last_trade_time(key, day)
                if (day.weekday() < 5 or day == DIWALI) and traded and start not in self.lost:
                    if bar_close(start, timeframe) <= as_of:
                        out.append(Candle(start=start, timeframe=timeframe, open=1, high=1, low=1,
                                          close=1, volume=1))  # fmt: skip
            day += timedelta(days=1)
        return out[-limit:]


def load_both(data, timeframe, as_of, **more):
    return (
        technical.load(data, STOCK, timeframe, as_of, 600, **more),
        smc.load(data, STOCK, timeframe, as_of, 600, min_bars=1, grace_minutes=10, **more),
    )


def test_bars_that_can_exist():
    def last(key, day, timeframe=M15):
        return f"{bar_starts(key, day, timeframe)[-1]:%H:%M}"

    july, autumn, now = date(2026, 7, 31), date(2026, 8, 3), date(2026, 12, 7)
    assert [last(STOCK, d) for d in (july, autumn, now)] == ["15:15", "15:00", "15:15"]
    assert last(STOCK, autumn, H1) == "14:15"
    assert last(FUTURE, autumn) == last(INDEX, autumn) == last(FUTURE, now) == "15:15"
    assert [f"{s:%H:%M}" for s in bar_starts(STOCK, DIWALI, M15)] == [
        "14:15", "14:30", "14:45", "15:00",
    ]  # fmt: skip
    assert len(bar_starts(STOCK, DIWALI, Timeframe.D1)) == 1


@pytest.mark.parametrize("timeframe", [Timeframe.M5, M15, H1, Timeframe.H4, Timeframe.D1])
def test_shorter_days_are_not_missing_bars(timeframe):
    for found in load_both(Stored(), timeframe, at(date(2026, 12, 30), smc.SESSION_CLOSE)):
        assert found.status is DataStatus.VALID and found.quality == 1 and not found.warnings


def test_a_bar_that_is_really_missing_is_still_reported():
    lost = {datetime(2026, 11, 18, 14, 15, tzinfo=IST), datetime(2026, 12, 15, 15, 15, tzinfo=IST)}
    for found in load_both(Stored(lost), H1, at(date(2026, 12, 30), smc.SESSION_CLOSE)):
        assert found.quality < 1
        assert found.warnings == ("1h candles: 2 bars missing inside sessions",)


def test_the_last_bar_of_a_shorter_day_is_not_stale():
    """The next morning, and in a backtest after trading ended at 15:15."""
    morning = datetime(2026, 9, 16, 9, 40, tzinfo=IST)
    for as_of in (morning, datetime(2026, 9, 15, 15, 45, tzinfo=IST)):
        for found in load_both(Stored(), H1, as_of, previous_session=date(2026, 9, 15)):
            assert found.status is DataStatus.VALID
