"""NSE trading hours, which changed twice in 2026.

| From | F&O stocks trade until | Closing auction | Stock futures and options until |
|---|---|---|---|
| (earlier) | 15:30 | none | 15:30 |
| 3 August 2026 | 15:15 | 15:15 to 15:35 | 15:40 |
| 7 December 2026 | 15:30 | 15:30 to 15:45 | 15:45 |

Source for the current row: NSE's "Closing Auction Session" page, updated 7 December
2026. The August row comes from broker notices (Groww, Axis Direct). The Diwali session on
Sunday 8 November 2026 began at 14:20 (NSE circular 149/2026, as reported by BrokerLens and
Moneycontrol).

`falcon.core.clock` keeps one grid, 09:15 to 15:30, for every instrument. This module says
which part of that grid was really traded, and when a daily bar was final.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

from falcon.contracts import Timeframe
from falcon.core.clock import IST, SESSION_CLOSE, SESSION_OPEN, bar_close

_AUCTION_STARTS = date(2026, 8, 3)
_AUCTION_MOVES = date(2026, 12, 7)
_LATE_OPENINGS = {date(2026, 11, 8): time(14, 20)}
FIVE_MINUTES = timedelta(minutes=5)


def is_derivative(instrument_key: str) -> bool:
    return instrument_key.startswith("NSE_FO|")


def is_stock(instrument_key: str) -> bool:
    return instrument_key.startswith("NSE_EQ|")


def at(day: date, clock_time: time) -> datetime:
    return datetime.combine(day, clock_time, IST)


def last_trade_time(instrument_key: str, day: date) -> datetime:
    """When normal trading in this instrument ends on that day."""
    if day < _AUCTION_STARTS:
        return at(day, SESSION_CLOSE)
    if is_derivative(instrument_key):
        return at(day, time(15, 40) if day < _AUCTION_MOVES else time(15, 45))
    if is_stock(instrument_key) and day < _AUCTION_MOVES:
        return at(day, time(15, 15))
    return at(day, SESSION_CLOSE)


def bar_starts(instrument_key: str, day: date, timeframe: Timeframe) -> list[datetime]:
    """The bars of the 09:15 to 15:30 grid in which this instrument could trade that day."""
    opening = at(day, SESSION_OPEN)
    if timeframe is Timeframe.D1:
        return [opening]
    first = at(day, _LATE_OPENINGS.get(day, SESSION_OPEN))
    last = last_trade_time(instrument_key, day)
    grid = (opening + timedelta(minutes=m) for m in range(0, 375, timeframe.minutes))
    return [start for start in grid if start < last and bar_close(start, timeframe) > first]


def day_final_time(instrument_key: str, day: date) -> datetime:
    """When the day's closing price is known. Using a daily bar earlier would be look-ahead."""
    if day < _AUCTION_STARTS:
        return at(day, SESSION_CLOSE)
    if is_derivative(instrument_key):
        return last_trade_time(instrument_key, day)
    return at(day, time(15, 35) if day < _AUCTION_MOVES else time(15, 45))


def known_at(instrument_key: str, start: datetime, timeframe: Timeframe) -> datetime:
    """The first moment at which a bar from the exchange's history is complete."""
    local = start.astimezone(IST)
    if timeframe is Timeframe.D1:
        return day_final_time(instrument_key, local.date())
    end = local + timedelta(minutes=timeframe.minutes)
    return min(end, last_trade_time(instrument_key, local.date()))


def in_session(instrument_key: str, moment: datetime) -> bool:
    local = moment.astimezone(IST)
    opening = at(local.date(), SESSION_OPEN)
    return opening <= local < last_trade_time(instrument_key, local.date())


def after_close(instrument_key: str, moment: datetime) -> bool:
    """The closing auction and the post-close session, which ends at 16:00."""
    local = moment.astimezone(IST)
    return last_trade_time(instrument_key, local.date()) <= local < at(local.date(), time(16))


def slot(moment: datetime) -> datetime:
    """Start of the five-minute bar that contains this moment."""
    local = moment.astimezone(IST)
    opening = at(local.date(), SESSION_OPEN)
    return opening + (local - opening) // FIVE_MINUTES * FIVE_MINUTES


def market_open(moment: datetime) -> bool:
    """Weekday trading hours. Holidays are not known here, so callers must fail safe."""
    local = moment.astimezone(IST)
    return local.weekday() < 5 and in_session("NSE_FO|", local)
