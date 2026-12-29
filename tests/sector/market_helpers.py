"""A whole market with a known daily drift for every instrument."""

import math
from datetime import date, datetime, timedelta

import numpy as np

from falcon.contracts import Candle, Stock, Timeframe
from falcon.core.clock import IST, SESSION_OPEN, bar_close

END = date(2026, 12, 23)  # A Wednesday.
CLOSE = datetime(2026, 12, 23, 15, 30, tzinfo=IST)


def sessions(count, end=END):
    out = []
    while len(out) < count:
        if end.weekday() < 5:
            out.append(end)
        end -= timedelta(days=1)
    return out[::-1]


def path(days, drift, noise=0.006, seed=1, start=1000.0):
    moves = np.random.default_rng(seed).normal(0, noise, days)
    return start * np.exp(np.cumsum(drift + moves - moves.mean()))


class Market:
    """`closes` maps an instrument to its daily closes, the last one on END.

    Each day has a daily bar and 25 bars of 15 minutes that run straight from the previous
    close to this one. A daily bar appears at the close, as in the real data.
    """

    def __init__(self, closes, stocks):
        self.closes = closes
        self.listed = tuple(Stock(symbol=s, instrument_key=f"NSE_EQ|{s}") for s in stocks)
        self.reads = 0

    def stocks(self, on):
        return self.listed

    def contracts(self, symbol, on):
        return ()

    def quote(self, key, as_of):
        return None

    def chain(self, symbol, expiry, as_of):
        return None

    def chain_history(self, symbol, expiry, as_of, limit):
        return ()

    def candles(self, key, timeframe, as_of, limit):
        self.reads += 1
        closes = self.closes.get(key)
        if closes is None:
            return ()
        out = []
        days = sessions(len(closes))
        first = max(0, len(days) - limit - 30) if timeframe is Timeframe.D1 else -8
        for day, before, close in list(zip(days, [closes[0], *closes], closes, strict=False))[
            first:
        ]:
            opening = datetime.combine(day, SESSION_OPEN, IST)
            parts = 25 if timeframe is Timeframe.M15 else 1
            for i in range(parts):
                start = opening + timedelta(minutes=15 * i)
                if bar_close(start, timeframe) <= as_of:
                    a = float(before + (close - before) * i / parts)
                    b = float(before + (close - before) * (i + 1) / parts)
                    out.append(bar(start, timeframe, a, b))
        return tuple(out[-limit:])


def bar(start, timeframe, a, b):
    return Candle(
        start=start, timeframe=timeframe, open=a, high=max(a, b), low=min(a, b), close=b, volume=1
    )


def compound(series, day, change):
    """Adds one move on the day `day` places from the end, kept from then on."""
    out = np.array(series)
    out[day:] *= math.exp(change)
    return out
