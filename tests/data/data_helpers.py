import json
import struct
from datetime import date, datetime, timedelta

import httpx

from falcon.contracts import Candle, Timeframe
from falcon.core.clock import IST, bar_close
from falcon.data import wire

KEY = "NSE_EQ|INE000A01001"
FUTURE = "NSE_FO|5001"


class Clock:
    def __init__(self, moment):
        self.now = moment
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)


def ist(day: date, hour: int, minute: int = 0, second: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, second, tzinfo=IST)


def bar(start, price=100.0, timeframe=Timeframe.M5, volume=10.0, oi=None):
    return Candle(
        start=start, timeframe=timeframe, open=price, high=price + 1, low=price - 1, close=price,
        volume=volume, oi=oi,
    )  # fmt: skip


def day_bars(day, first=0, last=75, price=100.0):
    opening = ist(day, 9, 15)
    return [bar(opening + timedelta(minutes=5 * i), price + i * 0.1) for i in range(first, last)]


def by_bar_close(key, start, timeframe):
    """FakeMarket's rule for when a bar is known."""
    return bar_close(start, timeframe)


def transport(handler):
    """`handler(path, params)` returns data, or (status, body), or an exception to raise."""

    def respond(request: httpx.Request) -> httpx.Response:
        result = handler(request.url.path, dict(request.url.params))
        if isinstance(result, Exception):
            raise result
        if isinstance(result, httpx.Response):
            return result
        return httpx.Response(200, content=json.dumps({"status": "success", "data": result}))

    return httpx.MockTransport(respond)


def candle_rows(candles):
    """Upstox's layout: newest first."""
    return [
        [c.start.isoformat(), c.open, c.high, c.low, c.close, c.volume, c.oi or 0]
        for c in reversed(candles)
    ]


# A small protobuf writer, the mirror of falcon.data.wire.


def _varint(value: int) -> bytes:
    value &= 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    return bytes([*out, value])


def encode(values: dict, schema=wire.RESPONSE) -> bytes:
    out = b""
    for number, (name, kind) in schema.items():
        items = values.get(name)
        if items is None:
            continue
        many = isinstance(kind, list)
        for item in items if many else [items]:
            k = kind[0] if many else kind
            if k == "int":
                out += _varint(number << 3) + _varint(item)
            elif k == "double":
                out += _varint(number << 3 | 1) + struct.pack("<d", item)
            else:
                body = item.encode() if k == "text" else encode(item, k)
                out += _varint(number << 3 | 2) + _varint(len(body)) + body
    return out


def ms(moment: datetime) -> int:
    return round(moment.timestamp() * 1000)


def tick(moment, price, volume, *, key=KEY, traded=None, oi=None, minute=None, kind=wire.LIVE):
    market = {
        "ltpc": {"ltp": price, "ltt": ms(traded or moment), "ltq": 1, "cp": 99.0},
        "marketLevel": {
            "bidAskQuote": [{"bidQ": 10, "bidP": price - 0.05, "askQ": 20, "askP": price + 0.05}]
        },
        "atp": price,
        "vtt": volume,
        "oi": oi,
    }
    if minute:
        start, o, h, low, c = minute
        market["marketOHLC"] = {
            "ohlc": [
                {"interval": "1d", "open": 1.0, "high": 9e9, "low": 1.0, "close": 1.0, "ts": 1},
                {"interval": "I1", "open": o, "high": h, "low": low, "close": c, "ts": ms(start)},
            ]
        }
    return encode(
        {
            "type": kind,
            "feeds": [{"key": key, "value": {"fullFeed": {"marketFF": market}}}],
            "currentTs": ms(moment),
        }
    )
