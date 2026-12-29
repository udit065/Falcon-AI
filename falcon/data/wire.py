"""Reads Upstox's Market Data Feed V3 messages.

The feed uses protobuf. The few message types needed are listed here and read directly,
which avoids generated code. Fields that Upstox adds later are skipped.
Schema: MarketDataFeedV3.proto, as shipped in Upstox's own Python SDK.
"""

from __future__ import annotations

import struct
from typing import Any

# number: (name, type). A type is "double", "int", "text", a message, or [type] for a list.
LTPC = {1: ("ltp", "double"), 2: ("ltt", "int"), 3: ("ltq", "int"), 4: ("cp", "double")}
LEVEL = {1: ("bidQ", "int"), 2: ("bidP", "double"), 3: ("askQ", "int"), 4: ("askP", "double")}
GREEKS = {
    1: ("delta", "double"), 2: ("theta", "double"), 3: ("gamma", "double"),
    4: ("vega", "double"), 5: ("rho", "double"),
}  # fmt: skip
OHLC = {
    1: ("interval", "text"), 2: ("open", "double"), 3: ("high", "double"), 4: ("low", "double"),
    5: ("close", "double"), 6: ("vol", "int"), 7: ("ts", "int"),
}  # fmt: skip
MARKET = {
    1: ("ltpc", LTPC), 2: ("marketLevel", {1: ("bidAskQuote", [LEVEL])}),
    3: ("optionGreeks", GREEKS), 4: ("marketOHLC", {1: ("ohlc", [OHLC])}), 5: ("atp", "double"),
    6: ("vtt", "int"), 7: ("oi", "double"), 8: ("iv", "double"),
}  # fmt: skip
INDEX = {1: ("ltpc", LTPC), 2: ("marketOHLC", {1: ("ohlc", [OHLC])})}
FEED = {
    1: ("ltpc", LTPC),
    2: ("fullFeed", {1: ("marketFF", MARKET), 2: ("indexFF", INDEX)}),
}
RESPONSE = {
    1: ("type", "int"),
    2: ("feeds", [{1: ("key", "text"), 2: ("value", FEED)}]),
    3: ("currentTs", "int"),
}
INITIAL, LIVE, MARKET_INFO = 0, 1, 2


def _varint(data: bytes, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        if at >= len(data) or shift > 63:
            raise ValueError("Broken feed message.")
        byte = data[at]
        value |= (byte & 0x7F) << shift
        at += 1
        if byte < 0x80:
            return value & 0xFFFFFFFFFFFFFFFF, at
        shift += 7


def decode(data: bytes, schema: dict[int, tuple[str, Any]] = RESPONSE) -> dict[str, Any]:
    """Protobuf leaves out fields that are zero, so read the result with `.get(name, 0)`."""
    out: dict[str, Any] = {}
    at = 0
    while at < len(data):
        tag, at = _varint(data, at)
        number, wire = tag >> 3, tag & 7
        raw: Any
        if wire == 0:
            raw, at = _varint(data, at)
            raw = raw - (1 << 64) if raw >= 1 << 63 else raw
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
            raw, at = data[at : at + size], at + size
        elif wire == 2:
            size, at = _varint(data, at)
            raw, at = data[at : at + size], at + size
        else:
            raise ValueError("Broken feed message.")
        if at > len(data):
            raise ValueError("Feed message was cut short.")
        if number not in schema:
            continue
        name, kind = schema[number]
        many = isinstance(kind, list)
        kind = kind[0] if many else kind
        expected = 0 if kind == "int" else 1 if kind == "double" else 2
        if wire != expected:
            raise ValueError(f"Feed field {name} has an unexpected type.")
        if kind == "double":
            raw = struct.unpack("<d", raw)[0]
        elif kind == "text":
            raw = raw.decode("utf-8")
        elif kind != "int":
            raw = decode(raw, kind)
        if many:
            out.setdefault(name, []).append(raw)
        else:
            out[name] = raw
    return out
