from __future__ import annotations

from enum import StrEnum


class Timeframe(StrEnum):
    M5 = "5m"
    M15 = "15m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"

    @property
    def minutes(self) -> int:
        return {"5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 375}[self.value]


class OptionType(StrEnum):
    CE = "CE"
    PE = "PE"


class Decision(StrEnum):
    BUY_CE = "BUY CE"
    BUY_PE = "BUY PE"
    HOLD = "HOLD"
    EXIT = "EXIT"
    WATCH = "WATCH"
    NO_TRADE = "NO TRADE"


class Bias(StrEnum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    NEUTRAL = "NEUTRAL"
    UNKNOWN = "UNKNOWN"


class DataStatus(StrEnum):
    VALID = "VALID"
    STALE = "STALE"
    CONFLICTING = "CONFLICTING"
    UNKNOWN = "UNKNOWN"


class Component(StrEnum):
    """The eleven rows of the Module 20 scoring table."""

    TREND_STRUCTURE = "trend_structure"
    SMC = "smc"
    PRICE_MOMENTUM = "price_momentum"
    VOLUME_VWAP = "volume_vwap"
    FUTURES_OI = "futures_oi"
    CHAIN_GREEKS = "chain_greeks"
    REGIME = "regime"
    INSTITUTIONAL = "institutional"
    EVENTS_NEWS = "events_news"
    LIQUIDITY = "liquidity"
    AI_MODEL = "ai_model"


INITIAL_WEIGHTS: dict[Component, int] = {
    Component.TREND_STRUCTURE: 15,
    Component.SMC: 10,
    Component.PRICE_MOMENTUM: 10,
    Component.VOLUME_VWAP: 10,
    Component.FUTURES_OI: 10,
    Component.CHAIN_GREEKS: 15,
    Component.REGIME: 5,
    Component.INSTITUTIONAL: 5,
    Component.EVENTS_NEWS: 5,
    Component.LIQUIDITY: 5,
    Component.AI_MODEL: 10,
}
