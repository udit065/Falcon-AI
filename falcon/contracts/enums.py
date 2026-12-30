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
        return _MINUTES[self]


_MINUTES = {
    Timeframe.M5: 5, Timeframe.M15: 15, Timeframe.H1: 60, Timeframe.H4: 240, Timeframe.D1: 375,
}  # fmt: skip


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


class TrapKind(StrEnum):
    """The fourteen checks of Module 19."""

    FAKE_BREAKOUT = "fake_breakout"
    FAILED_BREAKDOWN = "failed_breakdown"
    VWAP_TRAP = "vwap_trap"
    LIQUIDITY_SWEEP = "liquidity_sweep"
    OI_DIVERGENCE = "oi_divergence"
    LOW_VOLUME_BREAKOUT = "low_volume_breakout"
    TIMEFRAME_CONFLICT = "timeframe_conflict"
    IV_SPIKE = "iv_spike"
    PREMIUM_CRUSH = "premium_crush"
    WIDE_SPREAD = "wide_spread"
    STALE_DATA = "stale_data"
    EXPIRED_SIGNAL = "expired_signal"
    DUPLICATE_SIGNAL = "duplicate_signal"
    EVENT_RISK = "event_risk"


class TrapState(StrEnum):
    CLEAR = "CLEAR"
    TRAP = "TRAP"
    UNKNOWN = "UNKNOWN"


class RiskRule(StrEnum):
    """The portfolio checks of Module 21 that a new trade must pass."""

    TRADING_ENABLED = "trading_enabled"
    DAILY_LOSS = "daily_loss"
    DRAWDOWN = "drawdown"
    OPEN_POSITIONS = "open_positions"
    RISK_REWARD = "risk_reward"
    RISK_PER_TRADE = "risk_per_trade"
    OPEN_RISK = "open_risk"
    PREMIUM_DEPLOYED = "premium_deployed"
    STOCK_EXPOSURE = "stock_exposure"
    SECTOR_EXPOSURE = "sector_exposure"
    CORRELATED_EXPOSURE = "correlated_exposure"
    STRESS_LOSS = "stress_loss"


class RiskState(StrEnum):
    PASS = "PASS"
    BREACH = "BREACH"
    UNKNOWN = "UNKNOWN"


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
