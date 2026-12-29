"""Indicator maths. Arrays in, arrays of the same length out, NaN until there is enough data.

Every value at position i uses only positions up to i, so later candles cannot change it.
Conventions follow TA-Lib: EMAs start from a simple average, and RSI, ATR and ADX use
Wilder smoothing.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def _recursive(x: Array, n: int, alpha: float) -> Array:
    """Exponential smoothing seeded with the mean of the first n defined values."""
    out = np.full(len(x), np.nan)
    defined = np.flatnonzero(~np.isnan(x))
    if len(defined) < n:
        return out
    seed_at = defined[0] + n - 1
    value = float(np.mean(x[defined[0] : seed_at + 1]))
    out[seed_at] = value
    for i in range(seed_at + 1, len(x)):
        value += alpha * (float(x[i]) - value)
        out[i] = value
    return out


def ema(x: Array, n: int) -> Array:
    return _recursive(x, n, 2 / (n + 1))


def wilder(x: Array, n: int) -> Array:
    return _recursive(x, n, 1 / n)


def _rolling(x: Array, n: int, function) -> Array:
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        out[n - 1 :] = function(np.lib.stride_tricks.sliding_window_view(x, n), axis=1)
    return out


def sma(x: Array, n: int) -> Array:
    return _rolling(x, n, np.mean)


def _divide(a: Array, b: Array, when_zero: float) -> Array:
    """a / b, with `when_zero` where b is zero. NaN stays NaN."""
    out = np.where(np.isnan(a) | np.isnan(b), np.nan, when_zero)
    return np.divide(a, b, out=out, where=(b != 0) & ~np.isnan(b))


def true_range(high: Array, low: Array, close: Array) -> Array:
    out = np.full(len(close), np.nan)
    before = close[:-1]
    out[1:] = np.maximum(high[1:], before) - np.minimum(low[1:], before)
    return out


def atr(high: Array, low: Array, close: Array, n: int = 14) -> Array:
    return wilder(true_range(high, low, close), n)


def rsi(close: Array, n: int = 14) -> Array:
    """50 when the price has not moved at all."""
    change = np.diff(close, prepend=np.nan)
    gain, loss = wilder(np.maximum(change, 0), n), wilder(np.maximum(-change, 0), n)
    return _divide(100 * gain, gain + loss, 50.0)


def macd(close: Array, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[Array, ...]:
    """MACD line, signal line, histogram."""
    line = ema(close, fast) - ema(close, slow)
    trigger = ema(line, signal)
    return line, trigger, line - trigger


def stoch_rsi(close: Array, n: int = 14, smooth: int = 3) -> tuple[Array, Array]:
    """%K and %D, 0 to 100. 50 when RSI has been flat."""
    r = rsi(close, n)
    low, high = _rolling(r, n, np.min), _rolling(r, n, np.max)
    k = sma(_divide(100 * (r - low), high - low, 50.0), smooth)
    return k, sma(k, smooth)


def roc(close: Array, n: int = 10) -> Array:
    """Percentage change over n bars."""
    out = np.full(len(close), np.nan)
    if len(close) > n:
        out[n:] = (close[n:] / close[:-n] - 1) * 100
    return out


def cci(high: Array, low: Array, close: Array, n: int = 20) -> Array:
    typical = (high + low + close) / 3
    mean = sma(typical, n)
    spread = _rolling(
        typical, n, lambda w, axis: np.mean(np.abs(w - w.mean(axis=axis, keepdims=True)), axis=axis)
    )
    return _divide(typical - mean, 0.015 * spread, 0.0)


def adx(high: Array, low: Array, close: Array, n: int = 14) -> tuple[Array, Array, Array]:
    """ADX, +DI, -DI."""
    up, down = np.diff(high, prepend=np.nan), -np.diff(low, prepend=np.nan)
    nan = np.isnan(up)
    plus = np.where(nan, np.nan, np.where((up > down) & (up > 0), up, 0.0))
    minus = np.where(nan, np.nan, np.where((down > up) & (down > 0), down, 0.0))
    tr = atr(high, low, close, n)
    plus_di = _divide(100 * wilder(plus, n), tr, 0.0)
    minus_di = _divide(100 * wilder(minus, n), tr, 0.0)
    dx = _divide(100 * np.abs(plus_di - minus_di), plus_di + minus_di, 0.0)
    return wilder(dx, n), plus_di, minus_di


def supertrend(
    high: Array, low: Array, close: Array, n: int = 10, multiplier: float = 3.0
) -> tuple[Array, Array]:
    """The line, and the direction: 1 for up, -1 for down.

    The band only moves towards the price until a close crosses it, then the side flips.
    """
    line, direction = np.full(len(close), np.nan), np.full(len(close), np.nan)
    width = multiplier * atr(high, low, close, n)
    middle = (high + low) / 2
    upper = lower = math.nan
    side = 0
    for i in np.flatnonzero(~np.isnan(width)):
        new_upper, new_lower = middle[i] + width[i], middle[i] - width[i]
        if side == 0:
            upper, lower = new_upper, new_lower
            side = 1 if close[i] >= middle[i] else -1
        else:
            if new_upper < upper or close[i - 1] > upper:
                upper = new_upper
            if new_lower > lower or close[i - 1] < lower:
                lower = new_lower
            if side == 1 and close[i] < lower:
                side = -1
            elif side == -1 and close[i] > upper:
                side = 1
        line[i], direction[i] = (lower if side == 1 else upper), side
    return line, direction


def bollinger(close: Array, n: int = 20, width: float = 2.0) -> tuple[Array, Array, Array]:
    """Lower, middle, upper."""
    middle, deviation = sma(close, n), _rolling(close, n, np.std)
    return middle - width * deviation, middle, middle + width * deviation


def historical_volatility(close: Array, n: int = 20, periods_per_year: int = 252) -> Array:
    """Annualised, as a fraction: 0.25 means 25%."""
    change = np.diff(np.log(close), prepend=np.nan)
    return _rolling(change, n, lambda w, axis: np.std(w, axis=axis, ddof=1)) * math.sqrt(
        periods_per_year
    )


def vwap(high: Array, low: Array, close: Array, volume: Array) -> Array:
    """Running VWAP from the first bar given. Pass one session at a time."""
    traded = np.cumsum(volume)
    return _divide(np.cumsum((high + low + close) / 3 * volume), traded, math.nan)
