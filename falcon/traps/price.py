"""Traps in the stock's own price and volume. `side` is 1 for an upward move, -1 for a downward one.

Every rule reads closed candles only, so a trap is reported when it has happened, not guessed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import median

from falcon.contracts import Candle
from falcon.core.clock import IST
from falcon.traps.bars import Bars, average_true_range, day
from falcon.traps.config import TrapsConfig

MIN_SESSION = 0.9
"""Share of yesterday's candles needed to trust its high and low."""


@dataclass(frozen=True)
class Level:
    name: str
    price: float
    since: int
    """Index of the first candle that could break it."""


@dataclass(frozen=True)
class Break:
    level: Level
    start: int
    """Index of the first candle of the break."""


@dataclass(frozen=True)
class Breaks:
    """What price did at the levels on one side, inside the window."""

    failed: tuple[Level, ...]
    """Closed past the level, then closed back."""
    swept: tuple[Level, ...]
    """Only a wick went past the level, and price is still back inside."""
    held: tuple[Break, ...]
    """Closed past the level and still there."""


def levels(bars: Bars, side: int, cfg: TrapsConfig) -> list[Level]:
    """Highs for an upward move, lows for a downward one, all fixed before the window's break."""
    items = bars.items
    n = len(items)

    def edge(part: Sequence[Candle]) -> float:
        return max(c.high for c in part) if side > 0 else min(c.low for c in part)

    word = "high" if side > 0 else "low"
    recent = max(0, n - cfg.window)
    out = []
    if recent >= cfg.range_bars:
        out.append(Level(f"{cfg.range_bars}-candle {word}", edge(items[:recent][-cfg.range_bars :]),
                         recent))  # fmt: skip
    sessions = bars.sessions()
    today = n - len(bars.on(sessions[-1]))
    if len(sessions) > 1 and bars.completeness(sessions[-2]) >= MIN_SESSION:
        # The first session loaded may have been cut short by the limit; completeness covers that.
        price = edge(bars.on(sessions[-2]))
        out.append(Level(f"previous day {word}", price, max(today, recent)))
    opening = today + cfg.opening_range_bars
    if n > opening:
        out.append(Level(f"opening range {word}", edge(items[today:opening]), max(opening, recent)))
    return out


def find_breaks(bars: Bars, side: int, cfg: TrapsConfig) -> Breaks | None:
    """None when there is not enough history, or candles are missing today."""
    items = bars.items
    atr = average_true_range(items, cfg.atr_period)
    found = levels(bars, side, cfg)
    if atr is None or not found or bars.completeness(bars.sessions()[-1]) < 1:
        return None
    buffer = cfg.buffer_atr * atr
    failed, swept, held = [], [], []
    for level in found:
        past = [side * (c.close - level.price) for c in items[level.since :]]
        wicks = [
            side * ((c.high if side > 0 else c.low) - level.price) for c in items[level.since :]
        ]
        if not past:
            continue
        broke = [i for i, x in enumerate(past) if x > buffer]
        if broke and past[-1] < 0:
            failed.append(level)
        elif broke:
            # The break begins at the first clear close after the last close back inside.
            back = max((i for i, x in enumerate(past) if x < 0), default=-1)
            starts = [i for i in broke if i > back]
            if starts:
                held.append(Break(level, level.since + starts[0]))
        elif past[-1] < 0 and max(wicks) > buffer:
            swept.append(level)
    return Breaks(tuple(failed), tuple(swept), tuple(held))


def volume_ratio(bars: Bars, start: int, cfg: TrapsConfig) -> float | None:
    """Volume since the break against the usual volume of the same times of day."""
    past: dict[object, list[float]] = {}
    first_day = day(bars.items[start])
    for c in reversed(bars.items):
        if day(c) < first_day:
            seen = past.setdefault(c.start.astimezone(IST).time(), [])
            if len(seen) < cfg.volume_sessions:
                seen.append(c.volume)
    actual = usual = 0.0
    for c in bars.items[start:]:
        seen = past.get(c.start.astimezone(IST).time(), [])
        if len(seen) < cfg.min_volume_sessions:
            return None
        actual += c.volume
        usual += median(seen)
    return actual / usual if usual > 0 else None


@dataclass(frozen=True)
class Vwap:
    price: float
    crosses: int
    """Crosses inside the window."""
    lost: Mapping[int, int]
    """Side to the number of candles it was held, if it was won and then lost in the window."""


def read_vwap(bars: Bars, cfg: TrapsConfig) -> Vwap | None:
    """Session VWAP from 5-minute candles. None when it cannot be trusted."""
    session = bars.sessions()[-1]
    today = bars.on(session)
    atr = average_true_range(bars.items, cfg.atr_period)
    if (
        atr is None
        or len(today) < cfg.vwap_min_bars
        or bars.completeness(session) < cfg.vwap_completeness
    ):
        return None
    value = volume = 0.0
    state = 0
    runs: list[tuple[int, int]] = []  # side, index of its first candle
    for i, c in enumerate(today):
        value += (c.high + c.low + c.close) / 3 * c.volume
        volume += c.volume
        if volume <= 0:
            continue
        gap = c.close - value / volume
        now = state if abs(gap) <= cfg.buffer_atr * atr else 1 if gap > 0 else -1
        if now != state:
            runs.append((now, i))
            state = now
    if volume <= 0:
        return None
    oldest = len(today) - cfg.vwap_window
    crosses = sum(i >= oldest for _, i in runs[1:])
    lost = {}
    if len(runs) >= 3 and runs[-1][1] >= oldest:
        held = runs[-1][1] - runs[-2][1]
        if held <= cfg.vwap_max_hold:
            lost[runs[-2][0]] = held
    return Vwap(value / volume, crosses, lost)
