"""Swing points, support and resistance, and reference highs and lows."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import timedelta
from typing import Literal

import numpy as np

from falcon.technical.bars import Bars


@dataclass(frozen=True)
class Pivot:
    index: int
    price: float
    kind: Literal["high", "low"]


def pivots(bars: Bars, span: int) -> list[Pivot]:
    """Swing highs and lows, each with `span` lower highs or higher lows on both sides.

    A swing is reported only once the bars to its right have closed, so it never
    disappears later. On a tie the first bar counts.
    """
    out: list[Pivot] = []
    for i in range(span, len(bars) - span):
        for kind, x, sign in (("high", bars.high, 1), ("low", bars.low, -1)):
            left, right = sign * x[i - span : i], sign * x[i + 1 : i + span + 1]
            if sign * x[i] > left.max() and sign * x[i] >= right.max():
                out.append(Pivot(i, float(x[i]), kind))
    return out


def structure(bars: Bars, span: int) -> float | None:
    """1 for higher highs and higher lows, -1 for lower ones, 0 for mixed or just broken."""
    points = pivots(bars, span)
    highs = [p.price for p in points if p.kind == "high"][-2:]
    lows = [p.price for p in points if p.kind == "low"][-2:]
    if len(highs) < 2 or len(lows) < 2:
        return None
    close = bars.close[-1]
    if highs[1] > highs[0] and lows[1] > lows[0]:
        return 1.0 if close >= lows[1] else 0.0
    if highs[1] < highs[0] and lows[1] < lows[0]:
        return -1.0 if close <= highs[1] else 0.0
    return 0.0


@dataclass(frozen=True)
class Level:
    price: float
    touches: int
    sources: tuple[str, ...]


def cluster(points: Iterable[tuple[float, str]], tolerance: float) -> list[Level]:
    """Joins swing prices that lie within `tolerance` of the group's lowest price."""
    groups: list[list[tuple[float, str]]] = []
    for point in sorted(points):
        if groups and point[0] - groups[-1][0][0] <= tolerance:
            groups[-1].append(point)
        else:
            groups.append([point])
    return [
        Level(float(np.mean([p for p, _ in g])), len(g), tuple(sorted({s for _, s in g})))
        for g in groups
    ]


def nearest(levels: Iterable[Level], price: float) -> tuple[Level | None, Level | None]:
    """The closest level below the price, and the closest above."""
    ordered = sorted(levels, key=lambda level: level.price)
    below = [level for level in ordered if level.price < price]
    above = [level for level in ordered if level.price > price]
    return (below[-1] if below else None), (above[0] if above else None)


def reference_levels(
    daily: Bars | None, intraday: Bars, opening_bars: int
) -> tuple[dict[str, float], list[str]]:
    """Previous day, previous week and opening range, for the last session in `intraday`."""
    session = intraday.last_session
    out: dict[str, float] = {}
    missing: list[str] = []

    known = intraday.sessions()
    before = [d for d in (daily.sessions() if daily else []) if d < session]
    seen_before = [d for d in known if d < session]
    if daily and before and (not seen_before or before[-1] >= seen_before[-1]):
        day = daily.between(before[-1], before[-1])
        out["previous day high"], out["previous day low"] = float(day.high[0]), float(day.low[0])
    else:
        missing.append("Previous day high and low are unknown")

    monday = session - timedelta(days=session.weekday())
    earlier = [d for d in before if d < monday]
    week: list = []
    if earlier:
        week_start = earlier[-1] - timedelta(days=earlier[-1].weekday())
        week = [d for d in earlier if d >= week_start]
        # A session seen intraday but absent from the daily bars makes the week unreliable.
        # So does a first week that the history may have cut short.
        gap = any(week_start <= d < monday and d not in week for d in known)
        if gap or week[0] == daily.sessions()[0]:
            week = []
    if week:
        part = daily.between(week[0], week[-1])
        out["previous week high"], out["previous week low"] = part.high.max(), part.low.min()
        out = {k: float(v) for k, v in out.items()}
    else:
        missing.append("Previous week high and low are unknown")

    today = intraday.between(session, session)
    minutes = [
        (s.hour * 60 + s.minute - 555) // intraday.timeframe.minutes for s in today.start
    ]  # 555 minutes is 09:15.
    if len(today) > opening_bars and minutes[:opening_bars] == list(range(opening_bars)):
        out["opening range high"] = float(today.high[:opening_bars].max())
        out["opening range low"] = float(today.low[:opening_bars].min())
    else:
        missing.append("The opening range is not complete")
    return out, missing
