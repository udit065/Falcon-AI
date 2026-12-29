"""Module 4. Reads the trend on five timeframes and reports where they agree and conflict."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from typing import Any

from falcon.contracts import (
    Bias,
    Component,
    DataStatus,
    Evidence,
    MarketData,
    Stock,
    Timeframe,
    Universe,
)
from falcon.core import config
from falcon.mtf.settings import Settings
from falcon.technical import indicators as ta
from falcon.technical.bars import Bars, Loaded, load, num
from falcon.technical.levels import Level, cluster, nearest, pivots, structure

D1, H4, H1, M15, M5 = (
    Timeframe.D1, Timeframe.H4, Timeframe.H1, Timeframe.M15, Timeframe.M5,
)  # fmt: skip
ORDER = (D1, H4, H1, M15, M5)
PURPOSE = {
    D1: "major trend", H4: "market structure", H1: "direction", M15: "setup", M5: "entry",
}  # fmt: skip
# Without these there is no higher timeframe view to give.
REQUIRED = (D1, H4, H1)
LIMIT = 500


def bias_of(score: float, band: float) -> Bias:
    if abs(score) < band:
        return Bias.NEUTRAL
    return Bias.BULLISH if score > 0 else Bias.BEARISH


@dataclass(frozen=True)
class Trend:
    score: float
    bias: Bias
    parts: Mapping[str, float | None]
    adx: float | None


def average_trend(close: float, averages: Sequence[float | None]) -> float:
    """1 when price and EMAs are stacked upwards, -1 when stacked downwards.

    Partial stacks count for the share of neighbouring pairs in order. The 200 EMA is left
    out while there is too little history for it.
    """
    stack = [close, *(a for a in averages if a is not None)]
    pairs = [(a > b) - (a < b) for a, b in zip(stack, stack[1:], strict=False)]
    return sum(pairs) / len(pairs)


def read_trend(bars: Bars, s: Settings) -> Trend:
    c = bars.close
    averages = [num(ta.ema(c, n)[-1]) for n in (20, 50, 200)]
    parts: dict[str, float | None] = {
        "averages": average_trend(float(c[-1]), averages),
        "structure": structure(bars, s.swing_span),
        "supertrend": num(ta.supertrend(bars.high, bars.low, c)[1][-1]),
    }
    mix = s.mix[bars.timeframe].model_dump()
    score = sum(mix[name] * (value or 0.0) for name, value in parts.items())
    strength = num(ta.adx(bars.high, bars.low, c)[0][-1])
    if strength is None or strength < s.weak_adx:
        score *= s.weak_factor
    return Trend(score, bias_of(score, s.trend_band), parts, strength)


def find_conflicts(trends: Mapping[Timeframe, Trend]) -> list[tuple[Timeframe, Timeframe]]:
    """Pairs of timeframes with opposite trends, larger timeframe first."""
    opposite = {Bias.BULLISH, Bias.BEARISH}
    known = [tf for tf in ORDER if tf in trends]
    return [
        (a, b) for a, b in combinations(known, 2) if {trends[a].bias, trends[b].bias} == opposite
    ]


def level_map(bars: Mapping[Timeframe, Bars], span: int, tolerance: float) -> list[Level]:
    """Swing levels from the three larger timeframes, merged where they coincide."""
    points = [
        (p.price, str(tf)) for tf in REQUIRED if tf in bars for p in pivots(bars[tf], span)
    ]
    return cluster(points, tolerance)


def momentum_side(bars: Bars) -> int:
    """1 or -1 when RSI and the MACD histogram agree, else 0."""
    rsi, histogram = num(ta.rsi(bars.close)[-1]), num(ta.macd(bars.close)[2][-1])
    if rsi is None or histogram is None:
        return 0
    return (rsi > 50 and histogram > 0) - (rsi < 50 and histogram < 0)


def entry_state(bias: Bias, trends: Mapping[Timeframe, Trend], bars: Mapping[Timeframe, Bars]):
    """CONFIRMED needs the 15m trend, the 5m trend and a 5m close past its 9 EMA to agree."""
    if bias is Bias.NEUTRAL:
        return "NONE"
    if M15 not in trends or M5 not in trends:
        return "UNKNOWN"
    if trends[M15].bias is not bias:
        return "NO SETUP"
    close = bars[M5].close
    ahead = close[-1] > ta.ema(close, 9)[-1]
    agrees = trends[M5].bias is bias and ahead == (bias is Bias.BULLISH)
    return "CONFIRMED" if agrees else "WAITING"


class MultiTimeframeEngine:
    name = "mtf"
    components = (Component.TREND_STRUCTURE,)

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings

    @property
    def settings(self) -> Settings:
        if self._settings is None:
            self._settings = config.load("mtf", Settings)
        return self._settings

    def _load(self, stock: Stock, as_of: datetime, data: MarketData) -> dict[Timeframe, Loaded]:
        """Finest first, so that its sessions show which day the others should reach."""
        loaded: dict[Timeframe, Loaded] = {}
        previous = None
        for tf in reversed(ORDER):
            item = loaded[tf] = load(
                data, stock.instrument_key, tf, as_of, LIMIT, min_bars=self.settings.min_bars,
                grace_minutes=self.settings.grace_minutes, previous_session=previous,
            )  # fmt: skip
            if previous is None and item.bars is not None:
                today = as_of.astimezone(item.bars.start[-1].tzinfo).date()
                previous = max((d for d in item.bars.sessions() if d < today), default=None)
        return loaded

    def evaluate(
        self, stock: Stock, as_of: datetime, data: MarketData, universe: Universe
    ) -> Sequence[Evidence]:
        s = self.settings
        loaded = self._load(stock, as_of, data)
        for tf in ORDER:
            cause = loaded[tf]
            # A short 15m or 5m history only lowers coverage. Stale or conflicting candles on
            # any timeframe mean the feed cannot be trusted, so nothing is concluded from it.
            untrusted = cause.status in (DataStatus.STALE, DataStatus.CONFLICTING)
            if untrusted or (cause.bars is None and tf in REQUIRED):
                return (
                    Evidence.unknown(
                        self.components[0], self.name, stock.symbol, as_of, cause.warnings[0],
                        cause.status,
                    ),
                )  # fmt: skip

        bars = {tf: x.bars for tf, x in loaded.items() if x.bars is not None}
        trends = {tf: read_trend(bars[tf], s) for tf in ORDER if tf in bars}
        score = sum(s.weights[tf] * trend.score for tf, trend in trends.items())
        bias = bias_of(score, s.neutral_band)
        higher_weight = s.weights[D1] + s.weights[H4]
        higher_score = sum(s.weights[tf] * trends[tf].score for tf in (D1, H4))
        higher = bias_of(higher_score / higher_weight if higher_weight else 0.0, s.trend_band)
        conflicts = find_conflicts(trends)

        warnings = [w for tf in ORDER for w in loaded[tf].warnings]
        warnings += [
            f"Conflict: {a} ({PURPOSE[a]}) is {trends[a].bias.lower()} but "
            f"{b} ({PURPOSE[b]}) is {trends[b].bias.lower()}"
            for a, b in conflicts
        ]
        warnings += [
            f"{tf} structure is unknown: too few confirmed swings"
            for tf, trend in trends.items() if trend.parts["structure"] is None
        ]  # fmt: skip
        reasons = [
            f"{tf} {PURPOSE[tf]}: {t.bias.lower()}"
            + ("" if t.adx is not None and t.adx >= s.weak_adx else ", weak trend")
            for tf, t in trends.items()
        ]

        agreeing = [tf for tf, t in trends.items() if t.bias is bias]
        opposite = {Bias.BULLISH: Bias.BEARISH, Bias.BEARISH: Bias.BULLISH}.get(bias)
        opposing = [tf for tf, t in trends.items() if t.bias is opposite]
        strength = abs(score) * (1 - sum(s.weights[tf] for tf in opposing))
        side = {Bias.BULLISH: 1, Bias.BEARISH: -1}.get(bias, 0)
        momentum = momentum_side(bars[H1])
        if side and momentum == -side:
            strength *= s.against_momentum_factor
            warnings.append("1h momentum is against the trend")

        h1 = bars[H1]
        atr = num(ta.atr(h1.high, h1.low, h1.close)[-1]) or 0.0
        finest = bars.get(M5) or bars.get(M15) or h1
        price = float(finest.close[-1])
        levels = level_map(bars, s.swing_span, s.level_tolerance_atr * atr)
        support, resistance = nearest(levels, price)
        ahead = resistance if side > 0 else support if side < 0 else None
        if ahead and abs(ahead.price - price) < s.near_level_atr * atr:
            word = "resistance" if side > 0 else "support"
            warnings.append(f"Little room: {word} at {ahead.price:.2f}")

        entry = entry_state(bias, trends, bars)
        metrics: dict[str, Any] = {
            "score": num(score),
            "higher_timeframe_bias": higher.value,
            "timeframes": {
                str(tf): {
                    "bias": t.bias.value, "score": num(t.score), "adx": t.adx,
                    **{k: num(v) for k, v in t.parts.items()},
                } for tf, t in trends.items()
            },
            "aligned": [str(tf) for tf in agreeing] if side else [],
            "alignment": num(sum(s.weights[tf] for tf in agreeing)) if side else 0.0,
            "conflicts": [[str(a), str(b)] for a, b in conflicts],
            "momentum_confirms": side != 0 and momentum == side,
            "entry": entry,
            "support": self._level(support), "resistance": self._level(resistance),
            "known_weight": num(sum(s.weights[tf] for tf in trends)),
        }  # fmt: skip
        return (
            Evidence(
                component=self.components[0], engine=self.name, symbol=stock.symbol, as_of=as_of,
                status=DataStatus.VALID, bias=bias, strength=min(1.0, strength) if side else 0.0,
                reasons=tuple(reasons), warnings=tuple(warnings),
                invalidation=self._invalidation(side, bars, s.swing_span), metrics=metrics,
                provenance=tuple(loaded[tf].provenance(as_of) for tf in ORDER if tf in bars),
            ),
        )  # fmt: skip

    @staticmethod
    def _level(level: Level | None) -> dict[str, Any] | None:
        if level is None:
            return None
        return {
            "price": num(level.price), "touches": level.touches, "timeframes": list(level.sources),
        }  # fmt: skip

    @staticmethod
    def _invalidation(side: int, bars: Mapping[Timeframe, Bars], span: int) -> tuple[str, ...]:
        if not side:
            return ()
        h1 = bars[H1]
        line, direction = ta.supertrend(h1.high, h1.low, h1.close)
        kind, word = ("low", "below") if side > 0 else ("high", "above")
        out = []
        swing = [p.price for p in pivots(bars[H4], span) if p.kind == kind][-1:]
        if swing and side * (bars[H4].close[-1] - swing[0]) > 0:
            out.append(f"4h close {word} the last swing {kind} {swing[0]:.2f}")
        if direction[-1] == side:
            out.append(f"1h close {word} Supertrend (now {line[-1]:.2f})")
        return tuple(out) or ("The combined timeframe trend turns neutral or reverses",)
