"""Module 3. Turns indicators into evidence for PRICE_MOMENTUM and VOLUME_VWAP.

Related indicators share one vote from -1 (bearish) to 1 (bullish), and the votes are
weighted. A vote without data adds 0 and the weights are not rescaled. Trend indicators
are reported in the metrics but not scored here: `falcon.mtf` scores trend, and counting
it twice would inflate the total.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from statistics import median
from typing import Any

import numpy as np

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
from falcon.technical import indicators as ta
from falcon.technical.bars import Bars, Loaded, clip, load, num
from falcon.technical.levels import cluster, nearest, pivots, reference_levels
from falcon.technical.settings import Settings

VIX_KEY = "NSE_INDEX|India VIX"
LIMITS = {Timeframe.M5: 150, Timeframe.M15: 600, Timeframe.H1: 500, Timeframe.D1: 500}


@dataclass
class Vote:
    value: float | None
    reason: str
    warnings: list[str] = field(default_factory=list)
    invalidation: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def snapshot(bars: Bars) -> dict[str, float | None]:
    """The latest value of every indicator that needs only one timeframe."""
    h, low, c = bars.high, bars.low, bars.close
    line, trigger, histogram = ta.macd(c)
    k, d = ta.stoch_rsi(c)
    adx, plus, minus = ta.adx(h, low, c)
    trend_line, trend = ta.supertrend(h, low, c)
    lower, middle, upper = ta.bollinger(c)
    values = {
        "close": c, "ema9": ta.ema(c, 9), "ema20": ta.ema(c, 20), "ema50": ta.ema(c, 50),
        "ema200": ta.ema(c, 200), "supertrend": trend_line, "supertrend_direction": trend,
        "adx": adx, "plus_di": plus, "minus_di": minus, "rsi": ta.rsi(c), "macd": line,
        "macd_signal": trigger, "macd_histogram": histogram, "stoch_rsi_k": k, "stoch_rsi_d": d,
        "roc": ta.roc(c), "cci": ta.cci(h, low, c), "atr": ta.atr(h, low, c),
        "bollinger_lower": lower, "bollinger_middle": middle, "bollinger_upper": upper,
    }  # fmt: skip
    return {name: num(x[-1]) for name, x in values.items()}


def momentum_vote(
    s: Mapping[str, float | None], timeframe: Timeframe, limits: Settings
) -> Vote:
    """The median of RSI, MACD, ROC and CCI, each scaled to -1..1, as a single vote."""
    needed = [s[name] for name in ("rsi", "macd_histogram", "roc", "cci", "atr")]
    if any(x is None for x in needed) or not s["atr"]:
        return Vote(None, "", [f"Not enough {timeframe} history for momentum"])
    parts = {
        "rsi": clip((s["rsi"] - 50) / limits.rsi_scale),
        "macd": clip(s["macd_histogram"] / (limits.macd_scale_atr * s["atr"])),
        # A 10-bar move is compared with the usual size of a 10-bar random walk.
        "roc": clip(s["roc"] / 100 * s["close"] / (s["atr"] * 10**0.5)),
        "cci": clip(s["cci"] / limits.cci_scale),
    }
    value = median(parts.values())
    word = "below" if value > 0 else "above"
    return Vote(
        value,
        f"{timeframe} momentum: RSI {s['rsi']:.0f}, MACD histogram {s['macd_histogram']:+.2f}, "
        f"10-bar change {s['roc']:+.1f}%",
        invalidation=[f"{timeframe} RSI {word} 50"] if value * (s["rsi"] - 50) > 0 else [],
        metrics={"momentum_parts": {k: num(v) for k, v in parts.items()}},
    )


@dataclass(frozen=True)
class Breakouts:
    up: dict[str, float]
    down: dict[str, float]
    failed: list[str]
    bars_ago: int | None


def find_breakouts(
    bars: Bars, levels: Mapping[str, float], buffer: float, window: int
) -> Breakouts:
    """Levels crossed by a close within the last `window` bars and still held.

    A level that was crossed and given back inside the window counts as failed.
    """
    closes = bars.close[-(window + 1) :]
    # The opening range did not exist yesterday, so yesterday's closes cannot cross it.
    today = [s.date() == bars.last_session for s in bars.start[-(window + 1) :]]
    up: dict[str, float] = {}
    down: dict[str, float] = {}
    failed: list[str] = []
    ages: list[int] = []
    for name, price in levels.items():
        recent = closes[today] if name.startswith("opening range") else closes
        for sign, found in ((1, up), (-1, down)):
            beyond = sign * (recent - price) > buffer
            crossed = [i for i in range(1, len(recent)) if beyond[i] and not beyond[i - 1]]
            if not crossed:
                continue
            if sign * (recent[-1] - price) > 0:
                found[name] = price
                ages.append(len(recent) - 1 - crossed[-1])
            else:
                failed.append(f"{'Breakout above' if sign == 1 else 'Breakdown below'} "
                              f"{name} {price:.2f} failed")  # fmt: skip
    return Breakouts(up, down, failed, min(ages) if ages else None)


def breakout_vote(
    found: Breakouts, close: float, levels: Mapping[str, float], holding: float
) -> Vote:
    """A fresh breakout is 1. Merely holding outside yesterday's range is `holding`."""
    high, low = levels.get("previous day high"), levels.get("previous day low")
    if not levels:
        return Vote(None, "", ["No price levels to test for a breakout"])
    up = 1.0 if found.up else holding if high and close > high else 0.0
    down = 1.0 if found.down else holding if low and close < low else 0.0
    reasons = [f"broke above {n} {p:.2f}" for n, p in found.up.items()]
    reasons += [f"broke below {n} {p:.2f}" for n, p in found.down.items()]
    if not reasons and up:
        reasons = [f"holding above previous day high {high:.2f}"]
    if not reasons and down:
        reasons = [f"holding below previous day low {low:.2f}"]
    invalidation: list[str] = []
    if up > down:
        invalidation = [f"15m close back below {max(found.up.values(), default=high):.2f}"]
    elif down > up:
        invalidation = [f"15m close back above {min(found.down.values(), default=low):.2f}"]
    return Vote(
        up - down,
        "Price " + (" and ".join(reasons) if reasons else "is inside its reference levels"),
        warnings=list(found.failed),
        invalidation=invalidation,
        metrics={"breakouts": found.up, "breakdowns": found.down, "failed": found.failed},
    )


def rejection_vote(bars: Bars, levels: Mapping[str, float], atr: float, s: Settings) -> Vote:
    """The last bar poked through a level and closed back, leaving a long wick."""
    o, h, low, c = bars.open[-1], bars.high[-1], bars.low[-1], bars.close[-1]
    span = h - low
    if span < s.rejection_range_atr * atr:
        return Vote(0.0, "")
    reach = s.level_tolerance_atr * atr
    for sign, wick, tip, word in (
        (1, min(o, c) - low, low, "below"),
        (-1, h - max(o, c), h, "above"),
    ):
        touched = [
            (n, p) for n, p in levels.items() if abs(tip - p) <= reach and sign * (c - p) > 0
        ]
        if touched and wick / span >= s.rejection_wick:
            name, price = touched[0]
            return Vote(
                float(sign),
                f"Price was rejected {word} {name} {price:.2f}",
                invalidation=[f"15m close {word} {tip:.2f}"],
            )
    return Vote(0.0, "")


def exhaustion(s: Mapping[str, float | None], limits: Settings) -> int:
    """1 when a rise looks overstretched, -1 when a fall does, else 0."""
    if s["rsi"] is None or s["ema20"] is None or not s["atr"]:
        return 0
    stretch = (s["close"] - s["ema20"]) / s["atr"]
    for sign in (1, -1):
        hot = sign * (s["rsi"] - 50) >= limits.exhaustion_rsi - 50
        if hot and sign * stretch >= limits.exhaustion_stretch_atr:
            return sign
    return 0


def vwap_vote(session: Bars, atr: float, completeness: float) -> Vote:
    """Distance from the session's VWAP in 15-minute ATRs. Halved if VWAP slopes the other way."""
    due = (session.end - session.start[-1].replace(hour=9, minute=15)).total_seconds() / 300
    if len(session) < completeness * due:
        return Vote(None, "", ["VWAP is unknown: 5m bars are missing in this session"])
    line = ta.vwap(session.high, session.low, session.close, session.volume)
    if np.isnan(line[-1]):
        return Vote(None, "", ["VWAP is unknown: no volume"])
    value = clip((session.close[-1] - line[-1]) / atr)
    slope = line[-1] - line[max(0, len(line) - 7)]
    if np.isnan(slope) or slope * value < 0:
        value /= 2
    side, other = ("above", "below") if value >= 0 else ("below", "above")
    return Vote(
        value,
        f"Price is {side} the session VWAP {line[-1]:.2f}",
        invalidation=[f"5m close {other} the session VWAP (now {line[-1]:.2f})"],
        metrics={"vwap": num(line[-1]), "vwap_slope_30m": num(slope)},
    )


def usual_volume(bars: Bars, sessions: int) -> tuple[np.ndarray, int]:
    """Mean volume for each 15-minute slot, over sessions before the last one.

    Volume is compared with the same time of day because it is always high near the open
    and the close. Returns NaN for slots never seen.
    """
    earlier = bars.sessions()[:-1][-sessions:]
    slots = np.full((len(earlier), 25), np.nan)
    row = {day: i for i, day in enumerate(earlier)}
    for start, volume in zip(bars.start, bars.volume, strict=True):
        if start.date() in row:
            slots[row[start.date()], (start.hour * 60 + start.minute - 555) // 15] = volume
    slots = slots[~np.isnan(slots).all(axis=1)]
    count = (~np.isnan(slots)).sum(axis=0)
    total = np.nansum(slots, axis=0)
    return np.divide(total, count, out=np.full(25, np.nan), where=count > 0), len(slots)


def volume_votes(bars: Bars, found: Breakouts, s: Settings) -> tuple[Vote, Vote]:
    """Relative volume, and whether volume supports a fresh breakout."""
    usual, count = usual_volume(bars, s.volume_sessions)
    today = bars.between(bars.last_session, bars.last_session)
    slots = [(t.hour * 60 + t.minute - 555) // 15 for t in today.start]
    normal = usual[slots]
    if count < s.min_volume_sessions or not np.all(normal > 0):
        warning = f"Relative volume is unknown: {count} earlier sessions"
        return Vote(None, "", [warning]), Vote(None, "", [])

    ratio = float(today.volume.sum() / normal.sum())
    move = float(np.sign(today.close[-1] - today.open[0]))
    relative = Vote(
        move * max(0.0, clip(ratio - 1)),
        f"Volume is {ratio:.1f} times normal for this time of day, "
        f"with price {'up' if move > 0 else 'down' if move < 0 else 'flat'} since the open",
        metrics={"relative_volume": num(ratio)},
    )
    side = bool(found.up) - bool(found.down)
    if not side or found.bars_ago is None or found.bars_ago >= len(today):
        return relative, Vote(0.0, "")
    at = len(today) - 1 - found.bars_ago
    burst = float(today.volume[at] / normal[at])
    metrics = {"breakout_volume": num(burst)}
    if burst >= s.volume_breakout_ratio:
        reason = f"The breakout bar had {burst:.1f} times its normal volume"
        return relative, Vote(float(side), reason, metrics=metrics)
    warning = f"Low-volume breakout: {burst:.1f} times normal volume"
    return relative, Vote(0.0, "", [warning], metrics=metrics)


class TechnicalEngine:
    name = "technical"
    components = (Component.PRICE_MOMENTUM, Component.VOLUME_VWAP)

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings

    @property
    def settings(self) -> Settings:
        if self._settings is None:
            self._settings = config.load("technical", Settings)
        return self._settings

    def evaluate(
        self, stock: Stock, as_of: datetime, data: MarketData, universe: Universe
    ) -> Sequence[Evidence]:
        s = self.settings
        key = stock.instrument_key

        def get(tf: Timeframe, previous: date | None = None, min_bars: int = 1) -> Loaded:
            return load(
                data, key, tf, as_of, LIMITS[tf], min_bars=min_bars,
                grace_minutes=s.grace_minutes, previous_session=previous,
            )  # fmt: skip

        m15 = get(Timeframe.M15, min_bars=30)
        if m15.bars is None:
            return self._unknown(stock, as_of, m15)
        today = as_of.astimezone(m15.bars.start[-1].tzinfo).date()
        previous = max((d for d in m15.bars.sessions() if d < today), default=None)
        m5 = get(Timeframe.M5, previous)
        daily = get(Timeframe.D1, previous)
        higher = {Timeframe.M15: m15, Timeframe.D1: daily}
        h1 = higher.get(s.momentum_timeframe) or get(s.momentum_timeframe, previous)

        # Levels use only bars that closed before the breakout window, so a breakout is
        # never tested against a level that it helped to make.
        bars = m15.bars
        atr = float(ta.atr(bars.high, bars.low, bars.close)[-1])
        if not atr > 0:
            flat = Loaded(Timeframe.M15, None, DataStatus.UNKNOWN, ("Price has not moved at all",))
            return self._unknown(stock, as_of, flat)
        references, notes = reference_levels(
            daily.bars, bars, s.opening_range_minutes // Timeframe.M15.minutes
        )
        old = bars.take(slice(0, -s.breakout_window))
        swings = cluster(
            ((p.price, "15m") for p in pivots(old, s.swing_span)), s.level_tolerance_atr * atr
        )
        support, resistance = nearest(swings, float(old.close[-1]))
        levels = dict(references)
        if support:
            levels["support"] = support.price
        if resistance:
            levels["resistance"] = resistance.price
        found = find_breakouts(bars, levels, s.breakout_buffer_atr * atr, s.breakout_window)

        used = {x.timeframe: x for x in (m15, h1, daily)}
        snapshots = {str(tf): snapshot(x.bars) for tf, x in used.items() if x.bars is not None}
        common = {
            "levels": {k: num(v) for k, v in levels.items()},
            "indicators": snapshots,
            "volatility": self._volatility(daily, data, as_of),
        }

        main = snapshots.get(str(s.momentum_timeframe))
        if main is None:
            price = self._unknown(stock, as_of, h1)[0]
        else:
            votes = {
                "momentum": momentum_vote(main, s.momentum_timeframe, s),
                "breakout": breakout_vote(
                    found, float(bars.close[-1]), levels, s.holding_vote
                ),
                "rejection": rejection_vote(bars, levels, atr, s),
            }
            price = self._evidence(
                Component.PRICE_MOMENTUM, stock, as_of, votes, s.price_weights, "momentum",
                tuple(used.values()), notes, common, tired=exhaustion(main, s),
            )  # fmt: skip

        if m5.bars is None:
            volume = self._unknown(stock, as_of, m5)[1]
        else:
            session = m5.bars.between(m5.bars.last_session, m5.bars.last_session)
            relative, burst = volume_votes(bars, found, s)
            votes = {
                "vwap_position": vwap_vote(session, atr, s.vwap_completeness),
                "relative_volume": relative,
                "volume_breakout": burst,
            }
            volume = self._evidence(
                Component.VOLUME_VWAP, stock, as_of, votes, s.volume_weights, "vwap_position",
                (m5, m15), [], {},
            )  # fmt: skip
        return price, volume

    def _volatility(self, daily: Loaded, data: MarketData, as_of: datetime) -> dict[str, Any]:
        """Context only: volatility has no direction, so it never adds to a score."""
        out: dict[str, Any] = {"historical_20d": None, "india_vix": None}
        if daily.bars is not None:
            out["historical_20d"] = num(ta.historical_volatility(daily.bars.close)[-1])
            previous = daily.bars.last_session
            vix = load(data, VIX_KEY, Timeframe.D1, as_of, 2, previous_session=previous)
            if vix.bars is not None:
                out["india_vix"] = num(vix.bars.close[-1])
                out["india_vix_date"] = vix.bars.last_session.isoformat()
        return out

    def _unknown(self, stock: Stock, as_of: datetime, cause: Loaded) -> tuple[Evidence, Evidence]:
        first, second = (
            Evidence.unknown(c, self.name, stock.symbol, as_of, cause.warnings[0], cause.status)
            for c in self.components
        )
        return first, second

    def _evidence(
        self,
        component: Component,
        stock: Stock,
        as_of: datetime,
        votes: Mapping[str, Vote],
        weights: Mapping[str, float],
        required: str,
        sources: Sequence[Loaded],
        notes: Sequence[str],
        metrics: Mapping[str, Any],
        tired: int = 0,
    ) -> Evidence:
        if votes[required].value is None:
            return Evidence.unknown(
                component, self.name, stock.symbol, as_of, votes[required].warnings[0]
            )
        score = sum(weights[name] * (vote.value or 0.0) for name, vote in votes.items())
        warnings = [w for source in sources for w in source.warnings]
        warnings += [*notes, *(w for vote in votes.values() for w in vote.warnings)]
        neutral = abs(score) < self.settings.neutral_band
        if tired and tired * score > 0 and not neutral:
            score *= self.settings.exhaustion_factor
            warnings.append(f"The {'rise' if tired > 0 else 'fall'} looks overstretched")
        bias = Bias.NEUTRAL if neutral else Bias.BULLISH if score > 0 else Bias.BEARISH
        detail: dict[str, Any] = {
            **metrics,
            "score": num(score),
            "votes": {name: num(vote.value) for name, vote in votes.items()},
            "known_weight": num(sum(weights[n] for n, v in votes.items() if v.value is not None)),
        }
        for vote in votes.values():
            detail.update(vote.metrics)
        return Evidence(
            component=component, engine=self.name, symbol=stock.symbol, as_of=as_of,
            status=DataStatus.VALID, bias=bias,
            # A neutral reading supports neither CE nor PE, so it must not add to a score.
            strength=0.0 if neutral else min(1.0, abs(score)),
            reasons=tuple(vote.reason for vote in votes.values() if vote.reason),
            warnings=tuple(dict.fromkeys(warnings)),
            invalidation=() if neutral else tuple(
                text for vote in votes.values() if (vote.value or 0) * score > 0
                for text in vote.invalidation
            ),
            metrics=detail,
            provenance=tuple(x.provenance(as_of) for x in sources if x.bars is not None),
        )  # fmt: skip
