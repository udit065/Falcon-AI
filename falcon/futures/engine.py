"""The FUTURES_OI evidence: what futures traders are doing, from price, volume and OI together.

Rules, all with provisional numbers:

1. Buildup, since the previous session's close. Price comes from the month with the most OI.
   OI is the total over all months, because moving a position to the next month is not a new one.
   Long and short buildup are new positions. Short covering and long unwinding close old
   ones, so they count for less.
2. Volume, against the usual volume for the same time of day, scales the buildup. If
   price, OI or volume is missing there is no reading at all.
3. Basis: a futures premium that rises beyond what interest explains is bullish, a falling
   one bearish. It can strengthen or weaken a buildup, never give a direction alone.
4. Rollover is reported and compared with earlier expiries. It has no direction.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime, timedelta

from falcon.contracts import (
    Bias,
    Component,
    DataStatus,
    Evidence,
    MarketData,
    Stock,
    Universe,
)
from falcon.core.clock import IST, bar_close
from falcon.core.config import load as load_config
from falcon.futures.analysis import (
    Buildup,
    Future,
    basis,
    classify,
    futures_of,
    measure,
    past_rollovers,
    relative_volume,
    rollover,
)
from falcon.futures.bars import TF, ConflictingBars, day, is_stale, load
from falcon.futures.config import FuturesConfig

_DIRECTION = {
    Buildup.LONG_BUILDUP: 1,
    Buildup.SHORT_COVERING: 1,
    Buildup.SHORT_BUILDUP: -1,
    Buildup.LONG_UNWINDING: -1,
    Buildup.NONE: 0,
}
_CLOSING = (Buildup.SHORT_COVERING, Buildup.LONG_UNWINDING)


class FuturesEngine:
    name = "futures"
    components = (Component.FUTURES_OI,)

    def __init__(self, config: FuturesConfig | None = None) -> None:
        self._config = config

    @property
    def config(self) -> FuturesConfig:
        if self._config is None:
            self._config = load_config("futures", FuturesConfig)
        return self._config

    def evaluate(
        self, stock: Stock, as_of: datetime, data: MarketData, universe: Universe
    ) -> Sequence[Evidence]:
        try:
            return (self._evaluate(stock, as_of, data, universe),)
        except ConflictingBars as error:
            return (self._unknown(stock, as_of, f"Candles: {error}.", DataStatus.CONFLICTING),)

    def _unknown(
        self, stock: Stock, as_of: datetime, why: str, status: DataStatus = DataStatus.UNKNOWN
    ) -> Evidence:
        return Evidence.unknown(Component.FUTURES_OI, self.name, stock.symbol, as_of, why, status)

    def _evaluate(
        self, stock: Stock, as_of: datetime, data: MarketData, universe: Universe
    ) -> Evidence:
        cfg = self.config
        contracts = futures_of(universe, stock.symbol, as_of.astimezone(IST).date())
        if not contracts:
            return self._unknown(stock, as_of, "No futures contract is listed.")
        days_left = (contracts[0].expiry - as_of.astimezone(IST).date()).days
        need = max(cfg.volume_sessions, cfg.trend_sessions) + 2
        loaded = [(c, load(data, c.instrument_key, as_of, need)) for c in contracts]
        futures = [Future(c, bars) for c, bars in loaded if bars is not None]
        with_oi = [f for f in futures if f.bars.items[-1].oi is not None]
        if not with_oi:
            why = "Open interest is missing." if futures else "No futures candles."
            return self._unknown(stock, as_of, why)
        if loaded[0][1] is None:
            return self._unknown(stock, as_of, "The nearest month has no candles.")
        warnings: list[str] = []
        absent = [c for c, bars in loaded if bars is None]
        if absent:
            names = ", ".join(f"{c.expiry:%b %Y}" for c in absent)
            if days_left <= cfg.rollover_window_days:
                return self._unknown(
                    stock, as_of, f"No candles for {names}: rollover would look like closing."
                )
            warnings.append(f"No candles for {names}: total OI leaves it out.")

        active = max(with_oi, key=lambda f: f.bars.items[-1].oi or 0)
        now = active.bars.end
        if is_stale(now, as_of, cfg.max_age_minutes):
            why = f"The newest futures bar is from {now.astimezone(IST):%d %b %H:%M}."
            return self._unknown(stock, as_of, why, DataStatus.STALE)
        sessions = active.bars.sessions()
        session = sessions[-1]
        if contracts[0].expiry == session:
            return self._unknown(
                stock, as_of, "Expiry day: open interest falls as contracts settle, not by choice."
            )
        if len(sessions) < 2:
            return self._unknown(stock, as_of, "No earlier session to compare with.")
        previous = active.bars.last_of(sessions[-2])
        assert previous is not None
        since = bar_close(previous.start, TF)
        move = measure(futures, active, since, now, cfg.material_share, self._max_age)
        if isinstance(move, str):
            return self._unknown(stock, as_of, f"Cannot compare with the last close: {move}.")
        if abs(move.price_pct) > cfg.max_price_move_pct:
            return self._unknown(
                stock, as_of,
                f"The future moved {move.price_pct:+.0f}%: probably an unadjusted split or bonus.",
                DataStatus.CONFLICTING,
            )  # fmt: skip
        volume = relative_volume(futures, session, cfg.volume_sessions, cfg.min_volume_sessions)
        if volume is None:
            return self._unknown(stock, as_of, "Too little volume history for a normal level.")

        kind = self._classify(move.price_pct, move.oi_pct)
        score = cfg.buildup_weight * self._buildup_score(kind, move.price_pct, move.oi_pct, volume)
        if kind is not Buildup.NONE and volume < cfg.low_relative_volume:
            warnings.append(f"Volume is only {volume:.1f} times normal: weak confirmation.")

        spot = load(data, stock.instrument_key, as_of, 3)
        basis_now = basis(active, spot, session, cfg.rate) if spot else None
        basis_before = basis(active, spot, sessions[-2], cfg.rate) if spot else None
        shift = None
        if basis_now is None or basis_before is None:
            warnings.append("Basis is UNKNOWN: no stock price at the same time.")
        else:
            shift = basis_now.excess_pct - basis_before.excess_pct
            if abs(shift) > cfg.max_basis_change_pct:
                warnings.append(f"Basis moved {shift:+.1f} points: a dividend or bad data. Unused.")
                shift = None
        if shift is not None:
            score += cfg.basis_weight * math.tanh(shift / cfg.basis_scale_pct)
        score = min(max(score, -1.0), 1.0)
        bias = Bias.NEUTRAL
        if kind is not Buildup.NONE and abs(score) >= cfg.neutral_below:
            bias = Bias.BULLISH if score > 0 else Bias.BEARISH

        reasons = [
            f"{kind.value.capitalize()} since the last close: price {move.price_pct:+.1f}%, "
            f"OI {move.oi_pct:+.1f}%, volume {volume:.1f} times normal."
        ]
        if shift is not None:
            reasons.append(
                f"Futures trade {basis_now.pct:+.2f}% from the stock price; beyond interest, "  # type: ignore[union-attr]
                f"that moved {shift:+.2f} points."
            )

        recent = None
        hour_ago = now - timedelta(minutes=cfg.recent_minutes)
        base = active.bars.last_at(hour_ago)
        if base is not None and day(base) == session:
            recent = self._window(futures, active, hour_ago, now, warnings, "recent")
        if recent and _DIRECTION[Buildup(recent["buildup"])] * _DIRECTION[kind] < 0:
            warnings.append(f"The last {cfg.recent_minutes} minutes show {recent['buildup']}.")
        trend = None
        if len(sessions) > cfg.trend_sessions:
            first = sessions[-1 - cfg.trend_sessions]
            base = active.bars.last_of(first)
            assert base is not None
            listed = futures_of(universe, stock.symbol, first)
            if any(c.expiry < session for c in listed):
                warnings.append("The longer OI trend is UNKNOWN: a contract expired inside it.")
            else:
                trend = self._window(
                    futures, active, bar_close(base.start, TF), now, warnings, "longer"
                )

        rolled = rollover([(f.contract, f.bars.last_of(session)) for f in futures])
        days_left = (contracts[0].expiry - session).days
        usual = None
        if rolled and days_left <= cfg.rollover_window_days:
            past = past_rollovers(
                stock.symbol, contracts[0].expiry, days_left, cfg.rollover_cycles, data, universe
            )
            usual = sum(past) / len(past) if past else None
            against = f"{usual:.0f}% is usual" if usual is not None else "usual level UNKNOWN"
            reasons.append(
                f"Rollover: {rolled.rolled_pct:.0f}% of OI is in later months with "
                f"{days_left} days left ({against})."
            )

        invalidation = {
            Bias.BULLISH: "Price falls back below the last close, or OI rises as price falls.",
            Bias.BEARISH: "Price climbs back above the last close, or OI rises as price rises.",
            Bias.NEUTRAL: "A clear move in price and open interest together.",
        }[bias]
        bar = active.bars.items[-1]
        used = [f.bars.provenance(f"FUT {f.contract.expiry}", as_of) for f in futures]
        if spot is not None:
            used.append(spot.provenance("stock", as_of))
        return Evidence(
            component=Component.FUTURES_OI, engine=self.name, symbol=stock.symbol, as_of=as_of,
            status=DataStatus.VALID, bias=bias, strength=abs(score),
            reasons=tuple(reasons), warnings=tuple(warnings), invalidation=(invalidation,),
            metrics={
                "score": score, "buildup": kind.value,
                "contract": active.contract.trading_symbol,
                "expiry": active.contract.expiry.isoformat(),
                "price": bar.close, "price_change_pct": move.price_pct,
                "volume": sum(
                    c.volume for f in futures for c in f.bars.items
                    if day(c) == session
                ),
                "relative_volume": volume,
                "oi": move.oi_now, "oi_change": move.oi_change, "oi_change_pct": move.oi_pct,
                "basis_pct": basis_now and basis_now.pct,
                "basis_fair_pct": basis_now and basis_now.fair_pct,
                "basis_shift_pct": shift,
                "recent": recent, "trend": trend,
                "rollover_pct": rolled and rolled.rolled_pct,
                "rollover_cost_pct": rolled and rolled.cost_pct,
                "rollover_usual_pct": usual, "days_to_expiry": days_left,
                "months": [
                    {"expiry": f.contract.expiry.isoformat(), "oi": f.bars.items[-1].oi}
                    for f in futures
                ],
            },
            provenance=tuple(used),
        )  # fmt: skip

    @property
    def _max_age(self) -> timedelta:
        return timedelta(minutes=self.config.max_age_minutes)

    def _classify(self, price_pct: float, oi_pct: float) -> Buildup:
        cfg = self.config
        return classify(price_pct, oi_pct, cfg.min_price_move_pct, cfg.min_oi_change_pct)

    def _buildup_score(self, kind: Buildup, price: float, oi: float, volume: float) -> float:
        cfg = self.config
        size = min(abs(price) / cfg.full_price_move_pct, 1) + min(
            abs(oi) / cfg.full_oi_change_pct, 1
        )
        kept = cfg.closing_weight if kind in _CLOSING else 1.0
        return _DIRECTION[kind] * kept * size / 2 * min(volume / cfg.full_relative_volume, 1)

    def _window(
        self,
        futures: Sequence[Future],
        active: Future,
        before: datetime,
        now: datetime,
        warnings: list[str],
        name: str,
    ) -> dict[str, object] | None:
        """The same reading over another period. It informs, but does not change the score."""
        move = measure(
            futures, active, before, now, self.config.material_share, self._max_age
        )
        if isinstance(move, str):
            warnings.append(f"The {name} OI reading is UNKNOWN: {move}.")
            return None
        return {
            "since": before.isoformat(),
            "buildup": self._classify(move.price_pct, move.oi_pct).value,
            "price_change_pct": move.price_pct,
            "oi_change_pct": move.oi_pct,
        }
