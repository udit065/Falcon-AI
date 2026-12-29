"""The CHAIN_GREEKS evidence: which way option traders are positioning.

Rules, all with provisional numbers:

1. Positioning (`flow`). Compare each option with an earlier snapshot. If open interest
   changed while its IV rose, option buyers were the keener side; if its IV fell, sellers
   were. IV is used rather than the premium, because the premium also moves with the stock
   and with time. Keen call buyers and keen put sellers are bullish; keen put buyers and
   keen call sellers are bearish. Each option counts by its change in open interest
   times its delta, which is the stock exposure that changed hands.
2. Skew. A rising IV of 25-delta calls against 25-delta puts is bullish.
3. How expensive options are (IV rank, IV against historical volatility) has no direction.
   It is reported as a warning and never adds strength.

The evidence is refused as CONFLICTING when the pricing model does not fit the market.
`strength` for a NEUTRAL result is the size of the small score that was found.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from weakref import WeakKeyDictionary

from falcon.contracts import (
    Bias,
    Component,
    DataStatus,
    Evidence,
    MarketData,
    OptionType,
    Stock,
    Timeframe,
    Universe,
)
from falcon.core.clock import IST, bar_close
from falcon.core.config import load
from falcon.greeks.chain import ChainAnalysis, analyse, cross_check, forecast_check
from falcon.greeks.config import GreeksConfig
from falcon.greeks.freshness import data_status
from falcon.greeks.pricing import sensitivity, split_premium
from falcon.greeks.volatility import historical_volatility, iv_percentile, iv_rank

MAX_HISTORY_GAP = 10  # sessions in a row without a chain: collection had not started yet


def front_expiry(symbol: str, on: date, universe: Universe, min_days: float) -> date | None:
    expiries = {c.expiry for c in universe.contracts(symbol, on) if c.kind != "FUT"}
    return min((e for e in expiries if (e - on).days >= min_days), default=None)


class GreeksEngine:
    name = "greeks"
    components = (Component.CHAIN_GREEKS,)

    def __init__(self, config: GreeksConfig | None = None) -> None:
        self._config = config
        # Past closing IVs do not change, so each is worked out once per data source.
        self._past_iv: WeakKeyDictionary[MarketData, dict[tuple[str, date], float]] = (
            WeakKeyDictionary()
        )

    @property
    def config(self) -> GreeksConfig:
        if self._config is None:
            self._config = load("greeks", GreeksConfig)
        return self._config

    def evaluate(
        self, stock: Stock, as_of: datetime, data: MarketData, universe: Universe
    ) -> Sequence[Evidence]:
        return (self._evaluate(stock, as_of, data, universe),)

    def _evaluate(
        self, stock: Stock, as_of: datetime, data: MarketData, universe: Universe
    ) -> Evidence:
        cfg = self.config

        def unknown(why: str, status: DataStatus = DataStatus.UNKNOWN) -> Evidence:
            return Evidence.unknown(
                Component.CHAIN_GREEKS, self.name, stock.symbol, as_of, why, status
            )

        today = as_of.astimezone(IST).date()
        expiry = front_expiry(stock.symbol, today, universe, cfg.min_days_to_expiry)
        if expiry is None:
            return unknown("No option contracts are listed with enough time left.")
        chain = data.chain(stock.symbol, expiry, as_of)
        if chain is None:
            return unknown("No option chain.")
        status = data_status(chain.provenance, as_of, cfg.max_age_minutes)
        if status is not DataStatus.VALID:
            return unknown(f"The option chain is {status.value}.", status)
        now = analyse(chain, as_of, cfg)
        if isinstance(now, str):
            return unknown(f"Greeks not available: {now}.")
        fit = cross_check(now)
        if fit.legs < cfg.min_validated_legs or fit.median_error_pct is None:
            return unknown("Too few liquid options to check the model against the market.")
        if fit.median_error_pct > cfg.max_model_error_pct:
            return unknown(
                f"Model misses market premiums by {fit.median_error_pct:.1f}% (median).",
                DataStatus.CONFLICTING,
            )

        # The chain as it was one lookback before this one. Its age is expected.
        earlier = data.chain(
            stock.symbol, expiry, now.at - timedelta(minutes=cfg.flow_lookback_minutes)
        )
        if earlier is None or earlier.provenance.data_ts >= now.at:
            return unknown("No earlier option chain to compare with.")
        if earlier.provenance.status not in (DataStatus.VALID, DataStatus.STALE):
            return unknown("The earlier option chain is not reliable.")
        before = analyse(earlier, as_of, cfg, check_age=False)
        if isinstance(before, str):
            return unknown(f"Earlier option chain not usable: {before}.")

        flow, oi_change = self._flow(before, now)
        if oi_change is None:
            return unknown("Open interest is missing.")
        skew_before, skew_now = before.risk_reversal, now.risk_reversal
        skew = (
            None
            if skew_before is None or skew_now is None
            else math.tanh((skew_now - skew_before) / cfg.skew_scale)
        )
        score = cfg.flow_weight * flow + cfg.skew_weight * (skew or 0.0)
        score = min(max(score, -1.0), 1.0)
        bias = Bias.NEUTRAL
        if abs(score) >= cfg.neutral_below:
            bias = Bias.BULLISH if score > 0 else Bias.BEARISH

        daily = data.candles(stock.instrument_key, Timeframe.D1, as_of, cfg.iv_history_days)
        hv = historical_volatility(daily, cfg.hv_days, cfg.max_daily_move, as_of)
        sessions = sorted({c.start.astimezone(IST).date() for c in daily} - {today})
        closes = {c.start.astimezone(IST).date(): bar_close(c.start, Timeframe.D1) for c in daily}
        history = self._iv_history(stock, [closes[d] for d in sessions], data, universe)
        rank = iv_rank(history, now.atm_iv, cfg.min_iv_history_days)
        percentile = iv_percentile(history, now.atm_iv, cfg.min_iv_history_days)

        minutes = (now.at - before.at).total_seconds() / 60
        reasons = [self._flow_reason(flow, oi_change, minutes)]
        warnings = [*now.warnings]
        if skew is None:
            warnings.append("Skew is UNKNOWN: no usable 25-delta call and put.")
        else:
            points = (skew_now - skew_before) * 100  # type: ignore[operator]
            reasons.append(f"Call IV against put IV (25 delta) moved {points:+.1f} points.")
        if hv is None:
            warnings.append("Historical volatility is UNKNOWN.")
        elif now.atm_iv > 1.3 * hv:
            warnings.append(
                f"Options are expensive: IV {now.atm_iv:.0%} against {hv:.0%} realised."
            )
        if rank is None:
            warnings.append(f"IV rank is UNKNOWN: {len(history)} days of IV history.")
        elif rank >= 80:
            warnings.append(f"IV rank is {rank:.0f}: a fall in IV would hurt option buyers.")

        moved = forecast_check(before, now)
        against = {
            Bias.BULLISH: "Calls being sold or puts being bought (flow turns negative).",
            Bias.BEARISH: "Puts being sold or calls being bought (flow turns positive).",
            Bias.NEUTRAL: "A clear imbalance in open interest or skew.",
        }[bias]
        return Evidence(
            component=Component.CHAIN_GREEKS, engine=self.name, symbol=stock.symbol, as_of=as_of,
            status=DataStatus.VALID, bias=bias, strength=abs(score),
            reasons=tuple(reasons), warnings=tuple(warnings), invalidation=(against,),
            metrics={
                "expiry": expiry.isoformat(),
                "score": score, "flow": flow, "oi_change": oi_change, "skew": skew,
                "risk_reversal": skew_now, "atm_iv": now.atm_iv, "hv": hv,
                "iv_rank": rank, "iv_percentile": percentile, "iv_history_days": len(history),
                "effective_spot": now.effective_spot,
                "model_error_pct": fit.median_error_pct,
                "model_inside_spread": fit.inside_spread, "model_checked_legs": fit.legs,
                "forecast_error_pct": moved.median_error_pct,
                "atm": {kind.value: self._atm(now, kind) for kind in OptionType},
            },
            provenance=(chain.provenance, earlier.provenance),
        )  # fmt: skip

    def _flow(self, before: ChainAnalysis, now: ChainAnalysis) -> tuple[float, float | None]:
        """Score from -1 to 1, and the total OI change as a share of total OI."""
        cfg = self.config
        signed = total = change = interest = 0.0
        seen = False
        for k, leg in now.legs.items():
            old, iv, old_iv = before.legs.get(k), now.iv(k), before.iv(k)
            if old is None or leg.quote.oi is None or old.quote.oi is None:
                continue
            seen = True
            moved = abs(leg.quote.oi - old.quote.oi)
            change += moved
            interest += old.quote.oi
            exposure = moved * abs(leg.greeks.delta)  # type: ignore[union-attr]
            total += exposure
            # Half the spread, as volatility, is the least that a real change must exceed.
            half = (leg.quote.ask - leg.quote.bid) / 2  # type: ignore[operator]
            noise = max(cfg.iv_noise, half / max(leg.greeks.vega, 1e-6) / 100)  # type: ignore[union-attr]
            shift = iv - old_iv  # type: ignore[operator]
            if abs(shift) > noise:
                direction = 1 if k[1] is OptionType.CE else -1
                signed += math.copysign(exposure, shift) * direction
        if not seen or interest <= 0:
            return 0.0, None
        share = change / interest
        if share < cfg.flow_min_oi_change or total == 0:
            return 0.0, share
        return signed / total, share

    def _flow_reason(self, flow: float, oi_change: float, minutes: float) -> str:
        span = f"over {minutes:.0f} minutes"
        if oi_change < self.config.flow_min_oi_change:
            return f"Open interest barely changed ({oi_change:.1%} {span})."
        side = "balanced"
        if flow > 0.05:
            side = "calls bought or puts sold"
        elif flow < -0.05:
            side = "puts bought or calls sold"
        return f"Positioning {span}: {side} (flow {flow:+.2f}, OI changed {oi_change:.1%})."

    @staticmethod
    def _atm(now: ChainAnalysis, kind: OptionType) -> dict[str, object] | None:
        k = now.by_delta(kind, 0.5, tolerance=0.2)
        if k is None:
            return None
        strike, leg, iv = k[0], now.legs[k], now.ivs[k]
        parts = split_premium(kind, now.mids[k], now.effective_spot, strike, now.years, now.rate)
        grid = sensitivity(kind, now.effective_spot, strike, now.years, now.rate, iv)
        return {
            "strike": strike,
            "premium": now.mids[k],
            "intrinsic": parts.intrinsic,
            "extrinsic": parts.extrinsic,
            "time_value": parts.time_value,
            "greeks": leg.greeks.model_dump(),  # type: ignore[union-attr]
            "premium_change": [
                {"stock_pct": s.spot_change_pct, "days": s.days, "change": round(s.change, 2)}
                for s in grid
            ],
        }

    def _iv_history(
        self, stock: Stock, closes: list[datetime], data: MarketData, universe: Universe
    ) -> list[float]:
        """At-the-money IV at each past close, from the chain as it was known then."""
        cache: dict[tuple[str, date], float]
        try:
            cache = self._past_iv.setdefault(data, {})
        except TypeError:  # a data source that cannot be a weak key is simply not cached
            cache = {}
        out: list[float] = []
        gap = 0
        for close in reversed(closes):
            day = close.astimezone(IST).date()
            iv = cache.get((stock.symbol, day))
            if iv is None:
                iv = self._closing_iv(stock.symbol, close, data, universe)
                if iv is not None:
                    cache[stock.symbol, day] = iv
            if iv is not None:
                out.append(iv)
                gap = 0
            else:
                gap += 1
                if gap >= MAX_HISTORY_GAP:
                    break
        return out[::-1]

    def _closing_iv(
        self, symbol: str, close: datetime, data: MarketData, universe: Universe
    ) -> float | None:
        cfg = self.config
        day = close.astimezone(IST).date()
        expiry = front_expiry(symbol, day, universe, cfg.min_days_to_expiry)
        chain = data.chain(symbol, expiry, close) if expiry else None
        if chain is None or chain.provenance.data_ts.astimezone(IST).date() != day:
            return None
        result = analyse(chain, close, cfg, check_age=False)
        return None if isinstance(result, str) else result.atm_iv
