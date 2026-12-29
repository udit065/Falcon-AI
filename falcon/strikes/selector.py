"""Module 9: the most suitable option to buy for a view on a stock, or none.

First, hard limits remove options that cannot be traded well: no two-sided quote,
wide spread, little volume or open interest, too close to expiry, too far in or
out of the money. The rest get a suitability score. A low premium is never a
merit: price per share is not in the score at all, and the delta floor keeps out
the options that are cheap because they are unlikely to pay.

`suitability` ranks contracts. It is not a probability of profit.
Volume and open interest are in shares, as in the shared `Quote`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

from falcon.contracts import (
    ContractPick,
    DataStatus,
    MarketData,
    OptionLeg,
    OptionType,
    Stock,
    Timeframe,
    Universe,
)
from falcon.core.clock import IST
from falcon.core.config import load
from falcon.greeks.chain import ChainAnalysis, analyse
from falcon.greeks.config import GreeksConfig
from falcon.greeks.freshness import data_status
from falcon.greeks.pricing import price
from falcon.greeks.volatility import historical_volatility
from falcon.strikes.config import StrikesConfig


@dataclass(frozen=True, slots=True)
class _Scored:
    leg: OptionLeg
    score: float
    reasons: tuple[str, ...]


def _clamp(x: float) -> float:
    return min(max(x, 0.0), 1.0)


def _depth(value: float, low: float, high: float) -> float:
    """0 at the minimum, 1 at `high`, on a log scale."""
    return _clamp(math.log(value / low) / math.log(high / low))


class StrikeSelector:
    def __init__(
        self, config: StrikesConfig | None = None, greeks: GreeksConfig | None = None
    ) -> None:
        self._config = config
        self._greeks = greeks

    def pick(
        self,
        stock: Stock,
        option_type: OptionType,
        as_of: datetime,
        data: MarketData,
        universe: Universe,
    ) -> ContractPick:
        cfg = self._config = self._config or load("strikes", StrikesConfig)
        model = self._greeks = self._greeks or load("greeks", GreeksConfig)
        rejected: dict[str, str] = {}

        def none(*reasons: str) -> ContractPick:
            return ContractPick(
                symbol=stock.symbol, option_type=option_type, as_of=as_of, leg=None,
                suitability=None, reasons=reasons, rejected=rejected,
            )  # fmt: skip

        today = as_of.astimezone(IST).date()
        listed = {
            c.instrument_key: c
            for c in universe.contracts(stock.symbol, today)
            if c.kind == option_type.value and c.symbol == stock.symbol
        }
        if not listed:
            return none(f"No {option_type.value} contracts are listed.")
        expiries = sorted({c.expiry for c in listed.values()})
        allowed = [
            e for e in expiries
            if cfg.min_days_to_expiry <= (e - today).days <= cfg.max_days_to_expiry
        ]  # fmt: skip
        for e in expiries:
            if e not in allowed:
                rejected[f"expiry {e}"] = f"{(e - today).days} days left is outside the range"
        if not allowed:
            return none("No expiry is in the allowed range.")

        daily = data.candles(stock.instrument_key, Timeframe.D1, as_of, model.hv_days + 5)
        hv = historical_volatility(daily, model.hv_days, model.max_daily_move, as_of)
        scored: list[_Scored] = []
        problems: list[str] = []
        for expiry in allowed:
            chain = data.chain(stock.symbol, expiry, as_of)
            if chain is None:
                problems.append(f"{expiry}: no option chain")
                continue
            status = data_status(chain.provenance, as_of, model.max_age_minutes)
            if status is not DataStatus.VALID:
                problems.append(f"{expiry}: the option chain is {status.value}")
                continue
            analysis = analyse(chain, as_of, model)
            if isinstance(analysis, str):
                problems.append(f"{expiry}: {analysis}")
                continue
            quoted = {leg.contract.instrument_key for leg in chain.legs}
            for contract in listed.values():
                if contract.expiry != expiry:
                    continue
                name = contract.trading_symbol
                leg = analysis.legs.get((contract.strike or 0.0, option_type))
                if contract.instrument_key not in quoted:
                    rejected[name] = "not in the option chain"
                elif leg is None:
                    rejected[name] = analysis.skipped.get(name, "no usable quote")
                elif leg.contract != contract:
                    rejected[name] = "contract details differ from the instrument list"
                elif why := self._unfit(leg, cfg):
                    rejected[name] = why
                else:
                    scored.append(self._score(leg, analysis, hv, (expiry - today).days, cfg))
        if not scored:
            return none(*(problems or ["No contract passed the liquidity and risk limits."]))

        # Ties go to the more liquid contract, then to a fixed order, never to the cheaper one.
        scored.sort(key=lambda s: (-s.score, -(s.leg.quote.oi or 0), s.leg.contract.trading_symbol))
        best = scored[0]
        for other in scored[1:]:
            rejected[other.leg.contract.trading_symbol] = (
                f"less suitable ({other.score:.2f} against {best.score:.2f})"
            )
        if best.score < cfg.min_suitability:
            name = best.leg.contract.trading_symbol
            rejected[name] = f"suitability {best.score:.2f} is below {cfg.min_suitability}"
            return none("No contract is suitable enough.", *problems)
        return ContractPick(
            symbol=stock.symbol, option_type=option_type, as_of=as_of, leg=best.leg,
            suitability=best.score, reasons=(*best.reasons, *problems), rejected=rejected,
        )  # fmt: skip

    @staticmethod
    def _unfit(leg: OptionLeg, cfg: StrikesConfig) -> str | None:
        quote, greeks, lot = leg.quote, leg.greeks, leg.contract.lot_size
        spread = quote.spread_pct
        if greeks is None or spread is None:
            return "no Greeks or no two-sided quote"
        if quote.oi is None or quote.volume is None:
            return "volume or open interest is unknown"
        if quote.oi < cfg.min_oi_lots * lot:
            return f"open interest is only {quote.oi / lot:.0f} lots"
        if quote.volume < cfg.min_volume_lots * lot:
            return f"volume is only {quote.volume / lot:.0f} lots"
        if spread > cfg.max_spread_pct:
            return f"bid/ask spread is {spread:.1f}%"
        if min(quote.bid_qty or 0, quote.ask_qty or 0) < cfg.min_quote_lots * lot:
            return "too little quantity at the best bid or ask"
        if not cfg.min_delta <= abs(greeks.delta) <= cfg.max_delta:
            return f"delta {greeks.delta:.2f} is outside the range"
        if quote.ask < cfg.min_premium:  # type: ignore[operator]
            return "premium is too small for its tick size"
        loss = -greeks.theta * cfg.holding_days / quote.ask * 100  # type: ignore[operator]
        if loss > cfg.max_theta_pct:
            return f"time decay would take {loss:.0f}% of the premium"
        return None

    @staticmethod
    def _score(
        leg: OptionLeg, analysis: ChainAnalysis, hv: float | None, days_left: int,
        cfg: StrikesConfig,
    ) -> _Scored:  # fmt: skip
        quote, greeks, contract = leg.quote, leg.greeks, leg.contract
        kind, strike, lot = OptionType(contract.kind), contract.strike, contract.lot_size
        assert greeks is not None and strike is not None
        spot = analysis.effective_spot
        side = 1 if kind is OptionType.CE else -1
        iv = analysis.ivs[strike, kind]

        gap = greeks.delta * side - cfg.target_delta
        width = cfg.max_delta - cfg.target_delta if gap > 0 else cfg.target_delta - cfg.min_delta
        delta = _clamp(1 - abs(gap) / width)

        spread = quote.spread_pct or 0.0
        liquidity = (
            0.5 * _clamp(1 - spread / cfg.max_spread_pct)
            + 0.25 * _depth((quote.oi or 0) / lot, cfg.min_oi_lots, cfg.good_oi_lots)
            + 0.25 * _depth((quote.volume or 0) / lot, cfg.min_volume_lots, cfg.good_volume_lots)
        )

        # If the stock makes a normal move our way over the holding period, how much of that
        # move does the buyer keep after paying the spread and time decay?
        move = spot * (hv or iv) * math.sqrt(cfg.holding_days / 365)
        later = max(analysis.years - cfg.holding_days / 365, 0.0)
        value = price(kind, spot + side * move, strike, later, analysis.rate, iv)
        cost = quote.ask - quote.bid  # type: ignore[operator]
        kept = value - analysis.mids[strike, kind] - cost
        capture = _clamp(kept / move)

        loss = -greeks.theta * cfg.holding_days / quote.ask * 100  # type: ignore[operator]
        theta = _clamp(1 - loss / cfg.max_theta_pct)

        # Without historical volatility this adds 0. The score is not rescaled to hide that.
        ratio = iv / hv if hv else None
        cheap = _clamp((cfg.max_iv_hv_ratio - ratio) / (cfg.max_iv_hv_ratio - 1)) if ratio else 0

        w = cfg.weights
        score = (
            w.delta * delta + w.liquidity * liquidity + w.move_capture * capture
            + w.theta * theta + w.iv * cheap
        )  # fmt: skip
        distance = (strike / spot - 1) * side * 100
        place = "at the money"
        if abs(distance) > 1:
            place = f"{abs(distance):.1f}% {'out of' if distance > 0 else 'in'} the money"
        reasons = (
            f"{place}, delta {greeks.delta:.2f}, {days_left} days to expiry",
            f"spread {spread:.1f}%, open interest {(quote.oi or 0) / lot:.0f} lots, "
            f"volume {(quote.volume or 0) / lot:.0f} lots",
            f"a normal {cfg.holding_days:g}-day move of {move:.1f} rupees our way would add "
            f"about {kept:.1f} to the premium after spread and time decay",
            f"time decay of about {loss:.1f}% of the premium over {cfg.holding_days:g} days",
            f"IV {iv:.0%} against {hv:.0%} historical volatility"
            if hv
            else f"IV {iv:.0%}; historical volatility is UNKNOWN",
        )
        return _Scored(leg, _clamp(score), reasons)
