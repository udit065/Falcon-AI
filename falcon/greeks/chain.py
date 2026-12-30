"""Greeks for a whole option chain, and the check of the model against market premiums."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from statistics import median

from falcon.contracts import DataStatus, OptionChain, OptionLeg, OptionType, Quote
from falcon.greeks.config import GreeksConfig
from falcon.greeks.freshness import data_status
from falcon.greeks.pricing import greeks, implied_vol, price, years_to_expiry

Key = tuple[float, OptionType]


def key(leg: OptionLeg) -> Key:
    assert leg.contract.strike is not None  # options always have one
    return leg.contract.strike, OptionType(leg.contract.kind)


def mid_price(quote: Quote, max_spread_pct: float) -> float | None:
    """The middle of a two-sided market. The last traded price is not a substitute: in an
    illiquid option it can be hours old."""
    spread = quote.spread_pct
    if spread is None or spread > max_spread_pct:
        return None
    return (quote.bid + quote.ask) / 2  # type: ignore[operator]


def unique_legs(legs: Iterable[OptionLeg]) -> dict[Key, OptionLeg]:
    """One leg for each strike and type. Of duplicates, the newest is kept."""
    out: dict[Key, OptionLeg] = {}
    for leg in legs:
        old = out.get(key(leg))
        if old is None or leg.quote.provenance.data_ts > old.quote.provenance.data_ts:
            out[key(leg)] = leg
    return out


@dataclass(frozen=True, slots=True)
class ChainAnalysis:
    at: datetime
    years: float
    rate: float
    spot: float
    effective_spot: float  # spot less expected dividends, from put-call parity
    legs: dict[Key, OptionLeg]  # usable legs only, all with Greeks
    mids: dict[Key, float]
    ivs: dict[Key, float]  # always from market prices, so snapshots compare like with like
    atm_iv: float
    warnings: tuple[str, ...] = ()
    skipped: dict[str, str] = field(default_factory=dict)

    def iv(self, k: Key) -> float | None:
        return self.ivs.get(k)

    def by_delta(self, kind: OptionType, target: float, tolerance: float = 0.1) -> Key | None:
        gaps = [
            (abs(abs(leg.greeks.delta) - target), k)
            for k, leg in self.legs.items()
            if k[1] is kind and leg.greeks
        ]
        best = min(gaps, default=None)
        return best[1] if best and best[0] <= tolerance else None

    @property
    def risk_reversal(self) -> float | None:
        """IV of the 25-delta call less the 25-delta put. It rises when calls are bid up."""
        call, put = self.by_delta(OptionType.CE, 0.25), self.by_delta(OptionType.PE, 0.25)
        if call is None or put is None:
            return None
        return self.iv(call) - self.iv(put)  # type: ignore[operator]


def _effective_spot(
    spot: float, mids: dict[Key, float], years: float, config: GreeksConfig
) -> float | None:
    """Put-call parity: call - put = effective spot - discounted strike, at every strike."""
    implied = []
    for (strike, kind), call in mids.items():
        put = mids.get((strike, OptionType.PE))
        if kind is OptionType.CE and put and abs(strike / spot - 1) <= config.forward_band:
            implied.append(call - put + strike * math.exp(-config.rate * years))
    return median(implied) if implied else None


def analyse(
    chain: OptionChain, as_of: datetime, config: GreeksConfig, *, check_age: bool = True
) -> ChainAnalysis | str:
    """The chain with Greeks on every usable leg, or the reason it cannot be analysed.

    Greeks from the exchange feed are kept when they are plausible, except theta. Theta and
    all others are calculated here, from the bid/ask middle.
    """
    at = chain.provenance.data_ts
    years = years_to_expiry(chain.expiry, at)
    if years <= 0:
        return "the contracts have expired"
    usable, mids, skipped, warnings = {}, {}, {}, []
    for k, leg in unique_legs(chain.legs).items():
        name, origin = leg.contract.trading_symbol, leg.quote.provenance
        status = data_status(origin, as_of, config.max_age_minutes) if check_age else origin.status
        mid = mid_price(leg.quote, config.max_iv_spread_pct)
        if leg.contract.expiry != chain.expiry or leg.contract.symbol != chain.symbol:
            skipped[name] = "belongs to another chain"
        elif status is not DataStatus.VALID and not (status is DataStatus.STALE and not check_age):
            skipped[name] = f"quote is {status.value}"
        elif mid is None:
            skipped[name] = "no two-sided market with a usable spread"
        else:
            usable[k], mids[k] = leg, mid
    effective = _effective_spot(chain.spot, mids, years, config)
    if effective is None:
        effective = chain.spot
        warnings.append("No strike has both a call and a put price: dividends are ignored.")
    elif abs(effective / chain.spot - 1) > config.max_forward_gap:
        return "stock price and option prices disagree by more than the allowed gap"

    solved: dict[Key, float] = {}
    for (strike, kind), mid in mids.items():
        iv = implied_vol(kind, mid, effective, strike, years, config.rate)
        if iv is not None:
            solved[strike, kind] = iv
    legs: dict[Key, OptionLeg] = {}
    ivs: dict[Key, float] = {}
    doubtful = 0
    for (strike, kind), leg in usable.items():
        other = OptionType.PE if kind is OptionType.CE else OptionType.CE
        in_the_money = (effective > strike) == (kind is OptionType.CE)
        # Same strike, same volatility. The out-of-the-money side has the cleaner price.
        order = ((strike, other), (strike, kind)) if in_the_money else ((strike, kind),)
        iv = next((solved[k] for k in order if k in solved), None)
        if iv is None:
            skipped[leg.contract.trading_symbol] = "no volatility explains the premium"
            continue
        values = greeks(kind, effective, strike, years, config.rate, iv)
        feed = leg.greeks
        if feed is not None and feed.origin == "exchange_feed":
            if abs(feed.delta - values.delta) <= 0.1 and 0.67 <= feed.iv / iv <= 1.5:
                # Upstox calculates theta at a zero interest rate, but premiums carry interest.
                # Its figure makes a call's decay too small and a put's too large.
                values = feed.model_copy(update={"theta": values.theta})
            else:
                doubtful += 1
        ivs[strike, kind] = iv
        legs[strike, kind] = leg.model_copy(update={"greeks": values})
    if not legs:
        return "no option has a usable price"
    if doubtful:
        warnings.append(f"Exchange Greeks for {doubtful} legs disagree with prices; model used.")
    nearest = min(legs, key=lambda k: (abs(k[0] - effective), k))[0]
    if abs(nearest / effective - 1) > config.forward_band:
        return "no option near the stock price has a usable price"
    atm = [iv for k, iv in ivs.items() if k[0] == nearest]
    return ChainAnalysis(
        at=at, years=years, rate=config.rate, spot=chain.spot, effective_spot=effective,
        legs=legs, mids=mids, ivs=ivs, atm_iv=sum(atm) / len(atm), warnings=tuple(warnings),
        skipped=skipped,
    )  # fmt: skip


@dataclass(frozen=True, slots=True)
class ModelCheck:
    legs: int
    median_error_pct: float | None  # of the premium
    inside_spread: float | None  # share of model prices between bid and ask


def _summary(pairs: list[tuple[float, OptionLeg, float]]) -> ModelCheck:
    if not pairs:
        return ModelCheck(0, None, None)
    errors = [abs(model - mid) / mid * 100 for model, leg, mid in pairs]
    inside = [leg.quote.bid <= model <= leg.quote.ask for model, leg, _ in pairs]  # type: ignore[operator]
    return ModelCheck(len(pairs), median(errors), sum(inside) / len(inside))


def cross_check(analysis: ChainAnalysis) -> ModelCheck:
    """Price each option from its neighbours' IV, never its own, and compare with the market.

    A model given an option's own IV returns that option's price by construction,
    which would prove nothing.
    """
    pairs = []
    for kind in OptionType:
        # Out-of-the-money options only: elsewhere the leg's IV comes from its twin.
        strikes = sorted(
            s for s, k in analysis.mids
            if k is kind and (s >= analysis.effective_spot) == (kind is OptionType.CE)
        )  # fmt: skip
        ivs = {
            s: implied_vol(
                kind, analysis.mids[s, kind], analysis.effective_spot, s, analysis.years,
                analysis.rate,
            )
            for s in strikes
        }  # fmt: skip
        for low, here, high in zip(strikes, strikes[1:], strikes[2:], strict=False):
            leg = analysis.legs.get((here, kind))
            if ivs[low] is None or ivs[high] is None or leg is None or leg.greeks is None:
                continue
            if abs(leg.greeks.delta) < 0.1:
                continue
            share = math.log(here / low) / math.log(high / low)
            iv = ivs[low] + share * (ivs[high] - ivs[low])
            model = price(kind, analysis.effective_spot, here, analysis.years, analysis.rate, iv)
            pairs.append((model, leg, analysis.mids[here, kind]))
    return _summary(pairs)


def forecast_check(before: ChainAnalysis, now: ChainAnalysis) -> ModelCheck:
    """Predict today's premiums from an earlier snapshot's IV and today's stock price, and
    compare with what the market did. The error is what delta, gamma and theta miss."""
    pairs = []
    for k, leg in now.legs.items():
        iv = before.iv(k)
        if iv is None or leg.greeks is None or not 0.1 <= abs(leg.greeks.delta) <= 0.9:
            continue
        strike, kind = k
        model = price(kind, now.effective_spot, strike, now.years, now.rate, iv)
        pairs.append((model, leg, now.mids[k]))
    return _summary(pairs)
