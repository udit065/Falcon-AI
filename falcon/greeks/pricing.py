"""Black-Scholes for European options, which NSE stock options are.

`spot` is the effective spot: the stock price less any dividend expected before
expiry. `chain.analyse` takes it from put-call parity, so no dividend forecast
is needed. Rates and volatilities are fractions, `years` is calendar time / 365.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from statistics import NormalDist

from falcon.contracts import Greeks, OptionType
from falcon.core.clock import IST, SESSION_CLOSE

_N = NormalDist()
SECONDS_PER_YEAR = 365 * 86_400
IV_RANGE = (0.01, 5.0)


def years_to_expiry(expiry: date, at: datetime) -> float:
    """Zero or less once the contract has expired (15:30 IST on expiry day)."""
    end = datetime.combine(expiry, SESSION_CLOSE, IST)
    return (end - at).total_seconds() / SECONDS_PER_YEAR


def intrinsic(kind: OptionType, spot: float, strike: float) -> float:
    return max(spot - strike if kind is OptionType.CE else strike - spot, 0.0)


@dataclass(frozen=True, slots=True)
class PremiumParts:
    """Extrinsic value is all of the premium beyond intrinsic. Time value is the part of it
    the model credits to volatility: extrinsic less interest carry on the strike."""

    intrinsic: float
    extrinsic: float
    time_value: float


def split_premium(
    kind: OptionType, premium: float, spot: float, strike: float, years: float, rate: float
) -> PremiumParts:
    inside = intrinsic(kind, spot, strike)
    floor = intrinsic(kind, spot, strike * math.exp(-rate * years))
    return PremiumParts(inside, premium - inside, premium - floor)


def _d(spot: float, strike: float, years: float, rate: float, iv: float) -> tuple[float, float]:
    width = iv * math.sqrt(years)
    d1 = (math.log(spot / strike) + (rate + iv * iv / 2) * years) / width
    return d1, d1 - width


def _check(spot: float, strike: float, years: float, iv: float) -> None:
    if not (spot > 0 and strike > 0 and years >= 0 and iv > 0):
        raise ValueError("Spot, strike and volatility must be positive, and time not negative.")


def price(
    kind: OptionType, spot: float, strike: float, years: float, rate: float, iv: float
) -> float:
    _check(spot, strike, years, iv)
    if years == 0:
        return intrinsic(kind, spot, strike)
    d1, d2 = _d(spot, strike, years, rate, iv)
    sign = 1 if kind is OptionType.CE else -1
    discounted = strike * math.exp(-rate * years)
    return max(sign * (spot * _N.cdf(sign * d1) - discounted * _N.cdf(sign * d2)), 0.0)


def greeks(
    kind: OptionType, spot: float, strike: float, years: float, rate: float, iv: float
) -> Greeks:
    """Units follow the contract: theta per calendar day, vega and rho per point."""
    _check(spot, strike, years, iv)
    if years == 0:
        raise ValueError("An expired option has no Greeks.")
    d1, d2 = _d(spot, strike, years, rate, iv)
    sign = 1 if kind is OptionType.CE else -1
    root, density = math.sqrt(years), _N.pdf(d1)
    discounted = strike * math.exp(-rate * years)
    theta = -spot * density * iv / (2 * root) - sign * rate * discounted * _N.cdf(sign * d2)
    return Greeks(
        iv=iv,
        delta=sign * _N.cdf(sign * d1),
        gamma=density / (spot * iv * root),
        theta=theta / 365,
        vega=spot * density * root / 100,
        rho=sign * discounted * years * _N.cdf(sign * d2) / 100,
        origin="model",
    )


def implied_vol(
    kind: OptionType, premium: float, spot: float, strike: float, years: float, rate: float
) -> float | None:
    """The volatility that gives `premium`, or None when no volatility does."""
    if years <= 0 or not premium > 0:
        return None
    low, high = IV_RANGE
    if not (
        price(kind, spot, strike, years, rate, low)
        < premium
        < price(kind, spot, strike, years, rate, high)
    ):
        return None
    for _ in range(60):  # Bisection: the price always rises with volatility.
        middle = (low + high) / 2
        if price(kind, spot, strike, years, rate, middle) < premium:
            low = middle
        else:
            high = middle
        if high - low < 1e-7:
            break
    return (low + high) / 2


@dataclass(frozen=True, slots=True)
class Scenario:
    spot_change_pct: float
    days: float
    iv_change: float
    premium: float
    change: float


def sensitivity(
    kind: OptionType,
    spot: float,
    strike: float,
    years: float,
    rate: float,
    iv: float,
    spot_changes_pct: tuple[float, ...] = (-3, -2, -1, 0, 1, 2, 3),
    days: tuple[float, ...] = (0, 1, 3),
    iv_changes: tuple[float, ...] = (0.0,),
) -> tuple[Scenario, ...]:
    """What a stock move, time and an IV change do to the premium. Reprices in full, because
    delta alone is wrong for large moves."""
    now = price(kind, spot, strike, years, rate, iv)
    out = []
    for move in spot_changes_pct:
        for passed in days:
            for shift in iv_changes:
                later = price(
                    kind, spot * (1 + move / 100), strike, max(years - passed / 365, 0), rate,
                    max(iv + shift, IV_RANGE[0]),
                )  # fmt: skip
                out.append(Scenario(move, passed, shift, later, later - now))
    return tuple(out)
