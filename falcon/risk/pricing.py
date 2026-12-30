"""What an option would be worth after a shock.

NSE stock options are European, so Black-Scholes fits. The IV is solved from the current
price here rather than read from the chain, so that a shock of zero gives back that price.
"""

from __future__ import annotations

import math
from datetime import datetime, time, timedelta
from statistics import NormalDist

from falcon.contracts import Contract
from falcon.core.clock import IST

_CDF = NormalDist().cdf
_YEAR = timedelta(days=365)
_MAX_IV = 5.0


def years_left(contract: Contract, at: datetime) -> float:
    expiry = datetime.combine(contract.expiry, time(15, 30), IST)
    return max((expiry - at) / _YEAR, 0.0)


def value(contract: Contract, spot: float, iv: float, years: float, rate: float) -> float:
    assert contract.strike is not None
    sign = 1 if contract.kind == "CE" else -1
    strike = contract.strike * math.exp(-rate * years)
    spread = iv * math.sqrt(years)
    if spread < 1e-9:
        return max(sign * (spot - strike), 0.0)
    d1 = math.log(spot / strike) / spread + spread / 2
    return max(sign * (spot * _CDF(sign * d1) - strike * _CDF(sign * (d1 - spread))), 0.0)


def implied_vol(
    contract: Contract, price: float, spot: float, years: float, rate: float
) -> float | None:
    """None when no volatility explains the price, such as one below intrinsic value."""
    low, high = 1e-4, _MAX_IV
    if years <= 0 or not (
        value(contract, spot, low, years, rate) < price < value(contract, spot, high, years, rate)
    ):
        return None
    for _ in range(50):
        middle = (low + high) / 2
        if value(contract, spot, middle, years, rate) < price:
            low = middle
        else:
            high = middle
    return (low + high) / 2
