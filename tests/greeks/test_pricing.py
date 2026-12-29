import math
from datetime import date, datetime, timedelta

import pytest

from falcon.contracts import OptionType
from falcon.core.clock import IST
from falcon.greeks.pricing import (
    greeks,
    implied_vol,
    price,
    sensitivity,
    split_premium,
    years_to_expiry,
)

CE, PE = OptionType.CE, OptionType.PE
CASES = [
    (kind, spot, strike, years, iv)
    for kind in OptionType
    for spot, strike in ((1000, 1000), (1000, 900), (1000, 1100), (85.5, 90))
    for years in (5 / 365, 30 / 365, 0.5)
    for iv in (0.15, 0.3, 0.8)
]


def test_textbook_values():
    """Hull, Options, Futures and Other Derivatives: the standard worked examples."""
    assert price(CE, 42, 40, 0.5, 0.10, 0.2) == pytest.approx(4.76, abs=0.005)
    assert price(PE, 42, 40, 0.5, 0.10, 0.2) == pytest.approx(0.81, abs=0.005)
    g = greeks(CE, 49, 50, 0.3846, 0.05, 0.2)
    assert g.delta == pytest.approx(0.522, abs=0.001)
    assert g.gamma == pytest.approx(0.066, abs=0.001)
    assert g.theta * 365 == pytest.approx(-4.31, abs=0.01)
    assert g.vega * 100 == pytest.approx(12.1, abs=0.05)
    assert g.rho * 100 == pytest.approx(8.91, abs=0.01)


@pytest.mark.parametrize(("kind", "spot", "strike", "years", "iv"), CASES)
def test_put_call_parity(kind, spot, strike, years, iv):
    gap = price(CE, spot, strike, years, 0.06, iv) - price(PE, spot, strike, years, 0.06, iv)
    assert gap == pytest.approx(spot - strike * math.exp(-0.06 * years), abs=1e-8)


@pytest.mark.parametrize(("kind", "spot", "strike", "years", "iv"), CASES)
def test_greeks_match_finite_differences(kind, spot, strike, years, iv):
    def p(ds=0.0, dt=0.0, dr=0.0, dv=0.0):
        return price(kind, spot + ds, strike, years + dt, 0.06 + dr, iv + dv)

    g = greeks(kind, spot, strike, years, 0.06, iv)
    h = spot * 1e-4
    assert g.delta == pytest.approx((p(ds=h) - p(ds=-h)) / (2 * h), abs=1e-5)
    assert g.gamma == pytest.approx((p(ds=h) - 2 * p() + p(ds=-h)) / h**2, abs=1e-5)
    day = 1e-3 / 365
    assert g.theta == pytest.approx((p(dt=-day) - p(dt=day)) / 2e-3, abs=1e-4)
    assert g.vega == pytest.approx((p(dv=1e-4) - p(dv=-1e-4)) / 2e-4 / 100, abs=1e-5)
    assert g.rho == pytest.approx((p(dr=1e-4) - p(dr=-1e-4)) / 2e-4 / 100, abs=1e-5)


@pytest.mark.parametrize(("kind", "spot", "strike", "years", "iv"), CASES)
def test_implied_volatility_recovers_the_input(kind, spot, strike, years, iv):
    premium = price(kind, spot, strike, years, 0.06, iv)
    if greeks(kind, spot, strike, years, 0.06, iv).vega < 1e-4:
        pytest.skip("the premium does not depend on volatility here")
    assert implied_vol(kind, premium, spot, strike, years, 0.06) == pytest.approx(iv, abs=1e-4)


@pytest.mark.parametrize("premium", [0, -1, 50, 1001, math.nan])
def test_impossible_premiums_have_no_volatility(premium):
    """50 is below the least a 900 call can be worth; 1001 is more than the stock."""
    assert implied_vol(CE, premium, 1000, 900, 0.1, 0.06) is None


def test_expired_options():
    assert price(CE, 1000, 900, 0, 0.06, 0.2) == 100
    assert implied_vol(CE, 100, 1000, 900, 0, 0.06) is None
    with pytest.raises(ValueError):
        greeks(CE, 1000, 900, 0, 0.06, 0.2)


def test_time_runs_to_half_past_three_on_expiry_day():
    expiry = date(2027, 1, 25)
    close = datetime(2027, 1, 25, 15, 30, tzinfo=IST)
    assert years_to_expiry(expiry, close) == 0
    assert years_to_expiry(expiry, close - timedelta(days=365)) == 1
    assert years_to_expiry(expiry, close + timedelta(minutes=1)) < 0


def test_premium_parts():
    premium = price(CE, 1000, 950, 0.1, 0.06, 0.2)
    parts = split_premium(CE, premium, 1000, 950, 0.1, 0.06)
    assert parts.intrinsic == 50
    assert parts.intrinsic + parts.extrinsic == pytest.approx(premium)
    assert 0 < parts.time_value < parts.extrinsic
    out = split_premium(CE, 5, 1000, 1100, 0.1, 0.06)
    assert out.intrinsic == 0 and out.extrinsic == out.time_value == 5


def test_sensitivity_reprices_in_full():
    grid = {
        (s.spot_change_pct, s.days, s.iv_change): s.change
        for s in sensitivity(CE, 1000, 1000, 30 / 365, 0.06, 0.25, iv_changes=(0.0, -0.05))
    }
    assert grid[0, 0, 0.0] == 0
    assert grid[0, 3, 0.0] < 0  # time costs the buyer
    assert grid[1, 0, -0.05] < grid[1, 0, 0.0]  # so does a fall in IV
    assert grid[3, 0, 0.0] > -grid[-3, 0, 0.0]  # gamma: gains outrun losses
    late = sensitivity(CE, 1000, 990, 1 / 365, 0.06, 0.25, (0,), (5,))[0]
    assert late.premium == 10  # past expiry only intrinsic value is left
