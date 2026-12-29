import pytest

from falcon.contracts import Candle, OptionType, Timeframe
from falcon.decision.config import PlanConfig
from falcon.decision.plan import build, usual_range
from falcon.testing import FakeMarket

MARKET = FakeMarket(days=20)
CFG = PlanConfig()


def leg(kind=OptionType.CE, bid=29.9, ask=30.1, **greeks):
    chain = MARKET.chain("TESTCO", MARKET.expiry, MARKET.end)
    found = min(
        (x for x in chain.legs if x.contract.kind == kind),
        key=lambda x: abs(x.contract.strike - chain.spot),
    )
    sign = 1 if kind is OptionType.CE else -1
    values = {"delta": 0.5 * sign, "gamma": 0.005, "theta": -0.4} | greeks
    return found.model_copy(
        update={
            "quote": found.quote.model_copy(update={"bid": bid, "ask": ask}),
            "greeks": found.greeks.model_copy(update=values),
        }
    )


@pytest.mark.parametrize("kind", OptionType)
def test_hand_calculation(kind):
    setup = build(leg(kind), 1000, 16, CFG)
    plan = setup.plan
    # Stop: 29.9 - (0.5 - 0.005 x 8) x 16 = 22.54, up to the next tick.
    assert plan.stop_loss == 22.55
    # Targets: 29.9 + (0.5 + 0.0025 x move) x move - 3 days x 0.4, down to a tick.
    assert (plan.target1, plan.target2, plan.target3) == (37.3, 47.25, 58.45)
    # The worst entry is 1% above the ask: 30.401, down to a tick.
    assert (plan.entry_low, plan.entry, plan.entry_high) == (29.9, 30.1, 30.4)
    assert plan.risk_reward == round((47.25 - 30.4) / (30.4 - 22.55), 2)
    level = "below 984.00" if kind is OptionType.CE else "above 1016.00"
    assert level in setup.invalidation[1]


def test_the_loss_is_limited():
    setup = build(leg(), 1000, 30, CFG)
    assert setup.plan.stop_loss == 19.6  # 35% under 30.1 is 19.565.
    assert "limited to a loss of 35%" in setup.reasons[-1]


def test_an_option_never_gains_more_than_the_stock_moves():
    plan = build(leg(delta=0.9, gamma=0.05, theta=0), 1000, 16, CFG).plan
    assert plan.target3 == pytest.approx(29.9 + 48, abs=0.051)


@pytest.mark.parametrize(
    ("option", "daily_range", "why"),
    [
        (leg(), None, "daily range is UNKNOWN"),
        (leg(bid=None), 16, "no valid bid and ask"),
        (leg(bid=31), 16, "no valid bid and ask"),
        (leg().model_copy(update={"greeks": None}), 16, "no Greeks"),
        (leg(bid=26), 16, "too close to the bid"),
        (leg(theta=-3), 16, "time decay would eat"),
        (leg(theta=-2.3), 16, "times the risk"),
    ],
)
def test_no_plan(option, daily_range, why):
    assert why in build(option, 1000, daily_range, CFG)


def test_usual_range_ignores_one_wild_day():
    bars = [
        Candle(
            start=MARKET.end.replace(day=i + 1), timeframe=Timeframe.D1, open=100, high=102, low=98,
            close=100, volume=1,
        )
        for i in range(15)
    ]  # fmt: skip
    assert usual_range(bars, 14) == 4
    bars[7] = bars[7].model_copy(update={"high": 180.0})
    assert usual_range(bars, 14) == 4
    assert usual_range(bars[1:], 14) is None
