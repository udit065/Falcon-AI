from datetime import timedelta

import pytest
from pydantic import ValidationError

from falcon.contracts import (
    INITIAL_WEIGHTS,
    Bias,
    Component,
    DataStatus,
    Decision,
    Evidence,
    Provenance,
    Signal,
    TradePlan,
)
from falcon.testing import FakeMarket

MARKET = FakeMarket(days=5)
NOW = MARKET.end


def option(kind):
    return next(c for c in MARKET.contracts("TESTCO", NOW.date()) if c.kind == kind)


def plan(kind="CE", **changes):
    values = dict(
        contract=option(kind), entry=20, entry_low=19.5, entry_high=20.5, stop_loss=14,
        target1=26, target2=32, target3=40, risk_reward=1.0, expected_holding="2-3 days",
    )  # fmt: skip
    return TradePlan(**(values | changes))


def signal(**changes):
    values = dict(
        id="1", symbol="TESTCO", decision=Decision.BUY_CE, as_of=NOW,
        expires_at=NOW + timedelta(minutes=15), score=70, coverage=80, data_quality=0.9,
        plan=plan(), evidence=(), reasons=("trend up",), invalidation=("close below 980",),
    )  # fmt: skip
    return Signal(**(values | changes))


def test_weights_match_the_document():
    assert sum(INITIAL_WEIGHTS.values()) == 100
    assert set(INITIAL_WEIGHTS) == set(Component)


def test_a_complete_buy_signal_is_accepted():
    assert signal().decision is Decision.BUY_CE


@pytest.mark.parametrize(
    "changes",
    [
        {"plan": None},
        {"plan": plan("PE")},
        {"decision": Decision.BUY_PE},
        {"invalidation": ()},
        {"reasons": ()},
        {"symbol": "OTHER"},
        {"expires_at": NOW},
    ],
)
def test_incomplete_or_mismatched_buy_signals_are_refused(changes):
    with pytest.raises(ValidationError):
        signal(**changes)


@pytest.mark.parametrize(
    "changes", [{"stop_loss": 25}, {"target1": 18}, {"target2": 25}, {"contract": option("FUT")}]
)
def test_plans_that_are_not_a_long_option_are_refused(changes):
    with pytest.raises(ValidationError):
        plan(**changes)


def test_evidence_cannot_claim_a_view_without_data():
    base = dict(component=Component.SMC, engine="smc", symbol="TESTCO", as_of=NOW)
    unknown = Evidence.unknown(Component.SMC, "smc", "TESTCO", NOW, "no candles")
    assert unknown.strength is None and unknown.bias is Bias.UNKNOWN
    with pytest.raises(ValidationError):
        Evidence(**base, status=DataStatus.STALE, bias=Bias.BULLISH, strength=0.5)
    with pytest.raises(ValidationError):
        Evidence(**base, status=DataStatus.VALID, bias=Bias.BULLISH, strength=0.5)


def test_evidence_cannot_use_later_data():
    later = Provenance(source="x", data_ts=NOW + timedelta(seconds=1), received_ts=NOW)
    with pytest.raises(ValidationError):
        Evidence(
            component=Component.SMC, engine="smc", symbol="TESTCO", as_of=NOW,
            status=DataStatus.VALID, bias=Bias.BULLISH, strength=0.5, reasons=("r",),
            provenance=(later,),
        )  # fmt: skip
