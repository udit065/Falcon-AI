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
    OptionType,
    Probability,
    Provenance,
    Signal,
    TradePlan,
    TrapFinding,
    TrapKind,
    TrapReport,
    TrapState,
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


def trap_report(findings):
    return TrapReport(
        symbol="TESTCO", option_type=OptionType.CE, as_of=NOW, findings=tuple(findings)
    )


def test_a_trap_report_lists_every_check_once():
    clear = [TrapFinding(kind=k, state=TrapState.CLEAR, detail="fine") for k in TrapKind]
    assert len(clear) == 14 and not trap_report(clear).blocked
    trap = TrapFinding(
        kind=clear[0].kind, state=TrapState.TRAP, blocks=True, detail="gave it back"
    )
    report = trap_report([trap, *clear[1:]])
    assert report.blocked and report.blockers == report.of(TrapState.TRAP) == (trap,)
    for wrong in (clear[1:], [*clear, clear[0]]):
        with pytest.raises(ValidationError, match="exactly once"):
            trap_report(wrong)


def test_a_clear_check_cannot_block():
    with pytest.raises(ValidationError, match="cannot block"):
        TrapFinding(kind=TrapKind.IV_SPIKE, state=TrapState.CLEAR, blocks=True, detail="x")


def test_a_probability_is_possible_and_its_extra_figures_are_optional():
    known = dict(stop_loss=0.4, expected_pnl_per_lot=100, expected_holding_days=2,
                 calibrated=True, sample_size=500)  # fmt: skip
    chance = Probability(target1=0.5, target2=0.3, **known)
    assert chance.expectancy_r is None and chance.expected_move_pct is None
    with pytest.raises(ValidationError, match="Target 2"):
        Probability(target1=0.3, target2=0.5, **known)
