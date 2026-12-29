from datetime import datetime

import pytest

from falcon.contracts import (
    Bias,
    Component,
    DataStatus,
    Evidence,
    OptionType,
    Provenance,
)
from falcon.core.clock import IST
from falcon.pipeline.score import rate

AT = datetime(2026, 12, 28, 11, 0, tzinfo=IST)


def evidence(component, bias, strength, **metrics):
    return Evidence(
        component=component, engine="x", symbol="TESTCO", as_of=AT, status=DataStatus.VALID,
        bias=bias, strength=strength, reasons=("because",), metrics=metrics,
        provenance=(Provenance(source="t", data_ts=AT, received_ts=AT),),
    )  # fmt: skip


def missing(component, status=DataStatus.UNKNOWN):
    return Evidence.unknown(component, "x", "TESTCO", AT, "no data", status)


def test_hand_calculation():
    r = rate(
        [
            evidence(Component.TREND_STRUCTURE, Bias.BULLISH, 0.8),  # 15 x 0.8 = 12
            evidence(Component.SMC, Bias.BEARISH, 0.5),  # 10 x 0.5 = 5 for the other side
            evidence(Component.PRICE_MOMENTUM, Bias.NEUTRAL, 0.9),  # counts for neither
        ]
    )
    assert (r.bullish, r.bearish, r.coverage) == (12, 5, 35)
    assert (r.direction, r.score, r.lead) == (OptionType.CE, 12, 7)


@pytest.mark.parametrize("status", [s for s in DataStatus if s is not DataStatus.VALID])
def test_missing_data_adds_nothing_and_is_not_rescaled(status):
    known = evidence(Component.TREND_STRUCTURE, Bias.BEARISH, 1.0)
    r = rate([known, missing(Component.SMC, status)])
    assert (r.score, r.coverage, r.direction) == (15, 15, OptionType.PE)


def test_two_engines_on_one_component_take_the_weakest_agreement():
    strong = evidence(Component.REGIME, Bias.BULLISH, 0.9)
    assert rate([strong, evidence(Component.REGIME, Bias.BULLISH, 0.4)]).bullish == 2
    assert rate([strong, evidence(Component.REGIME, Bias.BEARISH, 0.4)]).score == 0
    assert rate([strong, missing(Component.REGIME)]).bullish == 4.5


def test_liquidity_counts_for_the_side_it_belongs_to():
    sides = {"CE": {"score": 0.8}, "PE": {"score": 0.2}}
    r = rate([evidence(Component.LIQUIDITY, Bias.NEUTRAL, 0.2, liquidity=sides)])
    assert (r.bullish, r.bearish) == (4, 1)
    plain = rate([evidence(Component.LIQUIDITY, Bias.NEUTRAL, 0.2)])
    assert (plain.bullish, plain.bearish, plain.direction) == (1, 1, None)
