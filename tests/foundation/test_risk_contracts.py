from datetime import timedelta

import pytest
from pydantic import ValidationError

from falcon.contracts import (
    Account,
    Fill,
    Position,
    RiskAssessment,
    RiskCheck,
    RiskRule,
    RiskState,
)
from falcon.testing import FakeMarket

MARKET = FakeMarket(days=5)
NOW = MARKET.end
CALL = next(c for c in MARKET.contracts("TESTCO", NOW.date()) if c.kind == "CE")


def fill(id="f1", side="OPEN", quantity=1000, minutes=0, price=20.0):
    at = NOW + timedelta(minutes=minutes)
    return Fill(id=id, side=side, quantity=quantity, price=price, at=at)


def position(*fills, **changes):
    values = dict(
        id="p1", signal_id="s1", stock=MARKET.stock, contract=CALL, stop_loss=14, fills=fills
    )
    return Position(**(values | changes))


def test_quantity_follows_the_fills_and_the_time():
    held = position(fill(), fill("f2", "CLOSE", 400, 10), fill("f3", "CLOSE", 600, 20))
    quantities = [held.quantity_at(NOW + timedelta(minutes=m)) for m in (-1, 0, 10, 20)]
    assert quantities == [0, 1000, 600, 0]


def test_an_option_can_expire_worthless_but_never_be_bought_for_nothing():
    held = position(fill(), fill("f2", "CLOSE", 1000, 10, price=0))
    assert held.quantity_at(NOW + timedelta(minutes=10)) == 0
    with pytest.raises(ValidationError, match="bought"):
        fill(price=0)


@pytest.mark.parametrize(
    "fills",
    [
        (),
        (fill(side="CLOSE"),),
        (fill(), fill("f2", "OPEN", minutes=1)),
        (fill(), fill("f2", "CLOSE", 1001, 1)),
        (fill(), fill("f2", "CLOSE", 500, 1), fill("f2", "CLOSE", 500, 1)),
        (fill(), fill("f2", "CLOSE", 500, -1)),
    ],
    ids=["none", "short", "opened twice", "oversold", "duplicate fill", "time order"],
)
def test_a_position_can_only_be_long(fills):
    with pytest.raises(ValidationError):
        position(*fills)


def test_an_account_has_no_duplicates_and_must_know_the_emergency_stop():
    first = position(fill())
    for second in (first, position(fill(), id="p2")):
        with pytest.raises(ValidationError):
            Account(positions=(first, second), halted=False)
    with pytest.raises(ValidationError):
        Account()


def checks(**changes):
    return tuple(
        RiskCheck(**({"rule": r, "state": RiskState.PASS, "detail": "fine"} | changes))
        for r in RiskRule
    )


def assessment(lots, found):
    return RiskAssessment(
        symbol="TESTCO", as_of=NOW, lots=lots, quantity=lots * 500, premium=0, risk=0, checks=found
    )


def test_an_assessment_lists_every_rule_and_keeps_to_each():
    assert assessment(2, checks(max_lots=2)).allowed
    blocked = checks(state=RiskState.UNKNOWN, blocks=True)
    assert not assessment(0, blocked).allowed
    for lots, found in [(3, checks(max_lots=2)), (1, blocked), (0, checks()), (1, checks()[1:])]:
        with pytest.raises(ValidationError):
            assessment(lots, found)


def test_a_broken_limit_always_blocks():
    with pytest.raises(ValidationError, match="always blocks"):
        RiskCheck(rule=RiskRule.DAILY_LOSS, state=RiskState.BREACH, detail="x")
