import random
from datetime import date, timedelta

import pytest
from option_helpers import CFG, ENTRY, Script, bar, evidence, held, ist, option

from falcon.contracts import Bias, Component, DataStatus, Timeframe
from falcon.management import Held, Reason, advance, load

NOON = ist(12)


def go(position, bid=None, now=NOON, evidence=(), listed=None, **script):
    return advance(position, now, Script(bid, **script), CFG, evidence, listed)


def sold(advice):
    return [(s.reason, s.quantity, s.price) for s in advice.sales]


def test_the_file_and_the_defaults_agree():
    assert load() == CFG


def test_nothing_happens_between_stop_and_target():
    advice = go(held(), 52)
    assert advice.sales == () and advice.warnings == ()
    assert advice.held.stop.price == 40 and advice.held.last_bid == 52


def test_a_stop_closes_everything_at_the_bid_even_after_a_gap():
    assert sold(go(held(), 40)) == [(Reason.STOP, 300, 40)]
    assert sold(go(held(), 22)) == [(Reason.STOP, 300, 22)]


def test_targets_book_parts_and_raise_the_stop():
    first = go(held(), 60)
    assert sold(first) == [(Reason.TARGET_1, 100, 60)]
    assert (first.held.stop.kind, first.held.stop.price) == (Reason.BREAKEVEN, 50.6)
    second = go(first.held, 71)
    assert sold(second) == [(Reason.TARGET_2, 100, 70)]  # Never better than the target.
    assert (second.held.stop.kind, second.held.stop.price) == (Reason.TRAILING, 61)
    assert sold(go(second.held, 61)) == [(Reason.TRAILING, 100, 61)]
    assert sold(go(second.held, 85)) == [(Reason.TARGET_3, 100, 80)]


def test_a_jump_over_all_targets_books_each_at_its_own_price():
    advice = go(held(), 95)
    assert [s.price for s in advice.sales] == [60, 70, 80] and advice.held.quantity == 0


@pytest.mark.parametrize(
    ("lots", "parts"), [(1, [0, 1]), (2, [1, 0, 1]), (4, [1, 2, 1]), (10, [3, 4, 3])]
)
def test_only_whole_lots_are_sold(lots, parts):
    position, seen = held(lots), []
    for bid in (60, 70, 80):
        advice = go(position, bid)
        seen.append(sum(s.quantity for s in advice.sales) // 100)
        position = advice.held
    assert seen[: len(parts)] == parts and sum(seen) == lots


def test_the_trail_follows_the_peak_and_never_falls():
    position, stops = held(), []
    for bid in (55, 61, 64, 60, 66, 58):
        position = go(position, bid).held
        stops.append(position.stop.price)
    assert stops == [40, 51, 54, 54, 56, 56]


def test_breakeven_comes_after_a_gain_of_one_r():
    wide = held(paid=45, breakeven=45.6)  # R is 5, so 50 is enough although target 1 is 60.
    assert go(wide, 49.9).held.stop.kind is Reason.STOP
    assert go(wide, 50).held.stop.price == 45.6


# Bars: what happened between checks or while the program was off.


def test_a_stop_hit_while_the_program_was_off_is_found():
    bars = [bar(ist(10, 5), 48, 52), bar(ist(10, 10), 39, 47), bar(ist(10, 15), 47, 90)]
    (sale,) = go(held(), 85, bars=bars).sales
    assert (sale.reason, sale.at, sale.quantity) == (Reason.STOP, ist(10, 15), 300)
    assert sale.price == 40  # The stop is a bid already, so the spread is not taken off again.


def test_a_bar_that_opens_below_the_stop_sells_at_its_open():
    (sale,) = go(held(), 30, bars=[bar(ist(10, 5), 28, 31, open=30)]).sales
    assert sale.price == 29.75


def test_the_stop_comes_first_when_a_bar_touches_both():
    assert sold(go(held(), 60, bars=[bar(ist(10, 5), 39, 61)]))[0][0] is Reason.STOP


def test_the_bar_of_the_entry_is_not_used():
    late = held(at=ist(10, 2))
    assert go(late, 50, bars=[bar(ist(10), 30, 90)]).sales == ()


def test_a_stop_raised_during_a_bar_does_not_judge_what_came_before():
    """The low of 50 came before the peak of 64 lifted the stop to 54."""
    position = go(held(), 64, now=ist(10, 8)).held
    assert position.stop.price == 54
    after = go(position, 63, now=ist(10, 11), bars=[bar(ist(10, 5), 50, 64.25)])
    assert after.sales == () and after.held.quantity == 200
    assert sold(go(after.held, 63, now=ist(10, 16), bars=[bar(ist(10, 10), 54, 63)]))


def test_bars_are_not_counted_twice():
    bars = [bar(ist(10, 5), 48, 60.25)]
    first = go(held(), 58, bars=bars)
    assert sold(first) == [(Reason.TARGET_1, 100, 60)]
    assert go(first.held, 58, bars=bars).sales == ()


# Missing data


@pytest.mark.parametrize(
    "script",
    [
        {"bid": None},
        {"bid": 30, "status": DataStatus.STALE},
        {"bid": 30, "at": NOON - timedelta(minutes=16)},
        {"bid": 30, "spread": -1},
    ],
)
def test_without_a_usable_price_nothing_is_sold(script):
    advice = go(held(), **script)
    assert advice.sales == () and "cannot be checked" in advice.warnings[0]


def test_nothing_is_sold_outside_trading_hours():
    for now in (ist(9, 14), ist(15, 45), ist(12, day=date(2026, 12, 19))):
        advice = go(held(at=ist(10, day=date(2026, 12, 14))), 30, now=now)
        assert advice.sales == () and advice.warnings == ()
    assert go(held(), 30, now=ist(15, 44)).sales  # Options trade until 15:45.


# Time


def test_the_longest_holding_time_ends_the_trade():
    friday = date(2026, 12, 18)
    assert go(held(), 52, now=ist(9, 59, friday)).sales == ()
    assert sold(go(held(), 52, now=ist(10, day=friday))) == [(Reason.TIME, 300, 52)]


def test_out_before_the_delivery_days():
    near = option(expiry=date(2026, 12, 21))
    assert go(held(contract=near), 52, now=ist(15, day=date(2026, 12, 16))).sales == ()
    (sale,) = go(held(contract=near), 52, now=ist(9, 15, date(2026, 12, 17))).sales
    assert sale.reason is Reason.EXPIRY


def test_a_deadline_that_passed_while_the_program_was_off():
    friday, monday = date(2026, 12, 18), date(2026, 12, 21)
    bars = [bar(ist(9, 55, friday), 50, 52), bar(ist(10, 0, friday), 50, 53)]
    (sale,) = go(held(), 45, now=ist(11, day=monday), bars=bars).sales
    assert (sale.reason, sale.at, sale.price) == (Reason.TIME, ist(10, day=friday), 51.75)


# Expiry

EXPIRED = date(2026, 12, 21)


def last_half_hour(price):
    return [
        bar(ist(15, 5 * i, EXPIRED), price - 3, price + 3, close=price) for i in range(6)
    ]  # fmt: skip


@pytest.mark.parametrize(("kind", "value"), [("CE", 12), ("PE", 0)])
def test_an_option_never_sold_is_settled_at_its_real_value(kind, value):
    position = held(contract=option(kind, expiry=EXPIRED))
    stock = last_half_hour(1012)
    assert go(position, now=ist(15, 44, EXPIRED), stock=stock).sales == ()
    (sale,) = go(position, now=ist(9, day=date(2026, 12, 23)), stock=stock).sales
    assert (sale.reason, sale.price, sale.slips) == (Reason.SETTLED, value, False)
    assert sale.at == ist(15, 45, EXPIRED)


def test_settlement_uses_the_day_s_close_or_waits():
    position, now = held(contract=option(expiry=EXPIRED)), ist(18, day=EXPIRED)
    day = bar(ist(9, 15, EXPIRED), 990, 1030, close=1020, timeframe=Timeframe.D1)
    (sale,) = go(position, now=now, stock=[day]).sales
    assert sale.price == 20 and "close" in sale.detail
    other_day = bar(ist(9, 15, date(2026, 12, 18)), 990, 1030, timeframe=Timeframe.D1)
    advice = go(position, now=now, stock=[other_day])
    assert advice.sales == () and "UNKNOWN" in advice.warnings[0]


def test_a_changed_strike_closes_at_the_last_known_bid():
    position = go(held(), 55).held
    (sale,) = go(position, 5, listed=option(strike=500.0)).sales
    assert (sale.reason, sale.price) == (Reason.ADJUSTED, 55)
    assert go(position, 55, listed=option()).sales == ()


# IV, time decay and evidence


def test_a_fall_in_iv_closes_only_a_trade_that_is_behind():
    assert sold(go(held(), 48, iv=0.18))[0][0] is Reason.IV
    assert go(held(), 48, iv=0.20).sales == ()
    assert go(held(), 52, iv=0.18).sales == ()


def test_heavy_time_decay_closes_a_trade_that_is_behind():
    assert sold(go(held(), 45, theta=-3.7))[0][0] is Reason.THETA
    assert go(held(), 45, theta=-3.5).sales == ()


def test_unknown_iv_is_said_and_closes_nothing():
    assert "UNKNOWN" in go(held(), 48, iv=None).warnings[0]
    assert "UNKNOWN" in go(held(iv=None), 48).warnings[0]


def test_a_broken_trend_ends_the_trade():
    def turn(bias, strength=0.6, at=NOON, contract=None):
        found = evidence(Component.TREND_STRUCTURE, bias, strength, at)
        return [r for r, *_ in sold(go(held(contract=contract), 49, evidence=[found]))]

    assert turn(Bias.BEARISH) == [Reason.INVALID]
    assert turn(Bias.BULLISH) == turn(Bias.BEARISH, 0.4) == []
    assert turn(Bias.BEARISH, at=NOON - timedelta(minutes=20)) == []
    assert turn(Bias.BULLISH, contract=option("PE")) == [Reason.INVALID]


def test_tired_momentum_ends_a_trade_only_after_its_run():
    tired = [evidence(Component.PRICE_MOMENTUM, Bias.BEARISH, 0.6, NOON)]
    assert go(held(), 55, evidence=tired).sales == ()
    ran = go(held(), 61).held
    assert sold(go(ran, 58, evidence=tired)) == [(Reason.MOMENTUM, 200, 58)]


# For any path of prices


@pytest.mark.parametrize("seed", range(40))
def test_rules_that_hold_on_every_path(seed):
    random.seed(seed)
    position, bid, sales = held(random.randint(1, 12)), 50.0, []
    opened, stop = position.quantity, 40.0
    for i in range(1, 300):
        now = ENTRY + timedelta(minutes=i)
        bid = max(0.05, round(bid + random.gauss(0.03, 1.2), 2))
        advice = go(position, bid, now=now)
        position = Held.model_validate_json(advice.held.model_dump_json())  # A restart.
        assert position == advice.held
        assert position.stop.price >= stop
        stop = position.stop.price
        sales += advice.sales
        assert position.quantity == opened - sum(s.quantity for s in sales) >= 0
        assert position.quantity % 100 == 0
        assert not position.quantity or bid > stop
        if not position.quantity:
            break
    after = go(position, 100, now=ist(15, 30))
    assert after.sales == () or position.quantity
