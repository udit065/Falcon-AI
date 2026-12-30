from datetime import date, timedelta

import pytest
from backtest_helpers import KEY, MONDAY, Prices, bar, config, contract, ist, plan

from falcon.backtest.config import ExitRule
from falcon.backtest.trades import Why, simulate
from falcon.contracts import DataStatus

DAYS = [MONDAY + timedelta(days=i) for i in range(5)]
NOW = ist(MONDAY, 11)


def go(prices, *, days=DAYS, option=None, **changes):
    found = simulate(plan(option), NOW, prices, days, config(**changes))
    return found if isinstance(found, str) else found["standard"]


def test_entry_pays_the_ask_after_the_delay():
    prices = Prices()
    out = go(prices)
    assert out.entry_at == ist(MONDAY, 11, 5)
    assert out.entry == 101
    assert min(prices.asked) == ist(MONDAY, 11, 5)
    assert out.stop == pytest.approx(70.7)
    assert out.target == 161.6


def test_price_that_ran_away_is_not_chased():
    assert go(Prices([(ist(MONDAY, 11, 5), 110)])) == "the price moved away"


def test_order_fills_when_the_price_comes_back_inside_the_window():
    out = go(Prices([(ist(MONDAY, 11, 5), 110), (ist(MONDAY, 11, 15), 100)]))
    assert out.entry_at == ist(MONDAY, 11, 15)


def test_no_fill_after_the_window():
    out = go(Prices([(ist(MONDAY, 11, 5), 110), (ist(MONDAY, 11, 20), 100)]))
    assert out == "the price moved away"


@pytest.mark.parametrize("status", [DataStatus.STALE, DataStatus.CONFLICTING])
def test_bad_prices_never_fill(status):
    assert go(Prices(status=status)) == "no usable price"


def test_stop_between_quotes_is_found_in_the_bar():
    dip = bar(ist(MONDAY, 12), 100, 100, 60, 100)
    out = go(Prices(bars=[dip]))
    assert (out.why, out.exit_at) == (Why.STOP, ist(MONDAY, 12, 5))
    assert out.exit == pytest.approx(out.stop - 1)  # half the spread below the stop


def test_gap_through_the_stop_fills_at_the_worse_open():
    tuesday = ist(DAYS[1], 9, 15)
    out = go(Prices([(tuesday, 50)], bars=[bar(tuesday, 40, 55, 38, 50)]))
    assert out.why is Why.STOP
    assert out.exit == pytest.approx(39)
    assert out.exit < out.stop


def test_stop_from_quotes_alone_sells_at_the_bid():
    out = go(Prices([(ist(MONDAY, 13), 60)]))
    assert (out.why, out.exit) == (Why.STOP, 59)


def test_target_never_fills_better_than_the_target():
    out = go(Prices([(ist(MONDAY, 13), 400)]))
    assert (out.why, out.exit) == (Why.TARGET, out.target)
    assert out.reached_target1 and out.reached_target2


def test_a_bar_with_both_stop_and_target_is_a_stop():
    out = go(Prices(bars=[bar(ist(MONDAY, 12), 100, 500, 60, 100)]))
    assert out.why is Why.STOP


def test_bars_missed_while_quotes_were_away_are_still_checked():
    away = [(ist(MONDAY, 12), None), (ist(MONDAY, 13), 100)]
    out = go(Prices(away, bars=[bar(ist(MONDAY, 12, 20), 100, 100, 60, 100)]))
    assert (out.why, out.exit_at) == (Why.STOP, ist(MONDAY, 13))


def test_the_bar_before_entry_is_ignored():
    out = go(Prices(bars=[bar(ist(MONDAY, 11), 100, 100, 60, 100)]))
    assert out.why is Why.TIME


def test_time_exit_after_the_holding_days():
    out = go(Prices())
    assert (out.why, out.exit) == (Why.TIME, 99)
    assert out.exit_at == ist(DAYS[3], 11, 5)
    assert out.marks == dict.fromkeys(DAYS[:4], 99)


def test_out_before_the_expiry_week():
    out = go(Prices(), option=contract(expiry=date(2026, 12, 19)))
    assert (out.why, out.exit_at) == (Why.EXPIRY, ist(DAYS[1], 9, 20))


def test_no_more_prices_is_shown_not_hidden():
    out = go(Prices(end=ist(MONDAY, 12)))
    assert (out.why, out.exit_at, out.exit) == (Why.DATA_END, ist(MONDAY, 12), 99)


def test_later_prices_do_not_change_a_finished_trade():
    first = Prices([(ist(MONDAY, 13), 60)])
    second = Prices([(ist(MONDAY, 13), 60), (ist(MONDAY, 14), 500)])
    assert go(first) == go(second)


def test_options_trade_until_1545_since_december_2026():
    out = go(Prices([(ist(MONDAY, 15, 40), 60)]))
    assert (out.why, out.exit_at) == (Why.STOP, ist(MONDAY, 15, 40))
    assert out.exit_at.date() == MONDAY
    assert KEY.startswith("NSE_FO|")


def test_each_exit_rule_uses_the_same_entry():
    rules = {
        "standard": ExitRule(),
        "tight": ExitRule(stop_scale=0.5),
        "near": ExitRule(target=1),
    }
    prices = Prices([(ist(MONDAY, 12), 80), (ist(MONDAY, 13), 135)])
    found = simulate(plan(), NOW, prices, DAYS, config(exits=rules))
    assert {o.entry_at for o in found.values()} == {ist(MONDAY, 11, 5)}
    assert [found[n].why for n in rules] == [Why.TIME, Why.STOP, Why.TARGET]
    assert found["standard"].reached_target1 and not found["standard"].reached_target2


def test_no_purchase_after_the_price_fell_to_the_stop():
    assert go(Prices([(ist(MONDAY, 11, 5), 65)])) == "the price fell to the stop before the entry"
