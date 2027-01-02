from datetime import date, timedelta

import pytest
from backtest_helpers import KEY, MONDAY, STOCK, Prices, bar, config, contract, ist, plan

from falcon.backtest.config import ExitRule
from falcon.backtest.market import REBUILT
from falcon.backtest.trades import NO_MORE_PRICES, simulate
from falcon.contracts import DataStatus, Greeks, OptionChain, OptionLeg
from falcon.management import Held, advance
from falcon.management.engine import FIVE_MINUTES

DAYS = [MONDAY + timedelta(days=i) for i in range(5)]
NOW = ist(MONDAY, 11)


def go(prices, *, days=DAYS, option=None, volume_lots=10_000, **changes):
    found = simulate(STOCK, plan(option), NOW, prices, days, config(**changes), volume_lots)
    return found if isinstance(found, str) else found["standard"]


def last(out):
    return out.exits[-1].reason, out.exits[-1].at


def reasons(out):
    return [e.reason for e in out.exits]


def test_entry_pays_the_ask_after_the_delay():
    prices = Prices()
    out = go(prices)
    assert out.entry_at == ist(MONDAY, 11, 5)
    assert out.entry == 101
    assert min(prices.asked) == ist(MONDAY, 11, 5)
    assert out.stop == pytest.approx(70.7)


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
    out = go(Prices(bars=[bar(ist(MONDAY, 12), 100, 100, 60, 100)]))
    assert last(out) == ("STOP", ist(MONDAY, 12, 5))
    assert out.stopped and not out.ran_out
    assert out.exits[0].price == out.stop  # The stop is a bid: the spread is not taken off again.


def test_a_bar_that_opens_within_half_a_spread_of_the_stop_sells_at_its_first_bid():
    tuesday = ist(DAYS[1], 9, 15)
    out = go(Prices([(tuesday, 71)], bars=[bar(tuesday, 71, 72, 60, 71)]))
    assert out.stopped and out.exits[0].price == pytest.approx(70)


@pytest.mark.parametrize(("source", "half"), [(REBUILT, 1), ("upstox", 0)])
def test_only_an_assumed_spread_is_noted_for_other_scenarios(source, half):
    prices = Prices([(ist(MONDAY, 12), 141), (ist(MONDAY, 13), 105)], source=source)
    out = go(prices)
    assert reasons(out) == ["TARGET 1", "TRAILING STOP"]
    assert out.entry_half_spread == half
    assert [e.half_spread for e in out.exits] == [0, half]  # A target is a level.
    at_stop = go(Prices(bars=[bar(ist(MONDAY, 12), 100, 100, 60, 100)], source=source))
    assert at_stop.exits[0].half_spread == 0  # And so is a stop inside a bar.
    time = go(Prices(source=source))
    assert (time.exits[0].reason, time.exits[0].half_spread) == ("TIME", half)
    no_more = go(Prices(end=ist(MONDAY, 12), source=source))
    assert (no_more.exits[0].reason, no_more.exits[0].half_spread) == (NO_MORE_PRICES, half)


def test_gap_through_the_stop_fills_at_the_worse_open():
    tuesday = ist(DAYS[1], 9, 15)
    out = go(Prices([(tuesday, 50)], bars=[bar(tuesday, 40, 55, 38, 50)]))
    assert out.stopped
    assert out.exits[0].price == pytest.approx(39)


def test_stop_from_quotes_alone_sells_at_the_bid():
    out = go(Prices([(ist(MONDAY, 13), 60)]))
    assert out.stopped and out.exits[0].price == 59


def test_targets_never_fill_better_than_the_target():
    out = go(Prices([(ist(MONDAY, 13), 400)]))
    assert [(e.reason, e.price, e.slips) for e in out.exits] == [
        ("TARGET 1", 131.3, False), ("TARGET 2", 161.6, False), ("TARGET 3", 191.9, False),
    ]  # fmt: skip
    assert out.reached_target1 and out.reached_target2


def test_a_bar_with_both_stop_and_target_is_a_stop():
    out = go(Prices(bars=[bar(ist(MONDAY, 12), 100, 500, 60, 100)]))
    assert reasons(out) == ["STOP"]


def test_part_is_sold_at_the_first_target_and_the_rest_follows_the_price():
    out = go(Prices([(ist(MONDAY, 12), 141), (ist(MONDAY, 13), 105)]))
    assert reasons(out) == ["TARGET 1", "TRAILING STOP"]
    # The best bid was 140. R is 101 x 1.005 - 70.7 = 30.8, so the stop rose to about 109.
    assert out.exits[1].price == 104
    assert out.reached_target1 and not out.reached_target2
    assert not out.stopped
    parts = [lots for lots, _ in out.sold(10)]
    assert parts == [3, 7]


def test_a_single_lot_closes_at_the_second_target():
    out = go(Prices([(ist(MONDAY, 12), 135), (ist(MONDAY, 13), 163), (ist(MONDAY, 14), 193)]))
    assert reasons(out) == ["TARGET 1", "TARGET 2", "TARGET 3"]
    assert [(n, e.reason) for n, e in out.sold(1)] == [(1, "TARGET 2")]
    assert [(n, e.reason) for n, e in out.sold(2)] == [(1, "TARGET 1"), (1, "TARGET 3")]
    assert [n for n, _ in out.sold(10)] == [3, 4, 3]


def test_every_size_is_sold_as_paper_trading_sells_it():
    """The outcome is simulated for the largest size. Smaller ones must match a run of their own."""
    prices = Prices([(ist(MONDAY, 12), 135), (ist(MONDAY, 13), 165), (ist(DAYS[1], 10), 120)])
    out = go(prices)
    assert out.lots > 9
    for lots in range(1, 10):
        held = Held.bought(
            STOCK, plan(), prices.quote(KEY, out.entry_at), out.entry_at, 101 * 1.005, 102.5,
            lots * 100, None,
        )  # fmt: skip
        now, sales = out.entry_at, []
        while held.quantity:
            now += FIVE_MINUTES
            advice = advance(held, now, prices, config().management)
            held = advice.held
            sales += [(s.quantity // 100, s.at, s.price, s.reason) for s in advice.sales]
        assert [(n, e.at, e.price, e.reason) for n, e in out.sold(lots)] == sales


def test_the_simulated_size_is_the_largest_the_limits_allow():
    assert go(Prices()).lots == 16  # 1% of 50 lakh over (101.505 - 70.7) x 100 a lot
    assert go(Prices(), volume_lots=200).lots == 4


def test_bars_are_checked_while_quotes_are_away():
    away = [(ist(MONDAY, 12), None), (ist(MONDAY, 13), 100)]
    out = go(Prices(away, bars=[bar(ist(MONDAY, 12, 20), 100, 100, 60, 100)]))
    assert last(out) == ("STOP", ist(MONDAY, 12, 25))


def test_the_bar_before_entry_is_ignored():
    assert reasons(go(Prices(bars=[bar(ist(MONDAY, 11), 100, 100, 60, 100)]))) == ["TIME"]


def test_time_exit_after_the_holding_days():
    out = go(Prices())
    assert last(out) == ("TIME", ist(DAYS[3], 11, 5))
    assert out.exits[-1].price == 99
    assert out.marks == dict.fromkeys(DAYS[:4], 99)


def test_out_before_the_expiry_week():
    out = go(Prices(), option=contract(expiry=date(2026, 12, 19)))
    assert last(out) == ("EXPIRY NEAR", ist(DAYS[1], 9, 20))


def test_no_purchase_in_the_expiry_week():
    found = go(Prices(), option=contract(expiry=date(2026, 12, 18)))
    assert found == "the option expires too soon"


def test_no_more_prices_is_shown_not_hidden():
    out = go(Prices(end=ist(MONDAY, 12)))
    assert last(out) == (NO_MORE_PRICES, ist(MONDAY, 12))
    assert out.exits[0].price == 99 and out.ran_out


def test_later_prices_do_not_change_a_finished_trade():
    first = Prices([(ist(MONDAY, 13), 60)])
    second = Prices([(ist(MONDAY, 13), 60), (ist(MONDAY, 14), 500)])
    assert go(first) == go(second)


def test_options_trade_until_1545_since_december_2026():
    out = go(Prices([(ist(MONDAY, 15, 40), 60)]))
    assert last(out) == ("STOP", ist(MONDAY, 15, 40))


def test_each_exit_rule_uses_the_same_entry():
    rules = {
        "standard": ExitRule(),
        "tight": ExitRule(stop_scale=0.5),
        "early": ExitRule(booked_after_target=(1, 1, 1)),
    }
    prices = Prices([(ist(MONDAY, 12), 80), (ist(MONDAY, 13), 135)])
    found = simulate(STOCK, plan(), NOW, prices, DAYS, config(exits=rules), 10_000)
    assert {o.entry_at for o in found.values()} == {ist(MONDAY, 11, 5)}
    assert reasons(found["tight"]) == ["STOP"]
    assert reasons(found["early"]) == ["TARGET 1"]
    # The top bid was 134, so the trailing stop is at about 103 and holds until the time is up.
    assert reasons(found["standard"]) == ["TARGET 1", "TIME"]


def test_no_purchase_after_the_price_fell_to_the_stop():
    assert go(Prices([(ist(MONDAY, 11, 5), 65)])) == "the price fell to the stop before the entry"


def test_iv_is_checked_at_the_scan_times():
    class Chains(Prices):
        def chain(self, symbol, expiry, as_of):
            iv = 0.4 if as_of < ist(MONDAY, 12) else 0.2
            greeks = Greeks(iv=iv, delta=0.5, gamma=0.01, theta=-1, vega=1, origin="model")
            quote = self.quote(KEY, as_of)
            return OptionChain(
                symbol=symbol, expiry=expiry, spot=1000, provenance=quote.provenance,
                legs=(OptionLeg(contract=contract(), quote=quote, greeks=greeks),),
            )  # fmt: skip

    assert last(go(Chains())) == ("IV FELL", ist(MONDAY, 14, 15))
