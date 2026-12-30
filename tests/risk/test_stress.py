from datetime import timedelta

import pytest
from risk_helpers import CONFIG, Markets, position

from falcon.contracts import Account
from falcon.risk.book import build
from falcon.risk.pricing import implied_vol, value, years_left
from falcon.risk.stress import portfolio


@pytest.fixture(scope="module")
def market():
    return Markets(volatility=0.25)


def result(market, *positions, **changes):
    config = CONFIG.model_copy(update=changes)
    book = build(market.end, market, Account(positions=positions, halted=False), config)
    return {s.name: s for s in portfolio(book, market, config)}, book


def test_iv_is_recovered_and_parity_holds(market):
    call, put = market.option("AAA"), market.option("AAA", "PE")
    years = years_left(call, market.end)
    for contract in (call, put):
        price = value(contract, 1000, 0.31, years, 0.06)
        assert implied_vol(contract, price, 1000, years, 0.06) == pytest.approx(0.31, abs=1e-6)
    gap = value(call, 1000, 0.31, years, 0.06) - value(put, 1000, 0.31, years, 0.06)
    assert gap == pytest.approx(1000 - call.strike * 2.718281828459045 ** (-0.06 * years))


def test_the_model_agrees_with_the_market_it_did_not_price(market):
    contract, stock = market.option("AAA"), market.stock("AAA")
    spot = market.quote(stock.instrument_key, market.end).ltp
    paid = market.quote(contract.instrument_key, market.end).ltp
    iv = implied_vol(contract, paid, spot, years_left(contract, market.end), 0.06)
    assert iv == pytest.approx(0.25, abs=1e-3)


def test_no_iv_below_intrinsic_value(market):
    call = market.option("AAA")
    assert implied_vol(call, 1.0, call.strike + 100, 0.05, 0.06) is None


def test_direction_of_each_scenario(market):
    call = result(market, position(market, "AAA", "CE"))[0]
    put = result(market, position(market, "AAA", "PE"))[0]
    assert call["market_down_5"].pnl < 0 < call["market_up_5"].pnl
    assert put["market_up_5"].pnl < 0 < put["market_down_5"].pnl
    for side in (call, put):
        assert side["gap_against_10"].pnl < side["gap_against_5"].pnl < 0
        assert side["iv_crush_30"].pnl < 0 and side["three_flat_days"].pnl < 0


def test_a_loss_is_never_more_than_the_premium(market):
    scenarios, book = result(market, position(market, "AAA"), position(market, "CCC", "PE"))
    worth = sum(h.quantity * h.price for h in book.holdings)
    assert all(-s.pnl <= worth for s in scenarios.values())


def test_a_ce_and_a_pe_offset_in_a_market_move_but_not_in_gaps_against_both(market):
    pair = position(market, "AAA", "CE"), position(market, "CCC", "PE")
    alone = result(market, pair[0])[0]
    both = result(market, *pair)[0]
    assert both["market_down_5"].pnl > alone["market_down_5"].pnl
    assert both["gap_against_10"].pnl < alone["gap_against_10"].pnl


def test_without_the_stock_price_the_premium_counts_as_lost():
    market = Markets()
    market.gone.add(market.stock("AAA").instrument_key)
    scenarios, book = result(market, position(market, "AAA"))
    worth = book.holdings[0].quantity * book.holdings[0].price
    assert all(s.pnl == -worth and s.assumed_total_loss for s in scenarios.values())


def test_an_expired_option_has_no_price(market):
    held = position(market, "AAA")
    later = market.end + timedelta(days=40)
    book = build(later, market, Account(positions=(held,), halted=False), CONFIG)
    assert book.holdings[0].price is None and book.equity is None
