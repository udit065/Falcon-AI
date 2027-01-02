from datetime import date, timedelta

import pytest
from backtest_helpers import MONDAY, config, ist, setup

from falcon.backtest.config import PortfolioConfig
from falcon.backtest.costs import order_cost, rate_on
from falcon.backtest.metrics import drawdown, measure, summarise
from falcon.backtest.portfolio import Choice, Scenario, daily_equity, run
from falcon.backtest.strategies import BASE, COMPLETE, STRATEGIES, judge
from falcon.backtest.trades import Exit
from falcon.contracts import Component, OptionType

CHOICE = Choice(0.25, 0.1, "standard")


def test_charges_by_hand():
    # Premium turnover Rs 1,00,000 on 29 December 2026.
    cfg, day = config(), date(2026, 12, 29)
    exchange, sebi = 35.53, 0.10
    gst = (20 + exchange + sebi) * 0.18
    assert order_cost(cfg, day, 100_000, sell=False) == pytest.approx(
        20 + exchange + sebi + gst + 3
    )
    assert order_cost(cfg, day, 100_000, sell=True) == pytest.approx(
        20 + exchange + sebi + gst + 150
    )


@pytest.mark.parametrize(
    ("day", "stt"),
    [(date(2024, 9, 30), 0.0625), (date(2024, 10, 1), 0.1), (date(2026, 3, 31), 0.1),
     (date(2026, 4, 1), 0.15)],
)  # fmt: skip
def test_the_tax_rate_of_the_day_is_used(day, stt):
    assert rate_on(config().stt_sell_pct, day) == stt


def test_unknown_old_charges_are_an_error():
    with pytest.raises(ValueError, match="No charges are known"):
        rate_on(config().stt_sell_pct, date(2022, 1, 3))


def test_size_comes_from_the_risk_limit():
    trade = run([setup(MONDAY, 2)], BASE, CHOICE, config()).trades[0]
    # 1% of 50 lakh is 50,000; one lot risks (100.5 - 70) x 100 = 3,050.
    assert trade.quantity == 1600
    assert trade.buy == pytest.approx(100.5)
    assert trade.closed.sales[0].price == pytest.approx(160)  # a limit order
    assert trade.net == pytest.approx((160 - 100.5) * 1600 - trade.costs)
    assert trade.costs > 0


def test_a_stop_pays_slippage_and_more_of_it_under_stress():
    normal = run([setup(MONDAY, -1)], BASE, CHOICE, config()).trades[0]
    stress = run([setup(MONDAY, -1)], BASE, CHOICE, config(), Scenario(slippage=2)).trades[0]
    assert normal.closed.sales[0].price == pytest.approx(70 * 0.995)
    assert stress.closed.sales[0].price == pytest.approx(70 * 0.99)
    assert normal.r < -1


def test_another_spread_moves_only_the_prices_that_rest_on_it():
    item = setup(MONDAY, -1)
    made = item.candidates[OptionType.CE].outcomes
    (stop,) = made["standard"].exits
    assumed = stop.model_copy(update={"half_spread": 2})
    made["standard"] = made["standard"].model_copy(
        update={"entry_half_spread": 1, "exits": (assumed,)}
    )
    trade = run([item], BASE, CHOICE, config(), Scenario(spread=1.5)).trades[0]
    assert trade.buy == pytest.approx(100.5 * 1.005)
    assert trade.closed.sales[0].price == pytest.approx(69 * 0.995)
    lower = run([item], BASE, CHOICE, config(), Scenario(spread=0.5)).trades[0]
    assert lower.closed.sales[0].price == pytest.approx(71 * 0.995)
    recorded = run([setup(MONDAY, -1)], BASE, CHOICE, config(), Scenario(spread=1.5)).trades[0]
    assert recorded.closed.sales[0].price == pytest.approx(70 * 0.995)


def test_premium_limits_size_as_in_the_live_risk_engine():
    # 5% of 50 lakh in one stock: 2,50,000 / (100.5 x 100) is 24 lots, less than risk allows.
    loose = config(portfolio=PortfolioConfig(risk_per_trade_pct=5))
    trade = run([setup(MONDAY, 1)], BASE, CHOICE, loose).trades[0]
    assert trade.quantity == 2400
    # 6% in all: the second trade gets what the first left over.
    tight = config(portfolio=PortfolioConfig(risk_per_trade_pct=5, max_premium_deployed_pct=6))
    both = run([setup(MONDAY, 1, symbol=s) for s in "AB"], BASE, CHOICE, tight).trades
    assert [t.quantity for t in both] == [2400, 500]


def test_profits_do_not_raise_the_size():
    days = [MONDAY, MONDAY + timedelta(days=3)]
    trades = run([setup(d, 2) for d in days], BASE, CHOICE, config()).trades
    assert trades[0].net > 0 and trades[0].quantity == trades[1].quantity


def test_thin_options_limit_the_size():
    trade = run([setup(MONDAY, 1, volume_lots=100)], BASE, CHOICE, config()).trades[0]
    assert trade.quantity == 200


def test_one_position_per_stock_and_a_maximum():
    setups = [setup(MONDAY, 1, symbol=f"S{i}") for i in range(7)]
    setups.append(setup(MONDAY, 1, symbol="S0", hour=12))
    result = run(setups, BASE, CHOICE, config())
    assert len(result.trades) == 5
    assert result.skipped == {"maximum open positions": 2, "already holds this stock": 1}


def test_a_stock_can_be_bought_again_after_the_exit():
    again = MONDAY + timedelta(days=2)
    result = run([setup(MONDAY, 1), setup(again, 1)], BASE, CHOICE, config())
    assert len(result.trades) == 2


def test_no_new_trades_after_the_daily_loss_limit():
    losers = [setup(MONDAY, -1, symbol=f"L{i}", days_held=0) for i in range(3)]
    later = setup(MONDAY, 1, symbol="NEXT", hour=15)
    tomorrow = setup(MONDAY + timedelta(days=1), 1, symbol="NEXT")
    result = run([*losers, later, tomorrow], BASE, CHOICE, config())
    assert result.skipped == {"maximum daily loss": 1}
    assert result.trades[-1].day == MONDAY + timedelta(days=1)


def test_a_loss_counts_only_once_it_has_happened():
    """Three losers that are still open must not block a trade: nobody knows they will lose."""
    losers = [setup(MONDAY, -1, symbol=f"L{i}", days_held=1) for i in range(3)]
    later = setup(MONDAY, 1, symbol="NEXT", hour=15)
    assert len(run([*losers, later], BASE, CHOICE, config()).trades) == 4


def test_trade_too_large_for_the_risk_is_skipped():
    small = config(portfolio=PortfolioConfig(capital=100_000))
    result = run([setup(MONDAY, 1)], BASE, CHOICE, small)
    assert result.skipped == {"one lot is too large": 1}


def test_thresholds_and_traps():
    weak = setup(MONDAY, 1, share=0.2)
    trap = setup(MONDAY, 1, traps=("fake_breakout",))
    filtered = next(s for s in STRATEGIES if s.name == "Falcon + Trap Filter")
    assert not run([weak], BASE, CHOICE, config()).trades
    assert run([trap], BASE, CHOICE, config()).trades
    assert run([trap], filtered, CHOICE, config()).skipped == {"trap": 1}


def test_missing_components_lower_the_score_and_are_never_rescaled():
    points = {Component.TREND_STRUCTURE: (15.0, 0.0)}
    assert judge(points, BASE).score == pytest.approx(15 / 35)
    assert judge(points, COMPLETE).score == pytest.approx(0.15)
    assert judge({}, BASE).side is None


def test_metrics_by_hand():
    days = [MONDAY + timedelta(days=i) for i in range(5)]
    setups = [
        setup(MONDAY, 2, symbol="A", regime=("TRENDING",)),
        setup(MONDAY, -1, symbol="B", side=OptionType.PE),
        setup(days[2], -1, symbol="A"),
    ]
    trades = run(setups, BASE, CHOICE, config()).trades
    nets = {(t.symbol, t.day): t.net for t in trades}
    win = nets["A", MONDAY]
    losses = -nets["B", MONDAY], -nets["A", days[2]]
    m = summarise(trades, days, 5_000_000)
    assert (m.trades, m.win_rate) == (3, pytest.approx(1 / 3))
    assert m.profit_factor == pytest.approx(win / sum(losses))
    assert m.expectancy == pytest.approx((win - sum(losses)) / 3)
    assert m.average_loss == pytest.approx(sum(losses) / 2)
    assert m.by_side["PE"].trades == 1 and m.by_side["CE"].trades == 2
    assert set(m.by_regime) == {"TRENDING", "UNKNOWN"}
    assert m.net == pytest.approx(daily_equity(trades, days, 5_000_000)[-1] - 5_000_000)


def test_open_positions_are_valued_daily():
    item = setup(MONDAY, -1, days_held=2)
    trades = run([item], BASE, CHOICE, config()).trades
    first = daily_equity(trades, [MONDAY], 5_000_000)[0]
    assert first == pytest.approx(5_000_000 + (100 - trades[0].buy) * trades[0].quantity)


def in_parts():
    """Buy at 100; a third is sold at 130 on Monday, the rest at 110 on Wednesday."""
    exits = [
        Exit(at=ist(MONDAY, 13), price=130, reason="TARGET 1", slips=False),
        Exit(at=ist(MONDAY + timedelta(days=2), 13), price=110, reason="TRAILING STOP", slips=True),
    ]
    item = setup(MONDAY, 1, exits=exits)
    outcome = item.candidates[OptionType.CE].outcomes["standard"]
    outcome = outcome.model_copy(update={"booked": (0.33, 0.67, 1.0)})
    item.candidates[OptionType.CE].outcomes["standard"] = outcome
    return item


def test_part_sales_by_hand():
    cfg = config()
    trade = run([in_parts()], BASE, CHOICE, cfg).trades[0]
    first, second = trade.closed.sales
    assert (trade.quantity, first.quantity, second.quantity) == (1600, 500, 1100)
    assert (first.price, second.price) == (130, pytest.approx(110 * 0.995))
    costs = (
        order_cost(cfg, MONDAY, 100.5 * 1600, sell=False)
        + order_cost(cfg, MONDAY, 130 * 500, sell=True)
        + order_cost(cfg, MONDAY, 110 * 0.995 * 1100, sell=True)
    )
    assert trade.costs == pytest.approx(costs)
    assert trade.net == pytest.approx(130 * 500 + 110 * 0.995 * 1100 - 100.5 * 1600 - costs)
    assert trade.r == pytest.approx(trade.net / (30.5 * 1600))
    assert trade.why == "TRAILING STOP"


def test_a_part_sale_gives_back_money_but_not_the_place():
    # 4% of 50 lakh is Rs 2,00,000 in all; the first trade uses Rs 1,60,800 of it.
    cfg = config(portfolio=PortfolioConfig(max_premium_deployed_pct=4, max_open_positions=2))
    before = setup(MONDAY, 1, symbol="B", hour=12)
    after = setup(MONDAY, 1, symbol="C", hour=14)
    same = setup(MONDAY, 1, hour=14)
    assert run([in_parts(), before], BASE, CHOICE, cfg).trades[1].quantity == 300
    assert run([in_parts(), after], BASE, CHOICE, cfg).trades[1].quantity == 800
    assert run([in_parts(), same], BASE, CHOICE, cfg).skipped == {"already holds this stock": 1}


def test_a_partly_sold_position_is_valued_daily():
    trade = run([in_parts()], BASE, CHOICE, config()).trades[0]
    monday, wednesday = daily_equity(
        [trade], [MONDAY, MONDAY + timedelta(days=2)], 5_000_000
    )
    gain = trade.closed.gain(trade.closed.sales[0])
    assert monday == pytest.approx(5_000_000 + gain + (100 - trade.buy) * 1100)
    assert wednesday == pytest.approx(5_000_000 + trade.net)


def test_drawdown_and_empty_results():
    assert drawdown([110, 88, 120, 90], 100) == (30, pytest.approx(25))
    assert measure([]).win_rate is None
    assert measure([]).profit_factor is None
    assert ist(MONDAY, 11).tzinfo is not None
