from datetime import timedelta

import pytest
from pydantic import ValidationError
from risk_helpers import CONFIG, SECTORS, Markets, plan, position

from falcon.contracts import Account, EquityMark, RiskRule, RiskState
from falcon.core.config import CONFIG_DIR
from falcon.risk import PortfolioRiskManager
from falcon.risk.config import RiskConfig, load_sectors
from falcon.risk.manager import rupees

EMPTY = Account(halted=False)


@pytest.fixture
def market():
    return Markets()


def manager(**changes):
    config = RiskConfig(**(CONFIG.model_dump() | changes))
    return PortfolioRiskManager(config, SECTORS)


# Limits that the test in question is not about.
WIDE = dict(
    max_stock_premium_pct=100, max_sector_premium_pct=100, max_correlated_premium_pct=100,
    max_premium_deployed_pct=100, max_stress_loss_pct=100,
)  # fmt: skip


def assess(market, account=EMPTY, name="AAA", kind="CE", rules=None, at=None, **prices):
    return (rules or manager()).assess(
        market.stock(name), plan(market.option(name, kind), **prices), at or market.end, market,
        account,
    )  # fmt: skip


def check(result, rule):
    return next(c for c in result.checks if c.rule is rule)


def held(market, *names, **options):
    """Open positions still worth what they cost."""
    found = [position(market, n, **options) for n in names]
    for p in found:
        market.prices[p.contract.instrument_key] = p.entry.price
    return found


def test_the_owner_s_capital_and_the_limits_told_to_the_owner():
    assert CONFIG.capital == 50_00_000
    assert (CONFIG.risk_per_trade_pct, CONFIG.max_daily_loss_pct) == (1, 2)
    assert CONFIG.max_open_positions == 5


def test_lot_size_comes_from_the_risk_to_the_stop(market):
    result = assess(market, rules=manager(stop_slippage_pct=0, **WIDE))
    # Rs 50,000 over Rs 10 a share and 100 shares a lot.
    assert (result.allowed, result.lots, result.quantity) == (True, 50, 5000)
    assert (result.risk, result.premium) == (50_000, 250_000)


def test_a_late_stop_fill_and_the_worst_entry_make_the_size_smaller(market):
    result = assess(market, rules=manager(**WIDE), entry_high=51.0)
    assert result.lots == 42  # 51 - 40 * 0.98 = 11.8 a share
    assert result.risk == pytest.approx(42 * 100 * 11.8) and result.risk <= 50_000


def test_a_tight_stop_does_not_buy_more_than_the_stock_limit(market):
    result = assess(market, stop=49.0)
    assert result.premium <= 2_50_000 < result.premium + 5_000
    assert check(result, RiskRule.RISK_PER_TRADE).max_lots > result.lots


def test_no_trade_when_one_lot_is_too_much(market):
    result = assess(market, entry=2000.0, stop=1000.0)
    assert not result.allowed and result.lots == 0
    assert "one lot needs Rs 1,02,000" in check(result, RiskRule.RISK_PER_TRADE).detail


def test_an_unreadable_account_blocks_every_rule_but_the_plan_s_own(market):
    result = assess(market, account=None)
    assert len(result.blockers) == len(RiskRule) - 1
    assert all(c.state is RiskState.UNKNOWN for c in result.blockers)


def test_the_emergency_stop(market):
    result = assess(market, Account(halted=True, halt_reason="exchange outage"))
    assert [c.rule for c in result.blockers] == [RiskRule.TRADING_ENABLED]
    assert "exchange outage" in result.blockers[0].detail


def test_poor_reward_for_the_risk(market):
    result = assess(market, target1=52.0, target2=60.0, target3=70.0)
    assert [c.rule for c in result.blockers] == [RiskRule.RISK_REWARD]


def test_five_positions_are_the_limit(market):
    names = ["AAA", "BBB", "CCC", "DDD", "EEE"]
    four = assess(market, Account(positions=held(market, *names[:4]), halted=False), "FFF")
    assert four.allowed
    five = assess(market, Account(positions=held(market, *names), halted=False), "FFF")
    assert [c.rule for c in five.blockers] == [RiskRule.OPEN_POSITIONS]


def test_a_closed_position_does_not_count(market):
    closed = position(market, "AAA", exits=[(1000, 50.0, market.end - timedelta(hours=1))])
    assert assess(market, Account(positions=(closed,), halted=False)).allowed


# Daily loss


def loss(market, amount, hours=1, opened=None):
    """A closed trade that lost `amount` rupees."""
    out = market.end - timedelta(hours=hours)
    opened = opened or out - timedelta(hours=1)
    return position(
        market, "FFF", quantity=10_000, price=50.0, opened=opened,
        exits=[(10_000, 50.0 - amount / 10_000, out)],
    )  # fmt: skip


def test_two_percent_lost_today_stops_new_trades(market):
    result = assess(market, Account(positions=(loss(market, 1_00_000),), halted=False))
    assert RiskRule.DAILY_LOSS in {c.rule for c in result.blockers}
    assert "Rs 1,00,000" in check(result, RiskRule.DAILY_LOSS).detail


def test_the_next_trade_is_kept_inside_what_is_left_of_the_day(market):
    account = Account(positions=(loss(market, 80_000),), halted=False)
    result = assess(market, account, rules=manager(**WIDE))
    assert result.allowed and 15_000 < result.risk <= 20_000


def test_yesterday_s_loss_is_not_today_s(market):
    lost = loss(market, 1_50_000, hours=24)
    result = assess(market, Account(positions=(lost,), halted=False))
    assert result.allowed and "Rs 0" in check(result, RiskRule.DAILY_LOSS).detail


def test_an_open_loss_counts_from_the_price_at_the_start_of_the_day(market):
    bought = market.end - timedelta(days=1)
    contract = market.option("AAA")
    midnight = market.end.replace(hour=0, minute=0) - timedelta(microseconds=1)
    start = market.quote(contract.instrument_key, midnight).bid
    old = position(market, "AAA", quantity=10_000, price=start + 30, opened=bought)
    market.prices[contract.instrument_key] = start - 11
    result = assess(market, Account(positions=(old,), halted=False), "CCC")
    # The fall before today is no part of it, although the position is down 41 a share.
    assert "Rs 1,10,000" in check(result, RiskRule.DAILY_LOSS).detail


def test_a_recovery_does_not_lift_the_daily_stop(market):
    low = EquityMark(at=market.end - timedelta(hours=1), equity=48_90_000)
    account = Account(marks=(low,), halted=False)
    assert RiskRule.DAILY_LOSS in {c.rule for c in assess(market, account).blockers}
    earlier = Account(marks=(low.model_copy(update={"at": low.at - timedelta(days=1)}),),
                      halted=False)  # fmt: skip
    assert assess(market, earlier).allowed


@pytest.mark.parametrize("fault", ["stale", "gone"])
def test_an_open_position_without_a_price_stops_new_trades(market, fault):
    old = held(market, "AAA")
    getattr(market, fault).add(old[0].contract.instrument_key)
    result = assess(market, Account(positions=old, halted=False), "CCC")
    unknown = {c.rule for c in result.blockers if c.state is RiskState.UNKNOWN}
    assert unknown == {RiskRule.DAILY_LOSS, RiskRule.DRAWDOWN}


# Drawdown


def test_ten_percent_below_the_peak_stops_until_the_owner_accepts_it(market):
    peak = EquityMark(at=market.end - timedelta(days=5), equity=56_00_000)
    account = Account(marks=(peak,), halted=False)
    assert [c.rule for c in assess(market, account).blockers] == [RiskRule.DRAWDOWN]
    accepted = account.model_copy(update={"drawdown_reset_at": market.end - timedelta(hours=1)})
    assert assess(market, accepted).allowed


def test_limits_shrink_with_losses_but_do_not_grow_with_profits(market):
    rules = manager(stop_slippage_pct=0, **WIDE)
    down = Account(positions=(loss(market, 4_00_000, hours=48),), halted=False)
    assert assess(market, down, rules=rules).risk == 46_000
    up = Account(positions=(loss(market, -4_00_000, hours=48),), halted=False)
    assert assess(market, up, rules=rules).risk == 50_000


# Exposure


def test_one_position_per_stock(market):
    result = assess(market, Account(positions=held(market, "AAA"), halted=False), kind="PE")
    assert RiskRule.STOCK_EXPOSURE in {c.rule for c in result.blockers}


def test_open_risk_and_a_stop_raised_to_the_entry(market):
    rules = manager(max_open_risk_pct=1, stop_slippage_pct=0, **WIDE)
    risky = held(market, "CCC", quantity=4500)
    assert assess(market, Account(positions=risky, halted=False), rules=rules).risk == 5_000
    safe = [risky[0].model_copy(update={"stop_loss": 55.0})]
    assert assess(market, Account(positions=safe, halted=False), rules=rules).risk == 50_000


def test_sector_limit(market):
    account = Account(positions=held(market, "BBB", quantity=9_600), halted=False)
    same = check(assess(market, account, "AAA"), RiskRule.SECTOR_EXPOSURE)
    assert same.max_lots == 4  # Rs 20,000 left of Rs 5 lakh
    assert check(assess(market, account, "CCC"), RiskRule.SECTOR_EXPOSURE).max_lots == 100


def test_an_unknown_sector_counts_against_every_sector(market):
    rules = PortfolioRiskManager(CONFIG, {"CCC": "auto"})
    account = Account(positions=held(market, "BBB", quantity=9_600), halted=False)
    known = check(assess(market, account, "CCC", rules=rules), RiskRule.SECTOR_EXPOSURE)
    unknown = check(assess(market, account, "AAA", rules=rules), RiskRule.SECTOR_EXPOSURE)
    assert known.max_lots == unknown.max_lots == 4
    assert unknown.state is RiskState.UNKNOWN and not unknown.blocks


def test_stocks_that_move_together_share_a_limit():
    market = Markets({"AAA": 1, "CCC": 1, "DDD": 2})
    account = Account(positions=held(market, "AAA", quantity=9_600), halted=False)
    twin = check(assess(market, account, "CCC"), RiskRule.CORRELATED_EXPOSURE)
    assert twin.max_lots == 4 and "AAA" in twin.detail
    opposite = check(assess(market, account, "CCC", "PE"), RiskRule.CORRELATED_EXPOSURE)
    unrelated = check(assess(market, account, "DDD"), RiskRule.CORRELATED_EXPOSURE)
    assert opposite.max_lots == unrelated.max_lots == 100


def test_too_little_history_counts_as_moving_together():
    market = Markets(days=20)
    account = Account(positions=held(market, "AAA", quantity=9_600), halted=False)
    found = check(assess(market, account, "CCC"), RiskRule.CORRELATED_EXPOSURE)
    assert found.max_lots == 4 and found.state is RiskState.UNKNOWN


def test_stress_limit_counts_open_positions(market):
    wide = WIDE | {"max_stress_loss_pct": 5}
    rules = manager(**wide)
    alone = check(assess(market, rules=rules), RiskRule.STRESS_LOSS)
    account = Account(positions=held(market, "CCC", quantity=3000), halted=False)
    joined = check(assess(market, account, rules=rules), RiskRule.STRESS_LOSS)
    assert 0 < joined.max_lots < alone.max_lots


# Look-ahead, review, settings


def test_later_fills_and_marks_are_not_seen(market):
    at = market.end - timedelta(hours=3)
    late = held(market, "AAA", "BBB")
    mark = EquityMark(at=market.end, equity=1.0)
    account = Account(positions=late, marks=(mark,), halted=False)
    assert assess(market, account, at=at) == assess(market, EMPTY, at=at)


def test_review_adds_up_the_account(market):
    sold = market.end - timedelta(minutes=30)
    first = position(market, "AAA", quantity=1000, exits=[(400, 60.0, sold)])
    second = position(market, "CCC", "PE", quantity=500, stop=45.0)
    market.prices[first.contract.instrument_key] = 55.0
    market.prices[second.contract.instrument_key] = 48.0
    account = Account(positions=(first, second), halted=False)
    risk = manager(stop_slippage_pct=0).review(market.end, market, account)
    # +4,000 taken, +3,000 and -1,000 open.
    assert risk.equity == 50_06_000 and risk.day_pnl == 6_000 and risk.day_low_pnl == 0
    assert risk.cash == 50_00_000 - 50_000 - 25_000 + 24_000
    assert risk.premium_deployed == 30_000 + 25_000
    assert risk.premium_at_risk == 600 * 10 + 500 * 5
    assert risk.by_stock == {"AAA": 30_000, "CCC": 25_000}
    assert risk.by_sector == {"it": 30_000, "auto": 25_000}
    assert {s.name for s in risk.scenarios} == set(CONFIG.scenarios) and not risk.warnings


def test_review_without_a_price_says_unknown(market):
    old = held(market, "AAA")
    market.stale.add(old[0].contract.instrument_key)
    risk = manager().review(market.end, market, Account(positions=old, halted=False))
    assert (risk.equity, risk.day_pnl, risk.drawdown_pct) == (None, None, None)
    assert any("no usable price" in w for w in risk.warnings)
    # It might be worth nothing, so the scenarios count all of what was paid.
    assert all(s.pnl == -50_000 and s.assumed_total_loss == ("AAA",) for s in risk.scenarios)


def test_review_reports_a_limit_that_was_passed(market):
    old = held(market, "AAA", quantity=6000)
    risk = manager().review(market.end, market, Account(positions=old, halted=False))
    assert any("premium in AAA is Rs 3,00,000" in w for w in risk.warnings)


def test_settings_that_contradict_each_other_are_refused():
    with pytest.raises(ValidationError, match="daily loss"):
        manager(risk_per_trade_pct=3)
    with pytest.raises(ValidationError):
        manager(max_open_positions=0)


def test_the_sector_grouping_is_found():
    assert (CONFIG_DIR / "sector.yaml").exists()
    assert load_sectors()["TCS"] == "it"


def test_indian_grouping():
    assert [rupees(x) for x in (0, 999, 1000, 1234567, -50000, -0.2)] == [
        "Rs 0", "Rs 999", "Rs 1,000", "Rs 12,34,567", "-Rs 50,000", "Rs 0",
    ]  # fmt: skip
