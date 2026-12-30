from datetime import date, timedelta

import pytest
from results_helpers import END, STOCK, ist, item, market, quarter

from falcon.contracts import Bias, DataStatus
from falcon.core.config import load as load_config
from falcon.fundamentals import ENGINE, reports
from falcon.fundamentals.config import FundamentalsConfig
from falcon.fundamentals.reaction import reaction
from falcon.testing import FakeMarket

SEEN = ist(date(2027, 1, 13), 8)
BEFORE = ist(date(2027, 1, 12), 20)
NOW = ist(date(2027, 1, 14), 11)
OLD = ist(date(2026, 12, 30), 8)
CHECKED = {("results", "TESTCO"): ist(date(2027, 1, 14), 8)}


def books(revenue=1200, profit=140, seen=SEEN, before=BEFORE):
    return [
        quarter(date(2025, 12, 31), 1000, 100, OLD),
        quarter(date(2026, 9, 30), 1100, 110, OLD),
        quarter(END, revenue, profit, seen, before),
    ]


def judge(jump=0.05, items=None, now=NOW, checked=CHECKED, **more):
    data = market(jump, items=books() if items is None else items, checked=checked, **more)
    (found,) = ENGINE.evaluate(STOCK, now, data, data)
    return found


def test_good_results_that_the_market_likes():
    found = judge()
    assert (found.status, found.bias) == (DataStatus.VALID, Bias.BULLISH)
    assert 0 < found.strength <= 1
    assert found.metrics["profit_growth_pct"] == 40 and found.metrics["margin"] == "IMPROVED"
    assert "NIFTY's move is unknown" in found.warnings[0]
    assert found.metrics["surprise"] == "UNKNOWN" and "ebitda" in found.metrics["unknown"]


def test_bad_results_that_the_market_dislikes():
    found = judge(-0.05, books(900, 60))
    assert found.bias is Bias.BEARISH and found.strength > 0 and "above" in found.invalidation[0]


@pytest.mark.parametrize("jump", [-0.05, 0.0])
def test_good_results_alone_are_not_enough(jump):
    found = judge(jump)
    assert (found.status, found.bias, found.strength) == (DataStatus.VALID, Bias.NEUTRAL, 0)


def test_results_get_old():
    checked = {("results", "TESTCO"): ist(date(2027, 1, 28), 8)}
    week = {("results", "TESTCO"): ist(date(2027, 1, 20), 8)}
    fresh, old = judge(), judge(now=ist(date(2027, 1, 28), 11), checked=checked)
    middle = judge(now=ist(date(2027, 1, 20), 11), checked=week)
    assert old.bias is Bias.NEUTRAL and "in the price" in old.reasons[-1]
    assert fresh.strength > middle.strength


def test_no_look_ahead():
    """Before the results were seen, nothing of them shows."""
    checked = {("results", "TESTCO"): OLD}
    early = judge(now=BEFORE, checked=checked)
    assert early.metrics["quarter"] == "2026-09-30" and early.strength is None


@pytest.mark.parametrize(
    ("change", "status", "why"),
    [
        ({"checked": {}}, DataStatus.UNKNOWN, "not been looked up"),
        ({"items": []}, DataStatus.UNKNOWN, "no quarterly results"),
        ({"items": books()[1:]}, DataStatus.UNKNOWN, "year before"),
        ({"items": books(before=None)}, DataStatus.UNKNOWN, "Nobody recorded"),
        ({"items": books(before=OLD)}, DataStatus.UNKNOWN, "Nobody recorded"),
        ({"checked": {("results", "TESTCO"): OLD}}, DataStatus.STALE, "last looked up"),
        ({"missing": frozenset({"candles"})}, DataStatus.UNKNOWN, "price is unknown"),
        ({"now": ist(date(2027, 1, 13), 9)}, DataStatus.UNKNOWN, "not traded since"),
    ],
)
def test_what_is_missing_stays_unknown(change, status, why):
    if "now" in change:
        change = change | {"checked": {("results", "TESTCO"): SEEN}}
    found = judge(**change)
    assert found.status is status and found.strength is None and why in found.warnings[0]


def test_overdue_results_are_stale():
    items = books()[:2]
    now = ist(date(2027, 2, 26), 11)
    found = judge(items=items, now=now, checked={("results", "TESTCO"): now})
    assert found.status is DataStatus.STALE and "due by 14 Feb 2027" in found.warnings[0]


def test_the_owners_date_replaces_the_guess():
    payload = {"type": "results", "date": "2027-01-12"}
    told = item("announcement", "results|2027-01-12", payload, OLD)
    found = judge(items=[*books(before=None), told])
    assert found.bias is Bias.BULLISH


def test_an_estimate_gives_a_surprise():
    note = {"period": str(END), "field": "estimate_net_profit", "value": 200}
    found = judge(items=[*books(), item("result_note", "n", note, SEEN)])
    assert found.metrics["surprise"] == "NEGATIVE" and found.bias is not Bias.BULLISH


def test_a_loss_and_the_two_bases():
    items = [quarter(date(2025, 12, 31), 1000, -50, OLD), quarter(END, 1000, 50, SEEN, BEFORE)]
    found = judge(items=items)
    assert found.metrics["profit_growth_pct"] is None and found.bias is Bias.BULLISH
    items[0] = quarter(date(2025, 12, 31), 1000, 100, OLD, basis="standalone")
    assert judge(items=items).status is DataStatus.UNKNOWN


def test_pending_results_and_deadlines():
    cfg = FundamentalsConfig()
    data = market(items=books()[:2])
    known = reports.read(data, "TESTCO", NOW)
    assert reports.pending(known, data, NOW, date(2026, 12, 31), cfg) is None
    assert reports.pending(known, data, NOW, date(2027, 1, 1), cfg) == (END, date(2027, 2, 14))
    assert reports.deadline(date(2026, 3, 31), None, cfg) == date(2026, 5, 30)


def test_the_reaction_is_measured_against_nifty():
    class Both(FakeMarket):
        def candles(self, key, timeframe, as_of, limit):
            return super().candles(self.stock.instrument_key, timeframe, as_of, limit)

    now = ist(date(2026, 12, 23), 11)
    start = now - timedelta(days=1)
    found = reaction(Both(), "NSE_EQ|TESTCO", start, start, now, 20)
    assert found.against_market and found.move_pct == pytest.approx(0)


def test_the_file_matches_the_defaults():
    assert load_config("fundamentals", FundamentalsConfig) == FundamentalsConfig()
