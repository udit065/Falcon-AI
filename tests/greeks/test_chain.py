import importlib.util
import math
from pathlib import Path

import pytest

from falcon.contracts import Greeks, OptionType
from falcon.greeks.chain import analyse, cross_check, forecast_check
from falcon.greeks.config import GreeksConfig
from falcon.greeks.pricing import greeks, years_to_expiry
from falcon.testing import FakeMarket

_spec = importlib.util.spec_from_file_location(
    "greeks_market", Path(__file__).with_name("market.py")
)
helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(helpers)
Altered, at_iv, at_price, requote = (
    helpers.Altered, helpers.at_iv, helpers.at_price, helpers.requote,
)  # fmt: skip

CONFIG = GreeksConfig()
CE, PE = OptionType.CE, OptionType.PE


def run(market, config=CONFIG):
    return analyse(market.chain("TESTCO", market.expiry, market.end), market.end, config)


def test_recovers_the_volatility_and_greeks_behind_the_prices():
    market = FakeMarket()
    result = run(market)
    source = {
        (leg.contract.strike, leg.contract.kind): leg.greeks
        for leg in market.chain("TESTCO", market.expiry, market.end).legs
    }
    near = [k for k in result.legs if abs(k[0] / result.spot - 1) < 0.06]
    assert len(near) >= 8
    for k in near:
        ours, true = result.legs[k].greeks, source[k[0], k[1].value]
        assert ours.iv == pytest.approx(0.25, abs=0.002)
        assert ours.delta == pytest.approx(true.delta, abs=0.003)
        assert ours.theta == pytest.approx(true.theta, rel=0.02)
    assert result.effective_spot == pytest.approx(result.spot, rel=1e-3)


def test_an_expected_dividend_does_not_distort_volatility():
    """Options priced for a stock that will pay 2% before expiry."""
    market = Altered(lambda leg, _, chain: at_iv(leg, chain, 0.3, spot=chain.spot * 0.98))
    result = run(market)
    assert result.effective_spot == pytest.approx(result.spot * 0.98, rel=1e-4)
    k = result.by_delta(CE, 0.5)
    assert result.iv(k) == pytest.approx(0.3, abs=1e-3)
    assert result.iv((k[0], PE)) == pytest.approx(0.3, abs=1e-3)


def test_stock_and_option_prices_that_disagree_are_refused():
    market = Altered(lambda leg, _, chain: at_iv(leg, chain, 0.3, spot=chain.spot * 0.9))
    assert "disagree" in run(market)


def test_the_last_traded_price_never_replaces_a_missing_quote():
    market = Altered(lambda leg, *_: requote(leg, bid=None))
    assert isinstance(run(market), str)


@pytest.mark.parametrize("changes", [{"bid": 100.0, "ask": 50.0}, {"bid": 1.0, "ask": 500.0}])
def test_crossed_and_very_wide_quotes_are_skipped(changes):
    target = FakeMarket().chain("TESTCO", FakeMarket().expiry, FakeMarket().end).legs[20].contract

    def change(leg, *_):
        return requote(leg, **changes) if leg.contract == target else leg

    result = run(Altered(change))
    assert (target.strike, OptionType(target.kind)) not in result.legs
    assert "two-sided" in result.skipped[target.trading_symbol]


def test_of_duplicate_legs_the_newest_counts():
    market = FakeMarket()
    chain = market.chain("TESTCO", market.expiry, market.end)
    leg = next(x for x in chain.legs if x.contract.kind == "CE" and x.contract.strike == 860)
    older = leg.quote.provenance.model_copy(
        update={"data_ts": leg.quote.provenance.data_ts.replace(minute=25)}
    )
    old = requote(leg, bid=1.0, ask=1.05, provenance=older)
    for legs in ((*chain.legs, old), (old, *chain.legs)):
        result = analyse(chain.model_copy(update={"legs": legs}), market.end, CONFIG)
        assert result.legs[860, CE].quote == leg.quote


def feed(leg, iv_factor):
    g = leg.greeks
    return leg.model_copy(
        update={
            "greeks": Greeks(
                iv=g.iv * iv_factor, delta=g.delta, gamma=g.gamma, theta=g.theta, vega=g.vega,
                origin="exchange_feed",
            )
        }
    )  # fmt: skip


def test_plausible_exchange_greeks_are_kept_and_others_replaced():
    good = run(Altered(lambda leg, *_: feed(leg, 1.02)))
    k = good.by_delta(CE, 0.5)
    assert good.legs[k].greeks.origin == "exchange_feed"
    # For example an IV sent as 25 instead of 0.25.
    bad = run(Altered(lambda leg, *_: feed(leg, 100)))
    assert bad.legs[k].greeks.origin == "model"
    assert any("disagree" in w for w in bad.warnings)


def test_decay_includes_interest_even_when_exchange_greeks_are_kept():
    """Upstox's theta, found on real data, is the one for a zero interest rate."""

    def zero_rate(leg, _, chain):
        c = leg.contract
        years = years_to_expiry(c.expiry, chain.provenance.data_ts)
        g = greeks(OptionType(c.kind), chain.spot, c.strike, years, 1e-9, 0.25)
        return leg.model_copy(update={"greeks": g.model_copy(update={"origin": "exchange_feed"})})

    market = Altered(zero_rate)
    raw = market.chain("TESTCO", market.expiry, market.end)
    result = run(market)
    for kind in OptionType:
        k = result.by_delta(kind, 0.5)
        feed, ours = raw.leg(*k).greeks, result.legs[k].greeks
        model = greeks(kind, result.effective_spot, k[0], result.years, result.rate, result.iv(k))
        assert ours.origin == "exchange_feed" and ours.delta == feed.delta
        assert ours.theta == pytest.approx(model.theta)
        assert (abs(feed.theta) < abs(ours.theta)) == (kind is CE)
        assert abs(feed.theta / ours.theta - 1) > 0.08


def smile(leg, chain):
    return 0.25 + 0.8 * math.log(leg.contract.strike / chain.spot) ** 2


def test_model_agrees_with_a_market_that_has_a_smile():
    result = run(Altered(lambda leg, _, chain: at_iv(leg, chain, smile(leg, chain))))
    check = cross_check(result)
    assert check.legs >= 3 and check.median_error_pct < 1.5 and check.inside_spread > 0.5


def test_model_check_can_fail():
    """Every second strike is mispriced by a third, which no smooth volatility explains."""

    def change(leg, _, chain):
        odd = round(leg.contract.strike / 20) % 2
        return at_iv(leg, chain, 0.25 * (1.35 if odd else 1))

    check = cross_check(run(Altered(change)))
    assert check.median_error_pct > CONFIG.max_model_error_pct and check.inside_spread < 0.5


def test_forecast_of_later_premiums():
    from datetime import timedelta

    market = FakeMarket()
    early = market.end - timedelta(hours=3)
    before = analyse(market.chain("TESTCO", market.expiry, early), early, CONFIG)
    now = run(market)
    assert before.spot != now.spot
    assert forecast_check(before, now).median_error_pct < 0.1

    crushed = run(Altered(lambda leg, _, chain: at_iv(leg, chain, 0.15)))
    assert forecast_check(before, crushed).median_error_pct > 10
