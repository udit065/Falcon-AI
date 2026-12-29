import importlib.util
from datetime import timedelta
from pathlib import Path

import pytest

from falcon.contracts import Bias, DataStatus
from falcon.core.config import load
from falcon.greeks import GreeksEngine
from falcon.greeks.config import GreeksConfig
from falcon.testing import FakeMarket

_spec = importlib.util.spec_from_file_location(
    "greeks_market", Path(__file__).with_name("market.py")
)
helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(helpers)
Altered, at_iv, requote = helpers.Altered, helpers.at_iv, helpers.requote


def run(market, as_of=None, **config):
    as_of = as_of or market.end
    return GreeksEngine(GreeksConfig(**config)).evaluate(market.stock, as_of, market, market)[0]


def shift(ce_iv=0.25, pe_iv=0.25, ce_oi=1.0, pe_oi=1.0):
    """At the end, IV and OI jump from a steady 25% and a fixed OI."""

    def change(leg, at_end, chain):
        call = leg.contract.kind == "CE"
        iv, oi = ((ce_iv, ce_oi) if call else (pe_iv, pe_oi)) if at_end else (0.25, 1.0)
        # Out-of-the-money options carry the change, so put-call parity still holds.
        out = (leg.contract.strike >= chain.spot) == call
        other = (pe_iv if call else ce_iv) if at_end else 0.25
        return requote(at_iv(leg, chain, iv if out else other), oi=1e6 * oi)

    return Altered(change)


def test_config_file_matches_the_code_defaults():
    assert load("greeks", GreeksConfig) == GreeksConfig()


@pytest.mark.parametrize(
    ("market", "bias"),
    [
        (shift(ce_iv=0.28, ce_oi=1.2), Bias.BULLISH),  # calls bought
        (shift(pe_iv=0.22, pe_oi=1.2), Bias.BULLISH),  # puts sold
        (shift(pe_iv=0.28, pe_oi=1.2), Bias.BEARISH),  # puts bought
        (shift(ce_iv=0.22, ce_oi=1.2), Bias.BEARISH),  # calls sold
        (shift(), Bias.NEUTRAL),
        (shift(ce_iv=0.28, pe_iv=0.28, ce_oi=1.2, pe_oi=1.2), Bias.NEUTRAL),  # both sides
    ],
)
def test_direction_rules(market, bias):
    evidence = run(market)
    assert evidence.status is DataStatus.VALID and evidence.bias is bias
    assert (evidence.strength >= 0.2) == (bias is not Bias.NEUTRAL)
    assert evidence.reasons and evidence.invalidation


def test_iv_change_without_open_interest_change_is_not_positioning():
    assert run(shift(ce_iv=0.28)).metrics["flow"] == 0


def test_expensive_options_warn_but_give_no_direction():
    evidence = run(Altered(lambda leg, _, chain: at_iv(leg, chain, 0.6)))
    assert evidence.bias is Bias.NEUTRAL
    assert any("expensive" in w for w in evidence.warnings)


def test_metrics_cover_the_module():
    metrics = run(FakeMarket(days=90)).metrics
    assert metrics["iv_rank"] is not None and metrics["iv_percentile"] is not None
    assert metrics["hv"] and metrics["model_error_pct"] < 1
    atm = metrics["atm"]["CE"]
    assert {"intrinsic", "extrinsic", "time_value", "greeks", "premium_change"} <= set(atm)


def test_iv_history_is_unknown_until_long_enough():
    evidence = run(FakeMarket(days=30))
    assert evidence.metrics["iv_rank"] is None and evidence.metrics["iv_history_days"] == 29
    assert any("IV rank is UNKNOWN" in w for w in evidence.warnings)


def test_later_data_changes_nothing():
    market = FakeMarket(days=40)
    early = market.end - timedelta(days=1, hours=2)
    first = run(market, early)
    engine = GreeksEngine(GreeksConfig())
    engine.evaluate(market.stock, market.end, market, market)  # fills the cache with later days
    assert engine.evaluate(market.stock, early, market, market)[0] == first
    assert first.metrics["iv_history_days"] < 40


def test_missing_and_stale_data():
    for kind in ("chain", "candles"):
        assert run(FakeMarket(missing=frozenset({kind}))).status is DataStatus.UNKNOWN
    assert run(FakeMarket(stale_minutes=30)).status is DataStatus.STALE


def test_missing_open_interest_is_unknown():
    evidence = run(Altered(lambda leg, *_: requote(leg, oi=None)))
    assert evidence.status is DataStatus.UNKNOWN and "Open interest" in evidence.warnings[0]


def test_a_model_that_misses_the_market_is_conflicting():
    def change(leg, _, chain):
        odd = round(leg.contract.strike / 20) % 2
        return at_iv(leg, chain, 0.25 * (1.35 if odd else 1))

    assert run(Altered(change)).status is DataStatus.CONFLICTING


def test_close_to_expiry_is_unknown():
    market = FakeMarket(expiry=FakeMarket().end.date() + timedelta(days=2))
    assert run(market).status is DataStatus.UNKNOWN
