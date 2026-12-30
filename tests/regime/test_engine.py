import json
from datetime import date

import numpy as np
import pytest
from market_helpers import CLOSE, Market, compound, path, sessions

from falcon.contracts import Bias, Component, DataStatus
from falcon.core.clock import IST
from falcon.core.config import load
from falcon.core.registry import engines
from falcon.regime.config import RegimeConfig
from falcon.regime.engine import RegimeEngine
from falcon.regime.market import percentile, upcoming
from falcon.sector.config import SectorConfig

CFG = load("regime", RegimeConfig)
SECTORS = load("sector", SectorConfig)
NIFTY, BANK, VIX = SECTORS.benchmark, CFG.bank_index, CFG.vix
SYMBOLS = list(SECTORS.sector_by_symbol)
# Alternates between two levels, then ends in the middle.
CALM = np.array([14.0, 16.0] * 129 + [15.0, 15.0])


def market(drift=0.002, cyclical=0.0, defensive=0.0, edit=None, drop=()):
    closes = {VIX: CALM}
    for i, key in enumerate([NIFTY, BANK, CFG.midcap_index]):
        closes[key] = path(300, drift, seed=i)
    for i, (name, sector) in enumerate(SECTORS.sectors.items()):
        extra = cyclical if name in CFG.cyclical else defensive if name in CFG.defensive else 0
        if sector.index:
            closes[sector.index] = path(130, drift + extra, seed=50 + i)
        for j, symbol in enumerate(sector.stocks):
            closes[f"NSE_EQ|{symbol}"] = path(130, drift + extra, seed=1000 + 40 * i + j)
    for key, change in (edit or {}).items():
        closes[key] = change(closes[key])
    for key in drop:
        del closes[key]
    return Market(closes, SYMBOLS)


def run(m, as_of=CLOSE):
    (evidence,) = RegimeEngine(CFG, SECTORS).evaluate(m.listed[0], as_of, m, m)
    return evidence


@pytest.mark.parametrize(("drift", "bias"), [(0.003, Bias.BULLISH), (-0.003, Bias.BEARISH)])
def test_trending_market(drift, bias):
    e = run(market(drift))
    assert e.component is Component.REGIME and e.bias is bias and e.strength > 0.6
    assert e.metrics["labels"][0] == bias.value and e.invalidation
    assert e.metrics["volatility"] == "NORMAL" and e.metrics["event_driven"] is False
    assert e.metrics["breadth"]["counted"] == len(SYMBOLS)
    json.dumps(e.metrics)


def test_sideways_market():
    flat = {k: lambda c: np.array([1000.0, 1004.0] * 150) for k in (NIFTY, BANK)}
    e = run(market(0.0, edit=flat))
    assert e.bias is Bias.NEUTRAL and e.metrics["labels"][0] == "SIDEWAYS"


@pytest.mark.parametrize(("last", "name"), [(30.0, "HIGH"), (10.0, "LOW")])
def test_volatility(last, name):
    calm = run(market())
    e = run(market(edit={VIX: lambda c: np.array([*c[:-12], *np.linspace(15, last, 12)])}))
    assert e.metrics["volatility"] == name and f"{name} VOLATILITY" in e.metrics["labels"]
    expected = calm.strength * (CFG.high_volatility_factor if name == "HIGH" else 1)
    assert e.strength == pytest.approx(expected)


def test_without_vix_the_volatility_comes_from_nifty():
    def wild(c):
        out = c.copy()
        for i in range(-20, 0):
            out = compound(out, i, 0.02 if i % 2 else -0.02)
        return out

    e = run(market(drop=[VIX], edit={NIFTY: wild}))
    assert e.metrics["volatility_source"] == "NIFTY's own movement"
    assert e.metrics["volatility"] == "HIGH" and "vix" in e.metrics["missing_inputs"]
    assert any(VIX in w for w in e.warnings)


def test_risk_appetite():
    on = run(market(cyclical=0.004, defensive=-0.004))
    off = run(market(cyclical=-0.004, defensive=0.004))
    assert on.metrics["risk"] == "RISK-ON" and "RISK-ON" in on.metrics["labels"]
    assert off.metrics["risk"] == "RISK-OFF" and "RISK-OFF" in off.metrics["labels"]


def test_shock_is_event_driven_and_halves_the_strength():
    e = run(market(0.003, edit={NIFTY: lambda c: compound(c, -1, 0.04)}))
    assert "EVENT-DRIVEN" in e.metrics["labels"] and e.metrics["shocks"]
    assert e.strength <= CFG.event_factor
    e = run(market(edit={VIX: lambda c: np.array([*c[:-1], 19.0])}))
    assert e.metrics["shocks"] == ["India VIX rose 27%"]


def test_listed_events():
    assert upcoming(CFG, date(2026, 12, 3)) == ("RBI policy decision on 04 Dec",)
    assert upcoming(CFG, date(2026, 12, 4)) and upcoming(CFG, date(2026, 12, 7)) == ()
    assert upcoming(CFG, date(2027, 1, 29)) != ()  # Friday before the Monday budget.
    assert upcoming(CFG, date(2028, 1, 3)) is None


def test_a_missing_input_lowers_the_strength_and_is_named():
    full, part = run(market(0.003)), run(market(0.003, drop=[BANK]))
    assert part.strength < full.strength and "bank_nifty" in part.metrics["missing_inputs"]
    assert any(BANK in w for w in part.warnings)


def test_breadth_needs_most_of_the_stocks():
    gone = [f"NSE_EQ|{s}" for s in SYMBOLS[:100]]
    e = run(market(0.003, drop=gone))
    assert e.status is DataStatus.VALID and e.metrics["breadth"] is None
    assert {"breadth", "advance_decline"} <= set(e.metrics["missing_inputs"])


def test_no_nifty_no_answer():
    e = run(market(drop=[NIFTY]))
    assert e.status is DataStatus.UNKNOWN and e.strength is None


def test_yesterdays_market_is_stale():
    assert run(market(), CLOSE.replace(day=24, hour=11)).status is DataStatus.STALE


def test_past_answer_does_not_use_later_prices():
    m = market()
    past = sessions(6)[0]
    e = run(m, CLOSE.replace(day=past.day))
    changed = market(edit={NIFTY: lambda c: compound(c, -5, -0.2)})
    assert e == run(changed, CLOSE.replace(day=past.day))
    assert all(p.data_ts.astimezone(IST).date() <= past for p in e.provenance)


def test_percentile_of_a_flat_history_is_the_middle():
    assert percentile([5, 5, 5], 5) == 50 and percentile([1, 2, 3, 4], 9) == 100


def test_registry_finds_both():
    assert {"regime", "sector"} <= set(engines())
