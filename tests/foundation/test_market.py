from datetime import datetime, timedelta

import pytest

from falcon.contracts import DataStatus, EvidenceEngine, MarketData, Timeframe, Universe
from falcon.core.clock import IST, bar_close
from falcon.core.registry import ENGINE_PACKAGES, engines
from falcon.testing import FakeMarket

MARKET = FakeMarket(days=10)
KEY = MARKET.stock.instrument_key


def test_follows_the_interfaces():
    assert isinstance(MARKET, MarketData) and isinstance(MARKET, Universe)


@pytest.mark.parametrize("tf", list(Timeframe))
def test_candles_are_closed_ordered_and_stable(tf):
    as_of = MARKET.end - timedelta(days=1, minutes=93)
    before = MARKET.candles(KEY, tf, as_of, 10_000)
    assert before and all(bar_close(c.start, tf) <= as_of for c in before)
    assert list(before) == sorted(before, key=lambda c: c.start)
    later = MARKET.candles(KEY, tf, MARKET.end, 10_000)
    assert tuple(later[: len(before)]) == tuple(before)


def test_four_hour_bars_follow_the_session():
    start = datetime(2026, 12, 24, 13, 15, tzinfo=IST)
    assert bar_close(start, Timeframe.H4) == datetime(2026, 12, 24, 15, 30, tzinfo=IST)


def test_chain_prices_obey_put_call_parity_direction():
    chain = MARKET.chain("TESTCO", MARKET.expiry, MARKET.end)
    calls = [leg for leg in chain.legs if leg.contract.kind == "CE"]
    prices = [leg.quote.ltp for leg in sorted(calls, key=lambda leg: leg.contract.strike)]
    assert prices == sorted(prices, reverse=True)
    assert all(0 <= leg.greeks.delta <= 1 for leg in calls)


def test_failure_modes_are_available():
    empty = FakeMarket(days=5, missing=frozenset({"candles", "quote", "chain"}))
    assert empty.candles(KEY, Timeframe.M5, empty.end, 5) == ()
    assert empty.quote(KEY, empty.end) is None
    old = FakeMarket(days=5, stale_minutes=30).quote(KEY, MARKET.end)
    assert old.provenance.status is DataStatus.STALE


def test_every_registered_engine_follows_the_interface_and_survives_missing_data():
    """Runs for each piece as soon as it exposes ENGINE; nothing to add here."""
    good = FakeMarket(days=60)
    empty = FakeMarket(days=60, missing=frozenset({"candles", "quote", "chain"}))
    for name, engine in engines().items():
        assert name in ENGINE_PACKAGES
        assert isinstance(engine, EvidenceEngine)
        for market in (good, empty):
            result = engine.evaluate(market.stock, market.end, market, market)
            assert {e.component for e in result} == set(engine.components), name
            assert all(e.as_of == market.end and e.symbol == "TESTCO" for e in result), name
        assert all(e.status is not DataStatus.VALID for e in result), name


@pytest.mark.parametrize("growth", [0.02, -0.02])
def test_futures_have_open_interest(growth):
    market = FakeMarket(days=10, oi_growth=growth)
    future = next(c for c in market.contracts("TESTCO", market.end.date()) if c.kind == "FUT")
    bars = market.candles(future.instrument_key, Timeframe.D1, market.end, 10)
    assert len(bars) == 10 and (bars[-1].oi > bars[0].oi) == (growth > 0)
    quote = market.quote(future.instrument_key, market.end)
    assert quote.oi == pytest.approx(bars[-1].oi) and quote.ltp == pytest.approx(bars[-1].close)
