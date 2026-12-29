import re
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from falcon.contracts import Contract, Stock
from falcon.core import safety
from falcon.core.safety import SafetyViolation

ROOT = Path(__file__).parents[2]


def test_live_trading_is_off():
    assert safety.LIVE_TRADING is False


@pytest.mark.parametrize("name", ["LIVE_TRADING", "REAL_ORDER_EXECUTION"])
def test_refuses_to_start_when_live_trading_is_requested(name):
    with pytest.raises(SafetyViolation):
        safety.assert_paper_only({name: "true"})
    safety.assert_paper_only({name: "FALSE"})
    safety.assert_paper_only({})


@pytest.mark.parametrize("symbol", ["NIFTY", "banknifty", "SENSEX", "India VIX"])
def test_indices_cannot_be_traded(symbol):
    with pytest.raises((SafetyViolation, ValidationError)):
        Stock(symbol=symbol, instrument_key="NSE_EQ|X")
    with pytest.raises((SafetyViolation, ValidationError)):
        Contract(
            instrument_key="NSE_FO|1", symbol=symbol, kind="CE", expiry=date(2027, 1, 25),
            strike=100, lot_size=1, tick_size=0.05, trading_symbol="X",
        )  # fmt: skip


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/v2/option/chain"),
        ("GET", "/v2/order/place"),
        ("GET", "/v3/order/place"),
        ("DELETE", "/v2/order/cancel"),
        ("GET", "/v2/portfolio/short-term-positions"),
        ("GET", "/v2/option/../order/place"),
        ("GET", "/v2/option/%2e%2e/order/place"),
    ],
)
def test_order_and_account_requests_are_refused(method, path):
    with pytest.raises(SafetyViolation):
        safety.assert_read_only_request(method, path)


def test_market_data_requests_are_allowed():
    safety.assert_read_only_request("GET", "/v2/option/chain?instrument_key=NSE_EQ%7CINE1")
    safety.assert_read_only_request("GET", "/v3/historical-candle/NSE_EQ%7CINE1/minutes/5/a/b")


def test_no_source_file_mentions_an_order_endpoint():
    """A tripwire, not a proof: the request check above is the actual barrier."""
    pattern = re.compile(r"order/(place|modify|cancel)|gtt/(place|modify)|api-hft\.upstox", re.I)
    hits = [
        str(p.relative_to(ROOT))
        for p in (ROOT / "falcon").rglob("*.py")
        if pattern.search(p.read_text(encoding="utf-8"))
    ]
    assert hits == []


def test_only_the_data_package_knows_the_upstox_address():
    hits = {
        p.relative_to(ROOT / "falcon").parts[0]
        for p in (ROOT / "falcon").rglob("*.py")
        if "api.upstox.com" in p.read_text(encoding="utf-8")
    }
    assert hits <= {"data"}
