from datetime import datetime, timedelta

import pytest

from falcon.contracts import DataStatus, Provenance, Timeframe
from falcon.core.clock import IST
from falcon.greeks.freshness import data_status
from falcon.greeks.volatility import historical_volatility, iv_percentile, iv_rank
from falcon.testing import FakeMarket

MARKET = FakeMarket(days=90, volatility=0.3, seed=3)
DAILY = MARKET.candles(MARKET.stock.instrument_key, Timeframe.D1, MARKET.end, 90)


def hv(candles, days=20, as_of=MARKET.end):
    return historical_volatility(candles, days, 0.35, as_of)


def test_historical_volatility_finds_the_true_value():
    assert hv(DAILY, 80) == pytest.approx(0.3, rel=0.2)


def test_repeated_candles_change_nothing():
    assert hv([*DAILY, *DAILY[-5:]]) == hv(DAILY)


def test_bad_history_is_unknown():
    assert hv(DAILY[:10]) is None
    assert hv([]) is None
    assert hv(DAILY, as_of=MARKET.end + timedelta(days=9)) is None  # too old
    assert hv([*DAILY[:-15], *DAILY[-5:]]) is None  # a hole
    split = [
        c.model_copy(update={k: getattr(c, k) / 2 for k in ("open", "high", "low", "close")})
        for c in DAILY[-5:]
    ]
    assert hv([*DAILY[:-5], *split]) is None


def test_a_crash_during_the_session_counts():
    first = DAILY[-5]
    crash = first.model_copy(update={"low": first.low / 2, "close": first.close / 2})
    after = [
        c.model_copy(update={k: getattr(c, k) / 2 for k in ("open", "high", "low", "close")})
        for c in DAILY[-4:]
    ]
    assert hv([*DAILY[:-5], crash, *after]) > 1


def test_rank_and_percentile():
    history = [0.20, 0.22, 0.24, 0.40]
    assert iv_rank(history, 0.30, 4) == pytest.approx(50)
    assert iv_percentile(history, 0.30, 4) == 75
    assert iv_rank(history, 0.50, 4) == 100
    assert iv_rank(history, 0.30, 5) is None and iv_percentile(history, 0.30, 5) is None
    assert iv_rank([0.2] * 5, 0.2, 4) is None


@pytest.mark.parametrize(
    ("data", "now", "expected"),
    [
        ((24, 12, 0), (24, 12, 10), DataStatus.VALID),
        ((24, 12, 0), (24, 12, 20), DataStatus.STALE),
        ((24, 12, 10), (24, 12, 0), DataStatus.CONFLICTING),  # from the future
        ((24, 15, 30), (24, 21, 0), DataStatus.VALID),  # evening after the close
        ((24, 12, 0), (24, 21, 0), DataStatus.STALE),
        ((24, 15, 30), (25, 8, 0), DataStatus.VALID),  # before the next open
        ((25, 15, 30), (28, 8, 0), DataStatus.VALID),  # Friday close, Monday morning
        ((25, 15, 30), (28, 9, 40), DataStatus.STALE),  # Monday, trading
    ],
)
def test_freshness_follows_market_hours(data, now, expected):
    day, hour, minute = data
    stamp = datetime(2026, 12, day, hour, minute, tzinfo=IST)
    as_of = datetime(2026, 12, now[0], now[1], now[2], tzinfo=IST)
    provenance = Provenance(source="x", data_ts=stamp, received_ts=stamp)
    assert data_status(provenance, as_of, 15) is expected
