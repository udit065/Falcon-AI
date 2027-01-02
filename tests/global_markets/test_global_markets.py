from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

import httpx
import pytest

from falcon.contracts import Bias, DataStatus, ExternalItem, Provenance, Stock
from falcon.core.clock import IST
from falcon.core.db import create_all, make_engine, session_factory
from falcon.core.safety import assert_read_only_request
from falcon.data.config import DataConfig
from falcon.data.external import ExternalStore
from falcon.data.market import DbMarketData
from falcon.data.quality import QualityLog
from falcon.global_markets import GlobalMarketsEngine
from falcon.global_markets.config import Driver, load, load_sectors
from falcon.global_markets.readings import Problem, Reading
from falcon.global_markets.sources import (
    CLOSE,
    closes,
    ecb_deposit,
    fed_range,
    known_from,
    us_prices,
    us_yields,
)
from falcon.global_markets.web import PublicWeb, WebError, parse_xml
from falcon.testing import FakeMarket, WithExternal

CFG = load()
AS_OF = datetime(2026, 12, 30, 9, 30, tzinfo=IST)
LAST = date(2026, 12, 29)


def days(n: int, last: date = LAST) -> list[date]:
    out, day = [], last
    while len(out) < n:
        if day.weekday() < 5:
            out.append(day)
        day -= timedelta(days=1)
    return out[::-1]


def series(name: str, last_move: float, n: int = 60, last: date = LAST) -> list[ExternalItem]:
    """Quiet days of 0.5% up and down, then one move."""
    price, out = 100.0, []
    listed = days(n, last)
    for i, day in enumerate(listed):
        price *= 1 + (last_move if i == n - 1 else 0.005 * (-1) ** i)
        known = known_from(CFG.instruments[name], day, CFG.close_delay_minutes)
        out.append(
            ExternalItem(
                kind=CLOSE, key=f"{name}|{day}", disclosed=True,
                payload={"instrument": name, "day": str(day), "close": price},
                provenance=Provenance(source="made-up", data_ts=known, received_ts=known),
            )
        )  # fmt: skip
    return out


def figure(name: str, period: str, value: float, at: datetime = AS_OF) -> ExternalItem:
    return ExternalItem(
        kind="macro", key=f"{name}|{period}", disclosed=True,
        payload={"series": name, "period": period, "value": value},
        provenance=Provenance(source="made-up", data_ts=at, received_ts=at),
    )  # fmt: skip


def yields(last_move: float = 0.0) -> list[ExternalItem]:
    out = []
    for i, day in enumerate(days(60)):
        value = 4 + 0.02 * (i % 2) + (last_move if i == 59 else 0)
        out.append(figure("us_10y", str(day), value, datetime(day.year, day.month, day.day, 23,
                                                              30, tzinfo=UTC)))  # fmt: skip
    return out


def everything(**moves: float) -> list[ExternalItem]:
    out = yields()
    for name in CFG.instruments:
        out += series(name, moves.get(name, 0.0))
    return out


def evaluate(items, symbol="TCS", as_of=AS_OF, config=CFG):
    market = WithExternal(FakeMarket(symbol), items)
    engine = GlobalMarketsEngine(config, load_sectors())
    return engine.evaluate(market.stock, as_of, market, market)[0]


# The engine


def test_same_move_hits_stocks_differently():
    items = everything(brent=0.05)
    producer, refiner, airline = (evaluate(items, s) for s in ("ONGC", "BPCL", "INDIGO"))
    assert producer.bias is Bias.BULLISH
    assert refiner.bias is airline.bias is Bias.BEARISH
    assert any("Brent crude" in r and "hurts" in r for r in refiner.reasons)
    assert any("times its usual day" in w for w in refiner.warnings)
    assert refiner.invalidation


def test_us_technology_moves_it_stocks_most():
    items = everything(us_tech=-0.03, sp500=-0.02, dow=-0.02)
    it, unknown = evaluate(items, "TCS"), evaluate(items, "NOSECTOR")
    assert it.bias is Bias.BEARISH
    assert it.metrics["exposure_of"] == "it" and unknown.metrics["exposure_of"] == "market"
    assert it.metrics["score"] < unknown.metrics["score"]


def test_quiet_markets_give_no_direction():
    found = evaluate(everything())
    assert (found.status, found.bias) == (DataStatus.VALID, Bias.NEUTRAL)


def test_no_data_is_unknown_and_not_neutral():
    for market in (FakeMarket("TCS"), WithExternal(FakeMarket("TCS"))):
        found = GlobalMarketsEngine().evaluate(market.stock, AS_OF, market, market)[0]
        assert (found.status, found.strength) == (DataStatus.UNKNOWN, None)


def test_old_data_is_stale():
    found = evaluate(everything(), as_of=AS_OF + timedelta(days=8))
    assert found.status is DataStatus.STALE


def test_missing_driver_adds_nothing_and_is_named():
    items = [i for i in everything(sp500=0.03, dow=0.03) if i.payload.get("series") != "us_10y"]
    whole, part = evaluate(everything(sp500=0.03, dow=0.03)), evaluate(items)
    assert part.status is DataStatus.VALID
    assert "us_yields" in part.metrics["missing"]
    assert part.metrics["known_share"] == 0.85
    rest = whole.metrics["score"] - whole.metrics["parts"]["us_yields"]
    assert part.metrics["score"] == pytest.approx(rest, abs=1e-3)


def test_too_little_known_is_unknown():
    assert evaluate(series("us_tech", 0.03)).status is DataStatus.UNKNOWN


def test_an_impossible_price_is_not_used():
    found = GlobalMarketsEngine(CFG, load_sectors()).world(
        AS_OF, WithExternal(FakeMarket(), everything(brent=0.6))
    )
    assert found.drivers["crude"].status is DataStatus.CONFLICTING


def test_short_history_is_unknown():
    market = WithExternal(FakeMarket(), series("brent", 0.01, n=20))
    found = GlobalMarketsEngine(CFG, load_sectors()).world(AS_OF, market).drivers["crude"]
    assert isinstance(found, Problem) and found.status is DataStatus.UNKNOWN


def test_duplicate_items_change_nothing():
    items = everything(brent=0.05)
    assert evaluate(items + items, "BPCL") == evaluate(items, "BPCL")


def test_new_york_close_is_not_seen_before_it_happens():
    """The candle clock would call this day final at 15:30 IST, ten hours too early."""
    engine = GlobalMarketsEngine(CFG, load_sectors())
    market = WithExternal(FakeMarket(), everything(sp500=0.03, dow=0.03))
    evening = engine.world(datetime(2026, 12, 29, 20, 0, tzinfo=IST), market)
    night = engine.world(datetime(2026, 12, 30, 2, 59, tzinfo=IST), market)
    morning = engine.world(datetime(2026, 12, 30, 3, 1, tzinfo=IST), market)
    assert evening.drivers["us_equities"] == night.drivers["us_equities"]
    assert isinstance(morning.drivers["us_equities"], Reading)
    assert morning.drivers["us_equities"].move == pytest.approx(3)
    assert night.drivers["us_equities"].move < 1


def test_summer_time_is_followed():
    sp500 = CFG.instruments["sp500"]
    assert known_from(sp500, date(2026, 7, 1), 0).strftime("%d %H:%M") == "02 01:30"
    assert known_from(sp500, date(2026, 12, 1), 0).strftime("%d %H:%M") == "02 02:30"


def test_rate_change_and_inflation_are_context_only():
    rates = [figure("fed_upper", str(d), 4.0 if d < date(2026, 12, 28) else 3.75)
             for d in days(60)]  # fmt: skip
    cpi = [figure("us_cpi", m, v) for m, v in (("2025-10", 100.0), ("2025-11", 100.0),
                                               ("2026-10", 103.0), ("2026-11", 102.5))]  # fmt: skip
    plain, found = evaluate(everything()), evaluate(everything() + rates + cpi)
    assert any("went from 4% to 3.75%" in w for w in found.warnings)
    assert any("US inflation was 2.5% in November 2026, after 3.0%" in r for r in found.reasons)
    assert found.strength == plain.strength
    assert any("India's inflation" in m for m in found.metrics["missing"])


def test_coming_fed_decision_is_announced_in_indian_time():
    found = GlobalMarketsEngine(CFG, load_sectors()).world(
        datetime(2027, 1, 27, 10, 0, tzinfo=IST), WithExternal(FakeMarket())
    )
    assert found.events == ("The US Federal Reserve announces its rate at 28 Jan 00:30 IST.",)


def test_config_mistakes_are_refused():
    with pytest.raises(ValueError, match="either"):
        Driver(label="x")
    broken = CFG.model_dump(mode="json")
    broken["exposure"]["stocks"]["ONGC"]["crude"] = 0.9
    with pytest.raises(ValueError, match="add up to 1"):
        type(CFG).model_validate(broken)


def test_every_configured_group_and_stock_exists():
    sectors = load_sectors()
    assert set(CFG.exposure.sectors) <= set(sectors.sectors)
    assert set(CFG.exposure.stocks) <= set(sectors.by_symbol)


# Storage


def test_backfilled_closes_serve_the_past_and_macro_does_not():
    engine = make_engine("sqlite://")
    create_all(engine)
    config = DataConfig()
    store = ExternalStore(engine, config, QualityLog(session_factory(engine)), clock=lambda: AS_OF)
    items = everything(brent=0.05)
    first = store.save(CLOSE, None, [i for i in items if i.kind == CLOSE])
    store.save("macro", None, [i for i in items if i.kind == "macro"])
    again = store.save(CLOSE, None, [i for i in items if i.kind == CLOSE])
    assert first.new == 600 and again.new == 0
    data = DbMarketData(engine, config)
    world = GlobalMarketsEngine(CFG, load_sectors())
    now, before = world.world(AS_OF, data), world.world(AS_OF - timedelta(days=5), data)
    assert isinstance(now.drivers["us_yields"], Reading)
    assert isinstance(before.drivers["crude"], Reading)
    assert isinstance(before.drivers["us_yields"], Problem)
    stock = Stock(symbol="BPCL", instrument_key="NSE_EQ|BPCL")
    assert world.evaluate(stock, AS_OF, data, None)[0].bias is Bias.BEARISH


# Sources


class FakeUpstox:
    """Hourly and daily candles, answered by date as Upstox does, newest first."""

    def __init__(self, hours=(), days=()):
        self.rows, self.paths = {"hours": hours, "days": days}, []

    def get(self, path, params=None):
        assert_read_only_request("GET", path)
        self.paths.append(path)
        unit, _, last, first = path.split("/")[-4:]
        return {
            "candles": [
                row for row in reversed(self.rows[unit])
                if row is None or len(row) < 5 or first <= row[0][:10] <= last
            ]
        }  # fmt: skip


def bar(start: str, *prices) -> list:
    """Started at this time in India. One price stands for all four."""
    return [f"2026-{start}:00+05:30", *(prices * 4)[:4], 0, 0]


def dated(items) -> list:
    return [(i.payload["day"], i.payload["close"]) for i in items]


def test_closes_come_from_hourly_prices_and_skip_bad_rows():
    hours = [
        bar("12-23T20:00", 100, 101, 99, 100), bar("12-24T02:00", 101),
        bar("12-24T20:00", 101, 102, 100, 102), bar("12-25T02:00", 103),
        ["broken"], None, bar("12-25T02:00", None), bar("12-25T02:00", 0),
    ]  # fmt: skip
    client = FakeUpstox(hours)
    found = closes(client, CFG, "sp500", AS_OF)
    assert dated(found) == [("2026-12-23", 101), ("2026-12-24", 103)]
    assert client.paths == [
        "/v3/historical-candle/GLOBAL_INDEX%7C^GSPC/hours/1/2026-12-30/2026-10-12",
        "/v3/historical-candle/GLOBAL_INDEX%7C^GSPC/hours/1/2026-10-11/2026-08-22",
    ]
    assert closes(FakeUpstox(), CFG, "sp500", AS_OF) == []


def test_tokyo_has_the_day_on_which_it_traded():
    """Its daily candles are a trading day early, and Monday's has the weekend's date."""
    hours = [
        bar("12-25T05:30", 60493, 60500, 60400, 60445), bar("12-25T11:30", 60268),
        bar("12-27T10:30", 60245),
        bar("12-28T05:30", 60099, 60100, 60000, 60079), bar("12-28T11:30", 59946, 59947),
        bar("12-28T20:30", 59947),  # midnight in Tokyo
    ]  # fmt: skip
    daily = [bar("12-24T00:00", 60268), bar("12-27T00:00", 59946)]
    found = closes(FakeUpstox(hours, daily), CFG, "nikkei", AS_OF)
    assert dated(found) == [("2026-12-25", 60268), ("2026-12-28", 59947)]
    assert found[1].provenance.data_ts == datetime(2026, 12, 28, 12, 30, tzinfo=IST)


def test_a_close_is_never_seen_before_the_hour_of_its_price_ended():
    hours = [bar("12-24T20:00", 101, 102, 100, 102), bar("12-25T02:00", 103)]
    at = datetime(2026, 12, 25, 2, 45, tzinfo=IST)
    assert closes(FakeUpstox(hours), CFG, "sp500", at) == []
    (found,) = closes(FakeUpstox(hours), CFG, "sp500", datetime(2026, 12, 26, 3, tzinfo=IST))
    assert found.provenance.data_ts == datetime(2026, 12, 25, 3, tzinfo=IST)


def test_a_day_that_only_repeats_the_old_price_is_a_holiday():
    hours = [
        bar("12-24T20:00", 101, 102, 100, 102), bar("12-25T02:00", 103),
        bar("12-25T19:00", 103.5), bar("12-26T02:00", 103.5),
    ]  # fmt: skip
    assert dated(closes(FakeUpstox(hours), CFG, "sp500", AS_OF)) == [("2026-12-24", 103)]


def test_the_daily_candle_completes_last_night_only():
    """In the morning, the hours after midnight in India are not out yet."""
    hours = [
        bar("12-28T20:00", 100, 101, 99, 100), bar("12-29T02:00", 102),
        bar("12-29T20:00", 102, 104, 101, 103), bar("12-29T23:00", 103),
    ]  # fmt: skip
    daily = [bar("12-28T00:00", 999), bar("12-29T00:00", 105), bar("12-30T00:00", 106)]
    found = closes(FakeUpstox(hours, daily), CFG, "sp500", AS_OF)
    assert dated(found) == [("2026-12-28", 102), ("2026-12-29", 105)]
    assert found[1].provenance.data_ts == datetime(2026, 12, 30, 3, tzinfo=IST)
    # Without that candle the session waits; a price from before its end is not its close.
    assert dated(closes(FakeUpstox(hours), CFG, "sp500", AS_OF)) == [("2026-12-28", 102)]


def test_mondays_brent_starts_on_sunday_evening():
    hours = [
        bar("12-25T02:30", 88, 88.5, 87, 88), bar("12-28T04:30", 88.4, 89, 88, 88.5),
        bar("12-29T02:30", 88.2, 88.3, 88, 88.1), bar("12-29T04:30", 88.1, 88.4, 88, 88.3),
    ]  # fmt: skip
    daily = [bar("12-27T00:00", 88.18)]
    found = closes(FakeUpstox(hours, daily), CFG, "brent", AS_OF)
    assert dated(found) == [("2026-12-24", 88), ("2026-12-28", 88.1)]


def web(answer, **options) -> PublicWeb:
    return PublicWeb(transport=httpx.MockTransport(answer), sleep=lambda s: None, **options)


def bls(results) -> dict:
    return {"status": "REQUEST_SUCCEEDED", "message": [], "Results": results}


TREASURY = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns:d="http://schemas.microsoft.com/ado/2007/08/dataservices"
 xmlns:m="http://schemas.microsoft.com/ado/2007/08/dataservices/metadata"
 xmlns="http://www.w3.org/2005/Atom">
<entry><content type="application/xml"><m:properties>
<d:NEW_DATE m:type="Edm.DateTime">2026-12-29T00:00:00</d:NEW_DATE>
<d:BC_10YEAR m:type="Edm.Double">4.12</d:BC_10YEAR></m:properties></content></entry>
<entry><content type="application/xml"><m:properties>
<d:NEW_DATE m:type="Edm.DateTime">2026-12-28T00:00:00</d:NEW_DATE>
<d:BC_10YEAR m:null="true"/></m:properties></content></entry></feed>"""


def test_public_figures_are_read():
    seen = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        host = request.url.host
        if host == "home.treasury.gov":
            month = request.url.params["field_tdr_date_value_month"]
            return httpx.Response(200, text=TREASURY if month == "202612" else "<feed/>")
        if host == "markets.newyorkfed.org":
            row = {"effectiveDate": "2026-12-28", "percentRate": 3.6, "targetRateTo": 3.75}
            return httpx.Response(200, json={"refRates": [row, {"effectiveDate": "x"}]})
        if host == "api.bls.gov":
            rows = [{"year": "2026", "period": "M11", "value": "325.1"},
                    {"year": "2025", "period": "M10", "value": "-"},
                    {"year": "2025", "period": "M13", "value": "320"}]  # fmt: skip
            return httpx.Response(200, json=bls({"series": [{"data": rows}]}))
        rows = "x,2026-12-29,2.00\nx,2027-01-05,1.75\nx,2026-12-28,\n"
        return httpx.Response(200, text=f"KEY,TIME_PERIOD,OBS_VALUE\n{rows}")

    site = web(answer)
    ten = us_yields(site, CFG, AS_OF)
    assert [i.payload["value"] for i in ten] == [4.12]
    assert ten[0].provenance.data_ts.astimezone(IST).strftime("%d %H:%M") == "30 04:30"
    assert [i.payload["value"] for i in fed_range(site, CFG, AS_OF)] == [3.75]
    assert [i.payload["period"] for i in us_prices(site, CFG, AS_OF)] == ["2026-11"]
    assert [i.payload["period"] for i in ecb_deposit(site, CFG, AS_OF)] == ["2026-12-29"]
    assert all("authorization" not in r.headers for r in seen)
    assert {r.headers["user-agent"] for r in seen} == {"falcon-ai"}


def test_the_other_shape_of_the_bls_answer_is_read_too():
    body = bls([{"series": [{"data": [{"year": "2026", "period": "M11", "value": "1"}]}]}])
    assert len(us_prices(web(lambda r: httpx.Response(200, json=body)), CFG, AS_OF)) == 1


def test_web_reads_only_listed_sites_and_never_follows():
    never = web(lambda r: pytest.fail("no request may be made"))
    for url in ("http://api.bls.gov/x", "https://example.org/x", "https://api.bls.gov@example.org/x",
                "https://api.bls.gov:8443/x"):  # fmt: skip
        with pytest.raises(WebError, match="allowed"):
            never.text(url)
    away = httpx.Response(302, headers={"location": "https://example.org"})
    with pytest.raises(WebError, match="302"):
        web(lambda r: away).text("https://api.bls.gov/x")


def test_web_retries_only_what_can_get_better():
    calls = []

    def answer(request):
        calls.append(1)
        return httpx.Response(503 if len(calls) < 3 else 200, text="ok")

    assert web(answer).text("https://api.bls.gov/x") == "ok" and len(calls) == 3
    calls.clear()
    with pytest.raises(WebError, match="404"):
        web(lambda r: calls.append(1) or httpx.Response(404)).text("https://api.bls.gov/x")
    assert len(calls) == 1


def test_web_refuses_oversized_and_dangerous_answers():
    with pytest.raises(WebError, match="too large"):
        web(lambda r: httpx.Response(200, content=b"x" * 5_000_001)).text("https://api.bls.gov/x")
    with pytest.raises(WebError, match="document type"):
        parse_xml('<!DOCTYPE x [<!ENTITY a "b">]><x>&a;</x>')
    for body in ("{", json.dumps([1]), json.dumps(bls(5))):
        with pytest.raises(WebError):
            us_prices(web(lambda r, b=body: httpx.Response(200, text=b)), CFG, AS_OF)


def test_a_used_up_allowance_is_named():
    """As the bureau answered on 30 December 2026: status 200, and the reason in the text."""
    message = ["daily threshold reached"]
    body = {"status": "REQUEST_NOT_PROCESSED", "message": message, "Results": {}}
    with pytest.raises(WebError, match="daily threshold"):
        us_prices(web(lambda r: httpx.Response(200, json=body)), CFG, AS_OF)


def test_a_busy_site_is_left_alone_for_a_minute():
    waits, codes = [], iter((429, 503, 200))
    site = PublicWeb(
        transport=httpx.MockTransport(lambda r: httpx.Response(next(codes))), sleep=waits.append
    )
    site.text("https://api.bls.gov/x")
    assert waits == [60, 20]
