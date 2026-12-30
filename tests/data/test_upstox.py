import json
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from data_helpers import FUTURE, KEY, bar, candle_rows, day_bars, ist, transport

from falcon.contracts import Contract, DataStatus, Timeframe
from falcon.core.safety import SafetyViolation
from falcon.data import __main__ as cli
from falcon.data import upstox
from falcon.data.history import History
from falcon.data.ratelimit import RateLimiter
from falcon.data.upstox import (
    FEED,
    HISTORY,
    UpstoxAuthError,
    UpstoxClient,
    UpstoxError,
    UpstoxUnavailable,
)

TOKEN = "secret-token"
MON = date(2026, 12, 28)
EXPIRY = date(2027, 1, 25)


def client(box, handler):
    return UpstoxClient(
        box.config, box.log, token=TOKEN, transport=transport(handler), sleep=box.clock.sleep,
        clock=box.clock,
    )  # fmt: skip


def test_rate_limits_hold_in_every_window():
    t = [0.0]
    sent = []
    limits = ((50, 1), (500, 60), (2000, 1800))
    limiter = RateLimiter(
        limits, clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s + 1e-9)
    )
    for _ in range(4500):
        limiter.acquire()
        sent.append(t[0])
    for count, seconds in limits:
        assert all(b - a >= seconds - 1e-6 for a, b in zip(sent, sent[count:], strict=False)), (
            seconds
        )
    assert sent[49] == 0 and sent[-1] > 3600


def test_every_request_is_checked(box, monkeypatch):
    seen = []
    real = upstox.assert_read_only_request
    monkeypatch.setattr(
        upstox, "assert_read_only_request", lambda m, p: (seen.append((m, p)), real(m, p))
    )
    requested = []

    def handler(path, params):
        requested.append(path)
        return {}

    c = client(box, handler)
    c.history(KEY, Timeframe.M5, MON - timedelta(days=60), MON)
    c.today(KEY, Timeframe.D1)
    c.quotes([KEY])
    c.chain("TESTCO", KEY, EXPIRY, {})
    with pytest.raises(SafetyViolation):
        c.feed_url()
    assert len(seen) == len(requested) == 7 and {m for m, _ in seen} == {"GET"}
    with pytest.raises(SafetyViolation):
        c._get("/v2/order/" + "place")
    with pytest.raises(SafetyViolation):
        c._get("/v2/user/profile")
    assert len(requested) == 7


def test_only_one_place_sends_requests():
    folder = Path(upstox.__file__).parent
    senders = [p.name for p in folder.glob("*.py") if "httpx" in p.read_text(encoding="utf-8")]
    assert senders == ["upstox.py"]
    assert (folder / "upstox.py").read_text(encoding="utf-8").count("self._http.get(") == 1


def test_history_is_split_and_sorted(box):
    ranges = []
    bars = day_bars(MON)

    def handler(path, params):
        ranges.append(path.split("/")[-2:])
        return {"candles": candle_rows(bars) if str(MON) in path else []}

    got = client(box, handler).history(KEY, Timeframe.M5, MON - timedelta(days=60), MON)
    assert got == bars
    spans = [(date.fromisoformat(b), date.fromisoformat(a)) for a, b in ranges]
    assert len(spans) == 3 and all((b - a).days <= 27 for a, b in spans)
    assert all(b + timedelta(days=1) == c for (_, b), (c, _) in zip(spans, spans[1:], strict=False))


def test_daily_bars_start_at_the_open_and_bad_rows_are_dropped(box):
    rows = [
        ["2026-12-28T00:00:00+05:30", 10, 12, 9, 11, 500, 0],
        ["2026-12-24T00:00:00+05:30", 10, 5, 9, 11, 500, 0],
        ["2026-12-23T00:00:00+05:30", 0, 0, 0, 0, 0, 0],
        ["nonsense"],
    ]
    got = client(box, lambda *_: {"candles": rows}).history(KEY, Timeframe.D1, MON, MON)
    assert [c.start for c in got] == [ist(MON, 9, 15)] and got[0].oi is None
    assert box.issues() == {"INVALID": 3}


def test_quote_parsing(box):
    level = {"quantity": 0, "price": 0, "orders": 0}
    item = {
        "depth": {"buy": [{"quantity": 6917, "price": 52.05, "orders": 20}], "sell": [level]},
        "timestamp": "2026-12-28T10:00:00.099+05:30", "instrument_token": KEY,
        "last_price": 52.05, "volume": 24123697, "average_price": 52.56, "oi": 0,
    }  # fmt: skip
    broken = {**item, "instrument_token": "NSE_EQ|X", "last_price": 0}
    got = client(box, lambda *_: {"NSE_EQ:A": item, "NSE_EQ:B": broken}).quotes([KEY, "NSE_EQ|X"])
    assert list(got) == [KEY]
    quote = got[KEY]
    assert (quote.bid, quote.ask, quote.ask_qty, quote.oi) == (52.05, None, None, None)
    assert quote.provenance.data_ts.hour == 10 and quote.provenance.received_ts == box.clock()


def option(key, kind, strike):
    return Contract(
        instrument_key=key, symbol="TESTCO", kind=kind, expiry=EXPIRY, strike=strike,
        lot_size=500, tick_size=0.05, trading_symbol=key,
    )  # fmt: skip


def side(key, ltp=10.0, bid=9.9, ask=10.1, iv=50.78):
    return {
        "instrument_key": key,
        "market_data": {
            "ltp": ltp, "volume": 5, "oi": 750, "close_price": 9, "bid_price": bid,
            "bid_qty": 500, "ask_price": ask, "ask_qty": 500, "prev_oi": 1500,
        },
        "option_greeks": {
            "vega": 0.05, "theta": -1.2, "gamma": 0, "delta": 0.5, "iv": iv, "pop": 1,
        },
    }  # fmt: skip


def test_chain_parsing(box):
    data = [
        {
            "strike_price": 100, "underlying_spot_price": 101.5,
            "call_options": side("NSE_FO|1"), "put_options": side("NSE_FO|2", iv=0),
        },
        {
            "strike_price": 110, "underlying_spot_price": 101.5,
            "call_options": side("NSE_FO|3", ltp=0), "put_options": side("NSE_FO|4", bid=11),
        },
        {
            "strike_price": 120, "underlying_spot_price": 101.5,
            "call_options": side("NSE_FO|5"), "put_options": side("NSE_FO|6"),
        },
    ]  # fmt: skip
    known = {
        "NSE_FO|1": option("NSE_FO|1", "CE", 100), "NSE_FO|2": option("NSE_FO|2", "PE", 100),
        "NSE_FO|3": option("NSE_FO|3", "CE", 110), "NSE_FO|4": option("NSE_FO|4", "PE", 110),
        "NSE_FO|6": option("NSE_FO|6", "PE", 999),
    }  # fmt: skip
    chain = client(box, lambda *_: data).chain("TESTCO", KEY, EXPIRY, known)
    legs = {leg.contract.instrument_key: leg for leg in chain.legs}
    # 3 never traded, 5 is unknown, and 6 is stored with another strike.
    assert set(legs) == {"NSE_FO|1", "NSE_FO|2", "NSE_FO|4"} and chain.spot == 101.5
    assert legs["NSE_FO|1"].greeks.iv == pytest.approx(0.5078)
    assert legs["NSE_FO|1"].greeks.origin == "exchange_feed"
    assert legs["NSE_FO|2"].greeks is None
    assert legs["NSE_FO|4"].quote.provenance.status is DataStatus.CONFLICTING
    assert box.issues() == {"UNKNOWN_CONTRACT": 2}


def test_recovers_from_a_short_outage(box):
    answers = [
        httpx.ConnectError("down"), httpx.Response(503), httpx.Response(200, content="<html>"),
        httpx.Response(429, headers={"Retry-After": "7"}),
        {"candles": candle_rows([bar(ist(MON, 10))])},
    ]  # fmt: skip
    got = client(box, lambda *_: answers.pop(0)).history(KEY, Timeframe.M5, MON, MON)
    assert len(got) == 1 and box.clock.slept == [2, 4, 8, 7, 16]
    assert box.issues() == {"API_FAILURE": 4}


def test_gives_up_in_a_controlled_way(box):
    calls = []

    def handler(status):
        return lambda *_: calls.append(1) or httpx.Response(status, content=TOKEN)

    for status, error, tries in ((500, UpstoxUnavailable, 5), (400, UpstoxError, 1),
                                 (401, UpstoxAuthError, 1)):  # fmt: skip
        calls.clear()
        with pytest.raises(error) as caught:
            client(box, handler(status)).today(KEY, Timeframe.M5)
        assert len(calls) == tries and TOKEN not in str(caught.value)


def test_works_without_a_visible_token(box, monkeypatch):
    """A proxy may add the token on the way, so its absence is only an error on a refusal."""
    monkeypatch.delenv("UPSTOX_ANALYTICS_TOKEN", raising=False)
    seen = []

    def make(status):
        def respond(request):
            seen.append("authorization" in request.headers)
            return httpx.Response(status, json={"status": "success", "data": {"candles": []}})

        return UpstoxClient(box.config, box.log, transport=httpx.MockTransport(respond))

    assert make(200).today(KEY, Timeframe.M5) == [] and seen == [False]
    with pytest.raises(UpstoxAuthError, match="No token was found"):
        make(401).today(KEY, Timeframe.M5)


@pytest.mark.parametrize(
    "url",
    [
        "wss://evil.example/feed/market-data-feed", "ws://x.upstox.com/market-data-feed",
        "wss://x.upstox.com/feed/portfolio-stream-feed", "wss://upstox.com.evil.example/market-data-feed",
    ],
)  # fmt: skip
def test_feed_address_must_be_the_market_feed(box, url):
    with pytest.raises(SafetyViolation):
        client(box, lambda *_: {"authorized_redirect_uri": url}).feed_url()


# History


class Exchange:
    """Answers history requests from a dict of bars, scaled by `factor`."""

    def __init__(self, days):
        # From August to early December 2026, stocks stopped trading at 15:15.
        autumn = (date(2026, 8, 3), date(2026, 12, 7))
        self.days = {d: day_bars(d, 0, 72 if autumn[0] <= d < autumn[1] else 75) for d in days}
        self.factor = 1.0
        self.requests = []
        self.fail_after = None
        self.empty = set()

    def __call__(self, path, params):
        self.requests.append(path)
        if self.fail_after is not None and len(self.requests) > self.fail_after:
            return httpx.Response(400, content=json.dumps({}))
        parts = path.split("/")
        if "intraday" in path:
            wanted = [MON]
        else:
            last, first = (date.fromisoformat(p) for p in parts[-2:])
            wanted = [d for d in self.days if first <= d <= last]
        if "minutes" in path:
            bars = [b for d in wanted for b in self.days.get(d, []) if d not in self.empty]
        else:
            bars = [bar(ist(d, 9, 15)) for d in wanted if d in self.days]
        return {
            "candles": [
                [r[0], *(v * self.factor for v in r[1:5]), *r[5:]] for r in candle_rows(bars)
            ]
        }


WEEKDAYS = [MON - timedelta(days=n) for n in range(200, -1, -1)]
WEEKDAYS = [d for d in WEEKDAYS if d.weekday() < 5]


def history(box, exchange):
    return History(client(box, exchange), box.store, box.config, box.log, box.clock)


def test_history_loads_once_and_then_only_the_end(box):
    exchange = Exchange(WEEKDAYS)
    h = history(box, exchange)
    first = h.update(KEY, Timeframe.M5)
    assert first.new > 9000 and len(exchange.requests) == 8
    exchange.requests.clear()
    second = h.update(KEY, Timeframe.M5)
    assert (second.new, second.changed) == (0, 0) and len(exchange.requests) == 2


def test_an_interrupted_download_continues(box):
    exchange = Exchange(WEEKDAYS)
    exchange.fail_after = 3
    h = history(box, exchange)
    with pytest.raises(UpstoxError):
        h.update(KEY, Timeframe.M5)
    exchange.fail_after = None
    h.update(KEY, Timeframe.M5)
    expected = sum(len(b) for d, b in exchange.days.items() if d >= MON - timedelta(days=180))
    assert len(box.market.candles(KEY, Timeframe.M5, box.clock(), 99_999)) == expected


def test_a_split_reloads_the_whole_series(box):
    exchange = Exchange(WEEKDAYS)
    h = history(box, exchange)
    h.update(KEY, Timeframe.M5)
    exchange.factor = 0.5
    h.update(KEY, Timeframe.M5)
    bars = box.market.candles(KEY, Timeframe.M5, box.clock(), 99_999)
    assert max(b.close for b in bars) < 55 and box.issues()["ADJUSTED"] == 1


def in_range():
    return [d for d in WEEKDAYS if d >= MON - timedelta(days=180)]


def assert_complete(box, exchange):
    days = {b.start.date() for b in box.market.candles(KEY, Timeframe.M5, box.clock(), 99_999)}
    assert days == set(in_range())
    count = sum(len(exchange.days[d]) for d in in_range())
    assert len(box.market.candles(KEY, Timeframe.M5, box.clock(), 99_999)) == count


def test_history_after_the_live_feed_loads_the_older_days(box):
    """The feed's repair stores today's first bars as history, before any backfill."""
    exchange = Exchange(WEEKDAYS)
    h = history(box, exchange)
    box.clock.now = ist(MON, 11, 2)
    h.fill_today(KEY)
    box.store.save_candles(KEY, day_bars(MON, 21, 22), FEED)
    box.clock.now = ist(MON, 20)
    assert h.update_all([KEY]) == [] and h.incomplete == {}
    assert_complete(box, exchange)


def test_history_after_the_token_check_loads_the_older_days(box):
    exchange = Exchange(WEEKDAYS)
    h = history(box, exchange)
    for d in in_range()[-6:-1]:
        box.store.save_candles(KEY, exchange.days[d], HISTORY)
    box.store.save_candles(KEY, [bar(ist(MON, 9, 15), timeframe=Timeframe.D1)], HISTORY)
    assert h.update_all([KEY]) == [] and h.incomplete == {}
    assert_complete(box, exchange)


def test_a_database_that_already_has_gaps_is_filled(box):
    """Left by the old version: some days whole, some cut short, many missing."""
    exchange = Exchange(WEEKDAYS)
    h = history(box, exchange)
    days = in_range()
    for d in (days[10], days[60], *days[-4:-1]):
        box.store.save_candles(KEY, exchange.days[d], HISTORY)
    box.clock.now = ist(days[30], 10, 21)
    box.store.save_candles(KEY, exchange.days[days[30]][:13], HISTORY)
    box.clock.now = ist(MON, 20)
    h.update_all([KEY])
    assert_complete(box, exchange)
    assert h.incomplete == {}
    exchange.requests.clear()
    h.update_all([KEY])
    assert len(exchange.requests) == 4  # Daily and 5-minute, each with today's bars.


def test_a_split_is_found_behind_days_the_live_feed_started(box):
    exchange = Exchange(WEEKDAYS)
    h = history(box, exchange)
    days = in_range()
    box.clock.now = ist(days[-8], 20)
    h.update_all([KEY])
    exchange.factor = 0.5
    for d in days[-7:-1]:
        box.clock.now = ist(d, 10, 21)
        half = [b.model_copy(update={n: getattr(b, n) / 2 for n in ("open", "high", "low",
                "close")}) for b in exchange.days[d][:13]]  # fmt: skip
        box.store.save_candles(KEY, half, HISTORY)
    box.clock.now = ist(MON, 20)
    h.update_all([KEY])
    bars = box.market.candles(KEY, Timeframe.M5, box.clock(), 99_999)
    assert max(b.close for b in bars) < 55


def test_days_that_stay_missing_are_reported(box):
    exchange = Exchange(WEEKDAYS)
    gone = in_range()[40]
    exchange.empty = {gone}
    lines = []
    h = history(box, exchange)
    assert h.update_all([KEY], lines.append) == []
    assert h.incomplete == {KEY: [gone]} and "missing for 1 days" in lines[-1]
    assert box.issues()["GAP"] == 1


def test_the_token_check_passes_with_auction_bars(box, capsys, monkeypatch):
    monkeypatch.setattr(cli, "now", box.clock)
    exchange = Exchange(WEEKDAYS)
    for d, bars in exchange.days.items():
        if d >= date(2026, 12, 7):
            bars += [bar(ist(d, 15, 30)), bar(ist(d, 15, 40))]

    def handler(path, params):
        if "authorize" in path:
            return {"authorized_redirect_uri": "wss://x.upstox.com/market-data-feeder/v3"}
        if "quotes" in path:
            stamp = box.clock().isoformat()
            item = {"instrument_token": cli.CHECK_KEY, "last_price": 100, "timestamp": stamp}
            return {"NSE_EQ:X": item}
        return exchange(path, params)

    app = SimpleNamespace(
        client=client(box, handler), store=box.store, engine=box.engine, config=box.config
    )
    assert cli.check(app) == 0
    assert "All good." in capsys.readouterr().out


def test_todays_bars_are_added(box):
    box.clock.now = ist(MON, 11, 2)
    history(box, Exchange([MON])).update(KEY, Timeframe.M5)
    newest = box.market.candles(KEY, Timeframe.M5, box.clock(), 1)[0]
    assert newest.start == ist(MON, 10, 55)


def test_one_failing_instrument_does_not_stop_the_rest(box):
    def handler(path, params):
        return httpx.Response(400) if "BAD" in path else {"candles": []}

    lines = []
    failed = history(box, handler).update_all(["NSE_EQ|BAD", KEY, FUTURE], lines.append)
    assert failed == ["NSE_EQ|BAD"] and len(lines) == 6
    assert "still missing" in lines[3]  # A stock without any prices; a new future may have none.
