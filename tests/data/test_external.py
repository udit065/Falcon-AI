from datetime import date, timedelta

import httpx
import pytest
from data_helpers import ist, transport

from falcon.backtest.market import GuardedMarket, LookAheadError
from falcon.contracts import ExternalData, ExternalItem, Provenance
from falcon.core.external import external_data
from falcon.data.external import ExternalStore
from falcon.data.upstox import UpstoxClient
from falcon.pipeline.memo import Memo
from falcon.testing import FakeMarket, WithExternal

NOON = ist(date(2026, 12, 28), 12)
HOUR = timedelta(hours=1)


def item(key="a", text="one", at=NOON - HOUR, symbol="TCS", kind="news", received=None):
    return ExternalItem(
        kind=kind, key=key, symbol=symbol, disclosed=True, payload={"text": text},
        provenance=Provenance(source="test", data_ts=at, received_ts=received or at),
    )  # fmt: skip


@pytest.fixture
def store(box):
    box.clock.now = NOON
    return ExternalStore(box.engine, box.config, box.log, box.clock)


def texts(found):
    return [i.payload["text"] for i in found]


def test_nothing_found_differs_from_nobody_looked(box, store):
    assert box.market.external_checked("news", "TCS", NOON) is None
    store.save("news", "TCS", [])
    assert box.market.external("news", "TCS", NOON) == ()
    assert box.market.external_checked("news", "TCS", NOON) == NOON
    assert box.market.external_checked("news", "TCS", NOON - HOUR) is None
    assert box.market.external_checked("news", "INFY", NOON) is None
    assert box.market.external_checked("news", None, NOON) is None


def test_the_same_fact_again_changes_nothing(box, store):
    assert store.save("news", "TCS", [item()]).new == 1
    box.clock.now = NOON + HOUR
    again = store.save("news", "TCS", [item(at=NOON), item(at=NOON)])
    assert (again.new, again.changed, again.duplicate) == (0, 0, 2)
    (found,) = box.market.external("news", "TCS", NOON + HOUR)
    assert found.provenance.data_ts == NOON - HOUR and found.provenance.received_ts == NOON
    assert box.issues() == {"DUPLICATE": 1}


def test_a_change_keeps_the_past(box, store):
    store.save("news", "TCS", [item()])
    box.clock.now = NOON + HOUR
    assert store.save("news", "TCS", [item(text="two")]).changed == 1
    assert texts(box.market.external("news", "TCS", NOON)) == ["one"]
    assert texts(box.market.external("news", "TCS", NOON + HOUR)) == ["two"]


def test_withdrawn_items_are_gone_from_then_on_and_can_return(box, store):
    store.save("news", "TCS", [item()])
    box.clock.now = NOON + HOUR
    assert store.withdraw("news", "TCS", ["a", "never-stored"]) == 1
    assert store.withdraw("news", "TCS", ["a"]) == 0
    assert texts(box.market.external("news", "TCS", NOON)) == ["one"]
    assert box.market.external("news", "TCS", NOON + HOUR) == ()
    box.clock.now = NOON + 2 * HOUR
    store.save("news", "TCS", [item()])
    assert texts(box.market.external("news", "TCS", NOON + 2 * HOUR)) == ["one"]


def test_an_item_counts_from_when_it_arrived_unless_it_is_backfilled(box, store):
    store.save("news", "TCS", [item(at=NOON - 24 * HOUR)])
    before = NOON - 2 * HOUR
    assert box.market.external("news", "TCS", before) == ()
    assert len(box.market.external("news", "TCS", before, backfilled=True)) == 1
    assert box.market.external("news", "TCS", NOON - 25 * HOUR, backfilled=True) == ()


def test_since_and_order(box, store):
    items = [item(str(n), str(n), NOON - n * HOUR) for n in range(1, 6)]
    store.save("news", "TCS", items)
    assert texts(box.market.external("news", "TCS", NOON)) == ["5", "4", "3", "2", "1"]
    assert texts(box.market.external("news", "TCS", NOON, NOON - 2 * HOUR)) == ["2", "1"]
    # The correction says it is older than thought, so the first version must not reappear.
    box.clock.now = NOON + HOUR
    store.save("news", "TCS", [item("1", "older", NOON - 9 * HOUR)])
    assert texts(box.market.external("news", "TCS", NOON + HOUR, NOON - 2 * HOUR)) == ["2"]


def test_stocks_the_market_and_kinds_stay_apart_and_long_keys_fit(box, store):
    link = "https://example.com/" + "x" * 300
    store.save("news", "TCS", [item(link, "tcs")])
    store.save("news", "INFY", [item(link, "infy", symbol="INFY")])
    store.save("news", None, [item(link, "all", symbol=None)])
    store.save("macro", None, [item(link, "macro", symbol=None, kind="macro")])
    for kind, symbol, text in (
        ("news", "TCS", "tcs"), ("news", "INFY", "infy"), ("news", None, "all"),
        ("macro", None, "macro"),
    ):  # fmt: skip
        (found,) = box.market.external(kind, symbol, NOON)
        assert (found.payload["text"], found.key) == (text, link)
    with pytest.raises(ValueError):
        store.save("news", "INFY", [item()])


def test_a_time_in_the_future_is_rejected(box, store):
    saved = store.save("news", "TCS", [item(at=NOON + HOUR), item("b", at=NOON + HOUR / 3600)])
    assert (saved.rejected, saved.new) == (1, 1)
    assert [i.key for i in box.market.external("news", "TCS", NOON)] == ["b"]
    assert box.issues() == {"FUTURE_TIME": 1}


def test_every_market_answers(box):
    fake = FakeMarket()
    assert not isinstance(fake, ExternalData) and isinstance(box.market, ExternalData)
    for market in (fake, Memo(fake), GuardedMarket(fake)):
        source = external_data(market)
        assert source.external("news", "TCS", NOON) == ()
        assert source.external_checked("news", "TCS", NOON) is None
    full = WithExternal(fake, [item(), item(text="two")], {("news", "TCS"): NOON})
    assert full.stock is fake.stock
    for market in (full, Memo(full), GuardedMarket(full)):
        source = external_data(market)
        assert texts(source.external("news", "TCS", NOON)) == ["two"]
        assert source.external_checked("news", "TCS", NOON) == NOON
        assert source.external("news", "TCS", NOON - 2 * HOUR) == ()


def test_the_backtest_refuses_items_from_the_future():
    class Late(FakeMarket):
        def external(self, kind, symbol, as_of, since=None, *, backfilled=False):
            return (item(at=as_of - HOUR, received=as_of + HOUR),)

        def external_checked(self, kind, symbol, as_of):
            return as_of + HOUR

    market = GuardedMarket(Late())
    with pytest.raises(LookAheadError):
        market.external("news", "TCS", NOON)
    with pytest.raises(LookAheadError):
        market.external_checked("news", "TCS", NOON)
    assert len(market.external("news", "TCS", NOON, backfilled=True)) == 1


def test_the_client_reads_data_and_pages(box):
    page = {"page_number": 1, "total_pages": 3}

    def handler(path, params):
        body = {"status": "success", "data": [params]}
        if path == "/v2/news":
            body["metadata"] = {"page": page}
        return httpx.Response(200, json=body)

    client = UpstoxClient(box.config, box.log, token="x", transport=transport(handler))
    assert client.get("/v2/fundamentals/INE1/profile", {"a": "b"}) == [{"a": "b"}]
    assert client.get_page("/v2/news", {}) == ([{}], page)
    assert client.get_page("/v2/fundamentals/INE1/profile") == ([{}], {})
