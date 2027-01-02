import asyncio
import json
from datetime import date, timedelta

import pytest
from data_helpers import FUTURE, KEY, bar, day_bars, encode, ist, tick

from falcon.contracts import Timeframe
from falcon.data import wire
from falcon.data.config import DataConfig
from falcon.data.feed import LiveFeed
from falcon.data.history import History
from falcon.data.upstox import UpstoxAuthError

MON = date(2026, 12, 28)


class FakeClient:
    def __init__(self, clock, today=()):
        self.clock = clock
        self.bars = list(today)
        self.asked = []

    def feed_url(self):
        return "wss://feed"

    def today(self, key, timeframe):
        self.asked.append(key)
        return [b for b in self.bars if b.start + timedelta(minutes=5) <= self.clock()]


def make(box, client=None, keys=(KEY,), **options):
    client = client or FakeClient(box.clock)
    history = History(client, box.store, box.config, box.log, box.clock)
    return LiveFeed(
        client, box.store, history, box.config, box.log, keys, clock=box.clock, **options
    )


def push(box, feed, moment, price, volume, **options):
    box.clock.now = moment
    feed.handle(tick(moment, price, volume, **options))


def bars(box):
    return box.market.candles(KEY, Timeframe.M5, box.clock(), 100)


# The message format


def test_decoder_agrees_with_googles_library():
    pytest.importorskip("google.protobuf")
    from google.protobuf import descriptor_pb2, descriptor_pool, json_format, message_factory

    file = descriptor_pb2.FileDescriptorProto(name="t.proto", package="t", syntax="proto3")
    kinds = {"double": 1, "int": 3, "text": 9}

    def add(name, schema):
        message = file.message_type.add(name=name)
        for number, (field, kind) in schema.items():
            many = isinstance(kind, list)
            kind = kind[0] if many else kind
            f = message.field.add(name=field, number=number, label=3 if many else 1)
            if isinstance(kind, str):
                f.type = kinds[kind]
            else:
                child = f"{name}_{field}"
                f.type, f.type_name = 11, f".t.{child}"
                add(child, kind)

    add("Response", wire.RESPONSE)
    pool = descriptor_pool.DescriptorPool()
    pool.Add(file)
    cls = message_factory.GetMessageClass(pool.FindMessageTypeByName("t.Response"))
    raw = tick(ist(MON, 10), 101.25, 5000, oi=12.0, minute=(ist(MON, 10), 1, 2, 0.5, 1.5))
    theirs = json_format.MessageToDict(cls.FromString(raw), preserving_proto_field_name=True)
    ours = wire.decode(cls.FromString(raw).SerializeToString())
    assert ours == wire.decode(raw)
    market = ours["feeds"][0]["value"]["fullFeed"]["marketFF"]
    expected = theirs["feeds"][0]["value"]["fullFeed"]["marketFF"]
    assert market["ltpc"]["ltt"] == int(expected["ltpc"]["ltt"])
    assert market["marketOHLC"]["ohlc"][1]["high"] == expected["marketOHLC"]["ohlc"][1]["high"]
    assert market["marketLevel"]["bidAskQuote"][0]["bidP"] == 101.2


def test_decoder_skips_new_fields_and_refuses_broken_messages(box):
    raw = tick(ist(MON, 10), 100, 1)
    extra = encode({"a": 5, "b": {"c": 1.5}}, {90: ("a", "int"), 91: ("b", {1: ("c", "double")})})
    assert wire.decode(raw + extra) == wire.decode(raw)
    assert wire.decode(encode({"x": -7}, {1: ("x", "int")}), {1: ("x", "int")}) == {"x": -7}
    feed = make(box)
    for broken in (raw[:-3], b"\xff" * 12, "text"):
        feed.handle(broken)
    assert box.issues() == {"INVALID": 3}


# Bars


def test_bars_are_built_from_ticks(box):
    feed = make(box)
    push(box, feed, ist(MON, 9, 59, 50), 99, 1000, kind=wire.INITIAL)
    push(box, feed, ist(MON, 10, 0, 1), 100, 1010)
    push(box, feed, ist(MON, 10, 2), 104, 1050, minute=(ist(MON, 10, 2), 100, 106, 99.5, 104))
    push(box, feed, ist(MON, 10, 4, 59), 102, 1100)
    push(box, feed, ist(MON, 10, 5, 1), 103, 1120)
    feed.maintain()
    (got,) = bars(box)
    assert (got.open, got.high, got.low, got.close) == (100, 106, 99.5, 102)
    assert got.volume == 100 and got.oi is None  # 1,100 traded so far, less 1,000 before.


def test_a_quiet_instrument_still_gets_its_bar(box):
    feed = make(box)
    push(box, feed, ist(MON, 9, 59, 50), 99, 1000)
    push(box, feed, ist(MON, 10, 1), 100, 1010)
    assert feed._bars.flush(ist(MON, 10, 5, 2)) == []
    ((key, got),) = feed._bars.flush(ist(MON, 10, 5, 3))
    assert key == KEY and got.start == ist(MON, 10)


def test_a_bar_joined_halfway_is_not_saved(box):
    feed = make(box)
    push(box, feed, ist(MON, 10, 2), 100, 1010)
    push(box, feed, ist(MON, 10, 5, 1), 101, 1020)
    push(box, feed, ist(MON, 10, 10, 1), 102, 1030)
    feed.maintain()
    assert [b.start for b in bars(box)] == [ist(MON, 10, 5)]
    assert feed._bars.dropped == {KEY}


def test_an_open_outside_its_own_minute_costs_only_that_bar(box):
    """Upstox sent such minutes for futures that hardly trade, and no price was saved after."""
    client = FakeClient(box.clock, [bar(ist(MON, 10), 200)])
    feed = make(box, client, keys=(KEY, FUTURE))
    for key in (KEY, FUTURE):
        push(box, feed, ist(MON, 9, 59, 50), 200, 1000, key=key)
        push(box, feed, ist(MON, 10, 0, 0), 200, 1000, key=key)
    feed._bars.dropped.clear()  # The bars at 9:55 were joined halfway.
    odd = (ist(MON, 10), 190, 200, 200, 200)  # Opens at 190 and never trades below 200.
    push(box, feed, ist(MON, 10, 0, 1), 200, 1010, key=FUTURE, minute=odd)
    push(box, feed, ist(MON, 10, 0, 2), 200, 1010, key=FUTURE, minute=odd)
    push(box, feed, ist(MON, 10, 0, 3), 100, 1010)
    box.clock.now = ist(MON, 10, 5, 30)
    assert [key for key, _ in feed._bars.flush(box.clock())] == [KEY]
    assert feed._bars.dropped == {FUTURE}
    feed._holes = {FUTURE: box.clock()}
    assert feed.fill_one_hole() and client.asked == [FUTURE]
    (got,) = box.market.candles(FUTURE, Timeframe.M5, box.clock(), 9)
    assert got.open == 200 and box.issues() == {"INVALID": 1}


def test_a_bar_that_cannot_be_built_costs_only_that_bar(box):
    feed = make(box, keys=(KEY, FUTURE))
    for key in (FUTURE, KEY):
        push(box, feed, ist(MON, 9, 59, 50), 100, 1000, key=key)
        push(box, feed, ist(MON, 10, 0, 1), 100, 1010, key=key)
    feed._bars.dropped.clear()  # The bars at 9:55 were joined halfway.
    feed._bars._state[FUTURE].bar.open = 500
    # Its next trade is kept too, as the start of the next bar.
    push(box, feed, ist(MON, 10, 5, 1), 101, 1020, key=FUTURE)
    assert feed._bars._state[FUTURE].bar.close == 101 and feed._bars.dropped == {FUTURE}
    assert [key for key, _ in feed._bars.flush(ist(MON, 10, 6))] == [KEY]
    assert box.issues() == {"INVALID": 1}


def test_yesterdays_volume_does_not_count_today(box):
    feed = make(box)
    friday = ist(date(2026, 12, 25), 15, 20)
    push(box, feed, ist(MON, 9, 5), 99, 50000, traded=friday, kind=wire.INITIAL)
    push(box, feed, ist(MON, 9, 15, 2), 100, 300)
    push(box, feed, ist(MON, 9, 19), 101, 700)
    ((_, first),) = feed._bars.flush(ist(MON, 9, 20, 5))
    assert first.start == ist(MON, 9, 15) and first.volume == 700
    push(box, feed, ist(MON, 9, 21), 101, 900)
    ((_, second),) = feed._bars.flush(ist(MON, 9, 25, 5))
    assert second.volume == 200


def test_an_old_trade_repeated_later_does_not_reset_the_volume(box):
    feed = make(box)
    push(box, feed, ist(MON, 9, 14), 99, 50000, traded=ist(date(2026, 12, 25), 15, 20))
    push(box, feed, ist(MON, 9, 15, 2), 100, 300)
    push(box, feed, ist(MON, 9, 19), 99, 50000, traded=ist(date(2026, 12, 25), 15, 20))
    push(box, feed, ist(MON, 9, 21), 101, 900)
    push(box, feed, ist(MON, 9, 24), 101, 1000)
    feed._ready.extend(feed._bars.flush(ist(MON, 9, 25, 5)))
    assert [b.volume for _, b in feed._ready] == [300, 700]


def test_a_slow_clock_does_not_lose_bars(box):
    """The computer's clock is a third of a second behind the exchange's, so a bar can be
    complete before its end has come here."""
    feed, late = make(box), timedelta(seconds=0.33)
    for i, second in enumerate((-10, 0.1, 300.1, 600.1, 900.1)):
        sent = ist(MON, 10) + timedelta(seconds=second)
        box.clock.now = sent - late
        feed.handle(tick(sent, 100 + i, 1000 + i))
        feed.maintain()
        assert len(bars(box)) == max(0, i - 2)  # Not before its time has come.
        box.clock.now += timedelta(seconds=1)
        feed.maintain()
        assert len(bars(box)) == max(0, i - 1)
    assert [b.start.minute for b in bars(box)] == [0, 5, 10] and not feed._holes


def test_a_waiting_bar_does_not_hold_up_the_others(box):
    feed = make(box, keys=(KEY, FUTURE))
    box.clock.now = ist(MON, 10, 5) - timedelta(seconds=0.3)
    feed._ready = [(KEY, bar(ist(MON, 10))), (FUTURE, bar(ist(MON, 9, 55)))]
    feed.maintain()
    assert [key for key, _ in feed._ready] == [KEY]
    assert len(box.market.candles(FUTURE, Timeframe.M5, box.clock(), 9)) == 1


def test_a_bar_that_cannot_be_saved_becomes_a_hole(box, monkeypatch):
    feed = make(box)
    box.clock.now = ist(MON, 10, 5, 1)
    feed._ready = [(KEY, bar(ist(MON, 10)))]
    behind = ist(MON, 10, 4, 59)  # The clock was set back in between.
    monkeypatch.setattr(box.store, "_clock", lambda: behind)
    feed.maintain()
    assert not feed._ready and KEY in feed._holes and box.issues()["GAP"] == 1


def test_bad_ticks_are_dropped_and_counted(box):
    feed = make(box)
    push(box, feed, ist(MON, 9, 59, 50), 99, 1000)
    push(box, feed, ist(MON, 10, 1), 100, 1010)
    raw = tick(ist(MON, 10, 1), 100, 1010)
    feed.handle(raw)  # the same again
    feed.handle(tick(ist(MON, 10, 0, 30), 500, 1005))  # older than the last one
    feed.handle(tick(ist(MON, 10, 3), 500, 1020))  # sent two minutes from now
    feed.handle(tick(ist(MON, 10, 1, 1), 500, 1020, traded=ist(MON, 11)))
    feed.handle(tick(ist(MON, 10, 1, 2), 0, 1020))
    push(box, feed, ist(MON, 10, 5, 1), 100, 1020)
    feed.maintain()
    assert bars(box)[-1].high == 100
    issues = box.issues()
    assert (issues["DUPLICATE"], issues["OUT_OF_ORDER"]) == (1, 1)
    assert (issues["FUTURE_TIME"], issues["INVALID"]) == (2, 1)


def test_auction_trades_do_not_make_a_stock_bar(box):
    feed = make(box, keys=(KEY, FUTURE))
    for key, oi in ((KEY, None), (FUTURE, 5e6)):
        push(box, feed, ist(MON, 15, 29, 50), 100, 1000, key=key, oi=oi)
        push(box, feed, ist(MON, 15, 41), 101, 9000, key=key, oi=oi)
    ready = feed._bars.flush(ist(MON, 15, 46))
    assert [(k, c.start.minute, c.oi) for k, c in ready] == [(FUTURE, 40, 5e6)]


def test_quotes_are_stored_once_a_minute(box):
    feed = make(box)
    for second in range(0, 120, 10):
        push(box, feed, ist(MON, 10) + timedelta(seconds=second), 100 + second, 1000 + second)
        feed.maintain()
    with box.store.sessions() as session:
        from falcon.core.db import QuoteRow

        assert session.query(QuoteRow).count() == 2
    quote = box.market.quote(KEY, box.clock())
    assert (quote.ltp, quote.vwap) == (160, 160) and quote.bid == pytest.approx(159.95)
    assert feed.latest(KEY).ltp == 210


# The connection


class Socket:
    """Plays a script: (time, message), or an exception to raise."""

    def __init__(self, clock, script, stop=None):
        self.clock, self.script, self.stop = clock, list(script), stop
        self.sent = []

    async def send(self, data):
        self.sent.append(data)

    async def recv(self):
        if not self.script:
            if self.stop:
                self.stop.set()
            await asyncio.sleep(30)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        self.clock.now = item[0]
        await asyncio.sleep(0)
        return item[1]

    async def close(self):
        pass


def test_reconnects_and_fills_the_gap(box):
    """The connection drops at 10:07 and is back at 10:21."""
    client = FakeClient(box.clock, day_bars(MON))
    box.clock.now = ist(MON, 9, 59)
    first = [
        (ist(MON, 9, 59, 50), 1000), (ist(MON, 10, 0, 1), 1010), (ist(MON, 10, 5, 1), 1020),
        (ist(MON, 10, 7), 1030),
    ]  # fmt: skip
    second = [(ist(MON, 10, 21), 2000), (ist(MON, 10, 25, 1), 2010), (ist(MON, 10, 30, 1), 2020)]

    def script(items):
        return [(t, tick(t, 100, v)) for t, v in items]

    async def go():
        stop = asyncio.Event()
        plan = [
            Socket(box.clock, [*script(first), ConnectionError("lost")]),
            OSError("no route"),
            Socket(box.clock, script(second), stop),
        ]
        sockets = [p for p in plan if isinstance(p, Socket)]

        async def connect(url):
            item = plan.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        async def no_wait(seconds):
            waits.append(seconds)

        waits = []
        feed = make(box, client, connect=connect, sleep=no_wait)
        await asyncio.wait_for(feed.run(stop), 20)
        assert feed.connections == 2 and len(waits) == 2
        frame = json.loads(sockets[1].sent[0])
        assert isinstance(sockets[1].sent[0], bytes)
        assert (frame["method"], frame["data"]["instrumentKeys"]) == ("sub", [KEY])
        return feed

    feed = asyncio.run(go())
    while feed.fill_one_hole():
        pass
    starts = {b.start for b in bars(box)}
    expected = {ist(MON, 9, 15) + timedelta(minutes=5 * i) for i in range(15)}
    assert starts == expected  # 09:15 to 10:25, with nothing missing.
    assert box.issues()["DISCONNECT"] == 2


def test_a_silent_connection_is_replaced(box):
    box.clock.now = ist(MON, 11)

    async def go():
        stop = asyncio.Event()

        class Silent(Socket):
            async def recv(self):
                box.clock.now += timedelta(seconds=30)
                raise TimeoutError

        sockets = [Silent(box.clock, []), Socket(box.clock, [], stop)]

        async def connect(url):
            return sockets.pop(0)

        feed = make(box, connect=connect, sleep=lambda s: asyncio.sleep(0))
        await asyncio.wait_for(feed.run(stop), 20)
        return feed

    assert asyncio.run(go()).connections == 2


def test_a_rejected_token_stops_the_feed(box):
    class Refused(FakeClient):
        def feed_url(self):
            raise UpstoxAuthError("token")

    async def go():
        await asyncio.wait_for(make(box, Refused(box.clock)).run(asyncio.Event()), 20)

    with pytest.raises(UpstoxAuthError):
        asyncio.run(go())


@pytest.mark.parametrize("helper", ["_upkeep", "_repair"])
def test_the_feed_ends_when_it_can_no_longer_save(box, helper):
    """It must not go on with prices that arrive and are never stored."""
    box.clock.now = ist(MON, 11)

    async def broken(stop):
        raise KeyError("bug")

    async def go():
        async def connect(url):
            return Socket(box.clock, [])  # Connected, and nothing ever ends it.

        feed = make(box, connect=connect)
        setattr(feed, helper, broken)
        running = asyncio.create_task(feed.run(asyncio.Event()))
        ended, _ = await asyncio.wait({running}, timeout=10)
        assert ended
        await running

    with pytest.raises(KeyError, match="bug"):
        asyncio.run(go())


def test_the_upkeep_survives_an_error(box, monkeypatch):
    box.clock.now = ist(MON, 11)

    async def go():
        stop, calls = asyncio.Event(), []
        feed = make(box)

        def flush(moment):
            calls.append(moment)
            if len(calls) > 1:
                stop.set()
            raise KeyError("bug")

        monkeypatch.setattr(feed._bars, "flush", flush)
        await asyncio.wait_for(feed._upkeep(stop), 20)
        return len(calls)

    assert asyncio.run(go()) == 2 and box.issues() == {"API_FAILURE": 2}


def test_a_failed_repair_is_tried_again(box):
    class Down(FakeClient):
        def today(self, key, timeframe):
            self.asked.append(key)
            raise OSError("down")

    client = Down(box.clock)
    feed = make(box, client)
    box.clock.now = ist(MON, 10)
    feed._mark_holes()
    assert feed.fill_one_hole() is False  # The running bar has not closed yet.
    box.clock.now = ist(MON, 10, 6)
    assert feed.fill_one_hole() is True and feed.fill_one_hole() is False
    box.clock.now = ist(MON, 10, 12)
    assert feed.fill_one_hole() is True and len(client.asked) == 2


def test_too_many_instruments_are_refused(box):
    keys = [f"NSE_EQ|{i}" for i in range(DataConfig().feed_max_instruments + 1)]
    with pytest.raises(ValueError, match="1501"):
        make(box, keys=keys)


def test_an_option_can_be_added_while_the_feed_runs(box):
    box.clock.now = ist(MON, 11)

    async def go():
        stop = asyncio.Event()
        feed = make(box)

        class Growing(Socket):
            async def recv(self):
                feed.follow(["NSE_FO|1", KEY])  # The second one is followed already.
                return await super().recv()

        at = ist(MON, 11, 0, 5)
        lost = Growing(box.clock, [(at, tick(at, 100, 1)), ConnectionError("lost")])
        again = Socket(box.clock, [], stop)
        sockets = [lost, again]

        async def connect(url):
            return sockets.pop(0)

        feed._connect, feed._sleep = connect, lambda s: asyncio.sleep(0)
        await asyncio.wait_for(feed.run(stop), 20)
        return [[json.loads(f)["data"]["instrumentKeys"] for f in s.sent] for s in (lost, again)]

    lost, again = asyncio.run(go())
    assert lost == [[KEY], ["NSE_FO|1"]] and again == [[KEY, "NSE_FO|1"]]


def test_a_full_feed_takes_no_more(box):
    box.config = box.config.model_copy(update={"feed_max_instruments": 2})
    feed = make(box)
    feed.follow(["NSE_FO|1", "NSE_FO|2"])
    assert feed.keys == (KEY, "NSE_FO|1") and box.issues()["SILENT"] == 1
