import logging
import subprocess
import sys
from datetime import datetime

import httpx
import pytest

from falcon.data import upstox
from falcon.data.ratelimit import RateLimiter, SharedRateLimiter
from falcon.data.upstox import UpstoxClient

LIMITS = ((40, 1), (450, 60), (1900, 1800))


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def program(tmp_path, clock):
    """Makes the limiter of one more running program."""
    made = []

    def make(live=False, limits=LIMITS, first=False):
        made.append(
            SharedRateLimiter(
                tmp_path / "var" / "count.sqlite", limits, live=live, first=first,
                background=1400, beside_live=600, clock=clock, sleep=clock.sleep,
            )
        )  # fmt: skip
        return made[-1]

    yield make
    for limiter in made:
        limiter.close()


def send(limiter, clock, count):
    times = []
    for _ in range(count):
        limiter.acquire()
        times.append(clock.now)
    return times


def test_programs_share_every_limit(program, clock):
    programs = [program(live=True), program(live=True), program()]
    sent = [t for _ in range(1500) for p in programs for t in send(p, clock, 1)]
    for count, seconds in LIMITS:
        pairs = zip(sent, sent[count:], strict=False)
        assert all(b - a >= seconds - 1e-3 for a, b in pairs), seconds


def test_a_download_leaves_room_for_live(program, clock):
    start = clock.now
    history, live = program(), program(live=True)
    assert send(history, clock, 1400)[-1] - start < 300
    assert send(live, clock, 450)[-1] - start < 400  # at once, not when the half hour is over
    assert send(history, clock, 1)[0] - start >= 1800


def test_a_download_beside_live_gets_less_until_live_stops(program, clock):
    history, live = program(), program(live=True)
    send(live, clock, 1)
    start = clock.now
    assert send(history, clock, 600)[-1] - start < 120
    # Live is silent from here on, so its share is free after a quarter of an hour.
    assert 890 < send(history, clock, 1)[0] - start < 1000


def test_the_news_does_not_wait_for_a_download(program, clock):
    download, news = program(), program(first=True)
    send(download, clock, 1400)
    start = clock.now
    assert send(news, clock, 60)[-1] - start < 60
    assert send(download, clock, 1)[0] - start > 1000  # Still capped as if `live` were off.


def test_a_download_lets_waiting_news_go_first(program, clock):
    limits = ((10, 600),)
    download, news = program(limits=limits), program(limits=limits, first=True)

    def ask(limiter):
        return limiter._shared(limiter._reserve)

    send(download, clock, 10)
    clock.now += 595
    assert ask(news) > 0
    clock.now += 5.5  # Room is free, but the news has not looked again yet.
    assert ask(download) > 0
    assert ask(news) == 0 and ask(download) == 0
    send(download, clock, 8)
    clock.now += 595
    assert ask(news) > 0
    clock.now += 100  # The news was stopped while it waited, which blocks nobody for long.
    assert ask(download) == 0


@pytest.fixture
def evening(tmp_path, clock):
    """Two programs on a Wednesday evening: the past download, and one with other work."""
    clock.now = datetime.fromisoformat("2026-12-30 18:00+05:30").timestamp()
    pair = [
        SharedRateLimiter(
            tmp_path / "count.sqlite", LIMITS, live=False, background=1400, beside_live=600,
            market_closed=1800, clock=clock, sleep=clock.sleep,
        )
        for _ in range(2)
    ]  # fmt: skip
    yield pair
    for limiter in pair:
        limiter.close()


def past(limiter, clock, count):
    start = clock.now
    for _ in range(count):
        limiter.acquire(past=True)
    return clock.now - start


def test_expired_contracts_are_counted_apart_by_day_once_that_held(evening, clock):
    download, other = evening
    clock.now += 17 * 3600  # 11:00: not seen to hold yet
    assert past(download, clock, 1400) < 300 and past(download, clock, 1) > 1400
    clock.now += 7 * 3600  # 18:00
    past(download, clock, 1000)
    send(other, clock, 1300)
    past(download, clock, 100)  # 2,400 within half an hour, and Upstox refused none.
    clock.now += 17 * 3600  # 11:00 on Friday
    start = clock.now
    assert past(download, clock, 1800) < 300
    assert send(other, clock, 1400)[-1] - start < 600
    assert past(download, clock, 1) > 1000


def test_a_refusal_of_too_many_together_joins_the_counts_for_a_week(evening, clock):
    download, other = evening
    past(download, clock, 1800)
    send(other, clock, 150)
    download.pause(30)  # Upstox refused.
    start = clock.now
    assert send(other, clock, 1)[0] - start > 1000  # The download's requests count here too.
    clock.now += 7 * 3600 * 24 + 60
    past(download, clock, 1800)
    start = clock.now
    assert send(other, clock, 100)[-1] - start < 60


def test_a_refusal_for_another_reason_only_waits(evening, clock):
    download, other = evening
    past(download, clock, 100)
    download.pause(30)
    assert 29 < past(download, clock, 1) < 31
    past(download, clock, 1600)
    start = clock.now
    assert send(other, clock, 400)[-1] - start < 60


@pytest.mark.parametrize(
    "when, allowed",
    [("2026-12-30 08:14", 1800), ("2026-12-30 08:15", 1400), ("2026-12-30 15:59", 1400),
     ("2026-12-30 16:00", 1800), ("2027-01-02 11:00", 1800)],
)  # fmt: skip
def test_a_download_is_faster_while_the_market_is_closed(tmp_path, clock, when, allowed):
    clock.now = datetime.fromisoformat(f"{when}+05:30").timestamp()
    limiter = SharedRateLimiter(
        tmp_path / "count.sqlite", ((1900, 1800),), live=False, background=1400, beside_live=600,
        market_closed=1800, clock=clock, sleep=clock.sleep,
    )  # fmt: skip
    start = clock.now
    times = send(limiter, clock, allowed + 1)
    limiter.close()
    assert times[allowed - 1] == start and times[allowed] > start


def test_too_many_requests_holds_back_the_others(program, clock):
    a, b = program(), program()
    start = clock.now
    a.pause(120)
    assert send(b, clock, 1)[0] - start >= 120


def test_clock_set_back_does_not_block_for_hours(program, clock):
    limiter = program(limits=((5, 60),))
    send(limiter, clock, 5)
    limiter.pause(60)
    clock.now -= 7200
    start = clock.now
    assert 60 <= send(limiter, clock, 1)[0] - start < 121


def test_unusable_file_falls_back_to_this_process(tmp_path, clock, caplog):
    broken = tmp_path / "count.sqlite"
    broken.write_bytes(b"not a database" * 100)
    limiter = SharedRateLimiter(
        broken, ((5, 60),), live=False, background=5, beside_live=5, clock=clock, sleep=clock.sleep
    )
    start = clock.now
    with caplog.at_level(logging.WARNING):
        times = send(limiter, clock, 6)
    assert times[4] == start and times[5] - start >= 60
    assert len(caplog.records) == 1 and "cannot be used" in caplog.text


CHILD = """
import sys, time
from pathlib import Path
from falcon.data.ratelimit import SharedRateLimiter
limiter = SharedRateLimiter(
    Path(sys.argv[1]), ((20, 0.5),), live=True, background=20, beside_live=20)
for _ in range(50):
    limiter.acquire()
limiter.close()
"""


def test_two_real_processes(tmp_path):
    """Neither goes over the limit together, nor loses a request."""
    import sqlite3
    import time

    path = tmp_path / "count.sqlite"
    # Keep every row, which the limiter itself would delete.
    SharedRateLimiter(path, ((20, 0.5),), live=True, background=20, beside_live=20).acquire()
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM sent")
        db.execute("CREATE TABLE seen (at REAL)")
        db.execute(
            "CREATE TRIGGER keep AFTER INSERT ON sent BEGIN INSERT INTO seen VALUES (new.at); END"
        )
    db.close()
    began = time.monotonic()
    children = [subprocess.Popen([sys.executable, "-c", CHILD, str(path)]) for _ in range(2)]
    assert [c.wait(60) for c in children] == [0, 0]
    assert time.monotonic() - began >= 2
    db = sqlite3.connect(path)
    sent = [t for (t,) in db.execute("SELECT at FROM seen ORDER BY at")]
    db.close()
    assert len(sent) == 100
    assert all(b - a >= 0.5 - 1e-6 for a, b in zip(sent, sent[20:], strict=False))


def test_only_a_client_that_reaches_upstox_shares(box, tmp_path, monkeypatch):
    path = tmp_path / "count.sqlite"
    monkeypatch.setattr(upstox, "REQUEST_COUNT", path)
    real = UpstoxClient(box.config, box.log, token="x")
    assert isinstance(real._limiter, SharedRateLimiter)
    real.close()
    assert not path.exists()  # not before the first request
    test = UpstoxClient(box.config, box.log, transport=httpx.MockTransport(lambda r: None))
    assert type(test._limiter) is RateLimiter
    test.close()
