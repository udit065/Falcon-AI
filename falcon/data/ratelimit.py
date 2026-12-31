"""Upstox counts requests per user, so all Falcon programs that run at once share their counts.

Its rate limit page says that limits "apply per API and per user, so heavy use of one API does
not slow down another". Requests for expired contracts therefore have a count of their own, but
never at the cost of live prices: by day only after it was seen to hold, and no more for a week
after Upstox refused a request that the shared count would have held back.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import suppress
from datetime import datetime
from datetime import time as clock_time
from pathlib import Path

from falcon.core.clock import IST

log = logging.getLogger(__name__)

# `live` reads the option chains every ten minutes, so silence this long means it has stopped.
_LIVE_WINDOW = 900.0
_PROOF = 1.2  # Clearly above Upstox's own limit, which is a little above ours.
_TELL_AFTER = 30.0  # A shorter wait is not worth a message.
_DAY_FROM, _DAY_UNTIL = clock_time(8, 15), clock_time(16, 0)
_FIRST = 2  # in the column `live`, where 1 is `live` and 0 all other programs
_JOINED_FOR = 7 * 86_400.0
_LOOK_AGAIN = 60.0  # `live` may stop during a long wait, which frees its share.


def _market_closed(moment: float) -> bool:
    local = datetime.fromtimestamp(moment, IST)
    return local.weekday() >= 5 or not _DAY_FROM <= local.time() < _DAY_UNTIL


class RateLimiter:
    """Keeps several limits at once, such as 50 a second and 2,000 in 30 minutes.

    Counts this process only. `SharedRateLimiter` counts all of them.
    """

    def __init__(
        self,
        limits: Sequence[tuple[int, float]],
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._limits = tuple(limits)
        self._sent: deque[float] = deque(maxlen=max(count for count, _ in limits))
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()

    def acquire(self, past: bool = False) -> None:
        """Waits until one more request is allowed, then counts it. `past` says that it is for
        expired contracts, which matters only where programs share a count."""
        while True:
            with self._lock:
                current = self._clock()
                if self._sent and self._sent[-1] > current:  # The clock was set back.
                    self._sent = deque((min(t, current) for t in self._sent), self._sent.maxlen)
                wait = 0.0
                for count, seconds in self._limits:
                    if len(self._sent) >= count:
                        wait = max(wait, self._sent[-count] + seconds - current)
                if wait <= 0:
                    self._sent.append(current)
                    return
            self._sleep(wait)

    def pause(self, seconds: float) -> None:
        """Upstox said to wait. The caller waits by itself; only other programs need telling."""

    def close(self) -> None:
        pass


class SharedRateLimiter(RateLimiter):
    """The same limits for every process that uses the same file, which holds only times.

    `background` and `beside_live` cap what all programs other than `live` may send in the
    longest window, without and with `live` running, so that a long download cannot stop
    the live prices. `market_closed` replaces `background` on nights and weekends, and ends
    early enough that the longest window is free again when the market opens. `first` is for
    a few requests that a scan waits for, such as the news: they are not capped, and while
    one waits, every program but `live` lets it go ahead. If the file
    cannot be used, each process counts for itself.
    """

    def __init__(
        self,
        path: Path,
        limits: Sequence[tuple[int, float]],
        *,
        live: bool,
        first: bool = False,
        background: int,
        beside_live: int,
        market_closed: int | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(limits, clock, sleep)
        self._own_past = RateLimiter(limits, clock, sleep)
        self._path = path
        self._live = live
        self._first = first
        self._background = background
        self._beside_live = beside_live
        self._market_closed = background if market_closed is None else market_closed
        self._longest = max(seconds for _, seconds in limits)
        self._file_lock = threading.Lock()
        self._db: sqlite3.Connection | None = None
        self._broken = False

    def acquire(self, past: bool = False) -> None:
        # Keeps the limits for this process if the file fails.
        self._own_past.acquire() if past else super().acquire()
        told = False
        reserve = self._reserve_past if past else self._reserve
        while (wait := self._shared(reserve)) and wait > 0:
            if wait > _TELL_AFTER and not told:
                log.warning(
                    "Waiting up to %.0f min: Upstox's request limit is shared by all "
                    "running Falcon programs.", max(wait / 60, 1),
                )  # fmt: skip
                told = True
            self._sleep(min(max(wait, 0.01), _LOOK_AGAIN))

    def pause(self, seconds: float) -> None:
        def hold(db: sqlite3.Connection, current: float) -> None:
            db.execute("INSERT INTO hold VALUES (?, ?)", (current, current + seconds))
            self._tidy(db, current)
            sent, past = self._count(db, "sent"), self._count(db, "past")
            if past and sent + past >= self._limits[-1][0]:  # So they are counted together.
                db.execute("DELETE FROM state")
                db.execute("INSERT INTO state VALUES ('joined', ?)", (current + _JOINED_FOR,))
                db.execute("INSERT INTO sent SELECT at, 0 FROM past")
                db.execute("DELETE FROM past")

        self._shared(hold)

    def close(self) -> None:
        with self._file_lock:
            self._disconnect()

    def _shared[T](self, work: Callable[[sqlite3.Connection, float], T]) -> T | None:
        """Runs `work` while no other process can read or write the count."""
        with self._file_lock:
            try:
                db = self._db or self._connect()
                db.execute("BEGIN IMMEDIATE")
                try:
                    result = work(db, self._clock())
                    db.execute("COMMIT")
                except BaseException:
                    with suppress(sqlite3.Error):
                        db.execute("ROLLBACK")
                    raise
                self._broken = False
                return result
            except (sqlite3.Error, OSError) as error:
                self._disconnect()
                if not self._broken:
                    log.warning(
                        "The shared request count %s cannot be used (%s). Run one Falcon "
                        "program at a time until it works.", self._path, error,
                    )  # fmt: skip
                self._broken = True
                return None

    def _connect(self) -> sqlite3.Connection:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(
            self._path, timeout=30, isolation_level=None, check_same_thread=False
        )
        self._db = db
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=OFF")  # After a power cut the count does not matter.
        db.execute("CREATE TABLE IF NOT EXISTS sent (at REAL NOT NULL, live INTEGER NOT NULL)")
        db.execute("CREATE INDEX IF NOT EXISTS sent_at ON sent (at)")
        db.execute("CREATE TABLE IF NOT EXISTS hold (since REAL NOT NULL, until REAL NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS past (at REAL NOT NULL)")
        db.execute("CREATE INDEX IF NOT EXISTS past_at ON past (at)")
        db.execute("CREATE TABLE IF NOT EXISTS state (name TEXT PRIMARY KEY, until REAL NOT NULL)")
        return db

    def _disconnect(self) -> None:
        if self._db is not None:
            with suppress(sqlite3.Error):
                self._db.close()
            self._db = None

    @staticmethod
    def _count(db: sqlite3.Connection, table: str) -> int:
        return db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]

    def _reserve_past(self, db: sqlite3.Connection, current: float) -> float:
        state = dict(db.execute("SELECT name, until FROM state WHERE until > ?", (current,)))
        if "joined" in state or not ("apart" in state or _market_closed(current)):
            return self._reserve(db, current)
        wait = self._tidy(db, current)
        for count, seconds in (*self._limits, (self._market_closed, self._longest)):
            wait = max(wait, self._wait(db, current, count, seconds, "past"))
        if wait <= 0:
            db.execute("INSERT INTO past VALUES (?)", (current,))
            # So many together, and no refusal: the counts are apart.
            if self._count(db, "sent") + self._count(db, "past") >= _PROOF * self._limits[-1][0]:
                db.execute("INSERT OR REPLACE INTO state VALUES ('apart', ?)", (4e9,))
        return wait

    @staticmethod
    def _wait(
        db: sqlite3.Connection, current: float, count: int, seconds: float, table: str,
        where: str = "",
    ) -> float:  # fmt: skip
        row = db.execute(
            f"SELECT at FROM {table} {where} ORDER BY at DESC LIMIT 1 OFFSET ?", (count - 1,)
        ).fetchone()
        return 0.0 if row is None else max(row[0] + seconds - current, 0.0)

    def _tidy(self, db: sqlite3.Connection, current: float) -> float:
        """Forgets old requests. Returns how long Upstox said to wait."""
        for table in ("sent", "past"):
            db.execute(f"DELETE FROM {table} WHERE at <= ?", (current - self._longest,))
            # The computer's clock was set back: count these as sent now, the safe side.
            db.execute(f"UPDATE {table} SET at = ? WHERE at > ?", (current, current))
        db.execute("DELETE FROM hold WHERE until <= ? OR since > ?", (current, current))
        held = db.execute("SELECT max(until) FROM hold").fetchone()[0]
        return held - current if held is not None else 0.0

    def _reserve(self, db: sqlite3.Connection, current: float) -> float:
        """Counts one request and returns 0, or returns how long to wait before asking again."""
        wait = self._tidy(db, current)
        for count, seconds in self._limits:
            wait = max(wait, self._wait(db, current, count, seconds, "sent"))
        if self._first:
            return self._reserve_first(db, current, wait)
        if not self._live:
            ahead = db.execute("SELECT until FROM state WHERE name = 'first'").fetchone()
            # A time far ahead is from before the clock was set back.
            if ahead and current < ahead[0] <= current + 2 * _LOOK_AGAIN:
                wait = max(wait, ahead[0] - current)
            newest = db.execute("SELECT max(at) FROM sent WHERE live = 1").fetchone()[0]
            running = newest is not None and current - newest < _LIVE_WINDOW
            alone = self._market_closed if _market_closed(current) else self._background
            cap = self._beside_live if running else alone
            others = self._wait(db, current, cap, self._longest, "sent", "WHERE live = 0")
            wait = max(wait, others)
        if wait > 0:
            return wait
        db.execute("INSERT INTO sent VALUES (?, ?)", (current, int(self._live)))
        return 0.0

    @staticmethod
    def _reserve_first(db: sqlite3.Connection, current: float, wait: float) -> float:
        db.execute("DELETE FROM state WHERE name = 'first'")
        if wait > 0:  # Short, and renewed at each look, in case this program is stopped.
            until = current + min(wait, _LOOK_AGAIN) + 2
            db.execute("INSERT INTO state VALUES ('first', ?)", (until,))
        else:
            db.execute("INSERT INTO sent VALUES (?, ?)", (current, _FIRST))
        return wait
