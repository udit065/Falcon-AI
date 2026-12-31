"""Upstox counts requests per token, so all Falcon programs that run at once share one count."""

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
_TELL_AFTER = 30.0  # A shorter wait is not worth a message.
_DAY_FROM, _DAY_UNTIL = clock_time(8, 15), clock_time(16, 0)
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

    def acquire(self) -> None:
        """Waits until one more request is allowed, then counts it."""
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
    early enough that the longest window is free again when the market opens. If the file
    cannot be used, each process counts for itself.
    """

    def __init__(
        self,
        path: Path,
        limits: Sequence[tuple[int, float]],
        *,
        live: bool,
        background: int,
        beside_live: int,
        market_closed: int | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(limits, clock, sleep)
        self._path = path
        self._live = live
        self._background = background
        self._beside_live = beside_live
        self._market_closed = background if market_closed is None else market_closed
        self._longest = max(seconds for _, seconds in limits)
        self._file_lock = threading.Lock()
        self._db: sqlite3.Connection | None = None
        self._broken = False

    def acquire(self) -> None:
        super().acquire()  # Keeps the limits for this process if the file fails.
        told = False
        while (wait := self._shared(self._reserve)) and wait > 0:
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
        return db

    def _disconnect(self) -> None:
        if self._db is not None:
            with suppress(sqlite3.Error):
                self._db.close()
            self._db = None

    def _reserve(self, db: sqlite3.Connection, current: float) -> float:
        """Counts one request and returns 0, or returns how long to wait before asking again."""
        db.execute("DELETE FROM sent WHERE at <= ?", (current - self._longest,))
        # The computer's clock was set back: count these as sent now, which is the safe side.
        db.execute("UPDATE sent SET at = ? WHERE at > ?", (current, current))
        db.execute("DELETE FROM hold WHERE until <= ? OR since > ?", (current, current))
        held = db.execute("SELECT max(until) FROM hold").fetchone()[0]
        wait = held - current if held is not None else 0.0

        def limit(count: int, seconds: float, where: str = "") -> None:
            nonlocal wait
            row = db.execute(
                f"SELECT at FROM sent {where} ORDER BY at DESC LIMIT 1 OFFSET ?", (count - 1,)
            ).fetchone()
            if row is not None:
                wait = max(wait, row[0] + seconds - current)

        for count, seconds in self._limits:
            limit(count, seconds)
        if not self._live:
            newest = db.execute("SELECT max(at) FROM sent WHERE live = 1").fetchone()[0]
            running = newest is not None and current - newest < _LIVE_WINDOW
            alone = self._market_closed if _market_closed(current) else self._background
            cap = self._beside_live if running else alone
            limit(cap, self._longest, "WHERE live = 0")
        if wait > 0:
            return wait
        db.execute("INSERT INTO sent VALUES (?, ?)", (current, int(self._live)))
        return 0.0
