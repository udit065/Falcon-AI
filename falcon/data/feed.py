"""The live feed: one websocket that reconnects by itself and repairs what it missed."""

from __future__ import annotations

import asyncio
import json
import random
import uuid
from collections.abc import Awaitable, Callable, Iterable, Sequence
from datetime import datetime, timedelta
from typing import Any

from pydantic import ValidationError

from falcon.contracts import Candle, Provenance, Quote, Timeframe
from falcon.core.clock import IST, now
from falcon.data import wire
from falcon.data.bars import BarBuilder, Minute, Trade
from falcon.data.config import DataConfig
from falcon.data.history import History
from falcon.data.quality import Issue, QualityLog
from falcon.data.sessions import (
    FIVE_MINUTES,
    in_session,
    is_derivative,
    known_at,
    market_open,
    slot,
)
from falcon.data.store import Store
from falcon.data.upstox import FEED, UpstoxAuthError, UpstoxClient

# History needs a moment to include the bar that has just closed.
_FILL_DELAY = timedelta(seconds=20)


async def _connect(url: str) -> Any:
    from websockets.asyncio.client import connect  # Installed with the "stream" extra.

    return await connect(url, max_size=None, open_timeout=15)


def _time(milliseconds: int) -> datetime:
    return datetime.fromtimestamp(milliseconds / 1000, IST)


class LiveFeed:
    def __init__(
        self,
        client: UpstoxClient,
        store: Store,
        history: History,
        config: DataConfig,
        log: QualityLog,
        keys: Iterable[str],
        *,
        connect: Callable[[str], Awaitable[Any]] = _connect,
        clock: Callable[[], datetime] = now,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.keys = tuple(dict.fromkeys(keys))
        if len(self.keys) > config.feed_max_instruments:
            raise ValueError(
                f"{len(self.keys)} instruments asked for; "
                f"the feed takes {config.feed_max_instruments}."
            )
        self._client = client
        self._store = store
        self._history = history
        self._config = config
        self._log = log
        self._connect = connect
        self._clock = clock
        self._sleep = sleep
        self._bars = BarBuilder(log, config.bar_grace_seconds)
        self._ready: list[tuple[str, Candle]] = []
        self._latest: dict[str, Quote] = {}
        self._unsaved: set[str] = set()
        self._newest: dict[str, tuple[int, dict]] = {}
        self._quotes_saved_at: datetime | None = None
        # Instruments whose current day has a hole, and the time from which it can be filled.
        self._holes: dict[str, datetime] = {}
        self.connections = 0
        self.last_message_at: datetime | None = None

    async def run(self, stop: asyncio.Event) -> None:
        """Runs until `stop` is set. A rejected token ends it earlier, and so does the end of
        the upkeep or the repair: without them prices arrive but are not saved."""
        helpers = [
            asyncio.create_task(self._upkeep(stop)),
            asyncio.create_task(self._repair(stop)),
        ]
        for helper in helpers:
            helper.add_done_callback(lambda _: stop.set())
        failures = 0
        try:
            while not stop.is_set():
                try:
                    url = await asyncio.to_thread(self._client.feed_url)
                    socket = await self._connect(url)
                except UpstoxAuthError:
                    raise
                except Exception as error:  # Any network fault: wait, then try again.
                    self._log.add(Issue.DISCONNECT, FEED, "connect", why=type(error).__name__)
                else:
                    before = self.last_message_at
                    await self._listen(socket, stop)
                    # Only a connection that delivered data ends the run of failures.
                    if self.last_message_at != before:
                        failures = 0
                if stop.is_set():
                    break
                failures += 1
                longest = min(2.0**failures, self._config.feed_backoff_max_seconds)
                await self._sleep(random.uniform(longest / 2, longest))
        finally:
            stop.set()
            ended = await asyncio.gather(*helpers, return_exceptions=True)
            await asyncio.to_thread(self.maintain)
            await asyncio.to_thread(self.save_quotes, self._clock())
            for error in ended:
                if isinstance(error, BaseException):
                    raise error  # The program then ends, and Falcon starts it again.

    async def _listen(self, socket: Any, stop: asyncio.Event) -> None:
        self.connections += 1
        self._bars.reset()
        self._newest.clear()
        self._mark_holes()
        why = "closed"
        try:
            asked = self.keys
            await socket.send(self._subscription(asked))
            quiet_since = self._clock()
            while not stop.is_set():
                if len(self.keys) > len(asked):
                    await socket.send(self._subscription(self.keys[len(asked) :]))
                    asked = self.keys
                try:
                    message = await asyncio.wait_for(socket.recv(), 1)
                except TimeoutError:
                    moment = self._clock()
                    quiet = (moment - quiet_since).total_seconds()
                    if not market_open(moment):
                        quiet_since = moment
                    elif quiet > self._config.feed_idle_seconds:
                        why = "silent"
                        break
                    continue
                quiet_since = self.last_message_at = self._clock()
                self.handle(message)
        except Exception as error:  # The library's own "connection closed" errors included.
            why = type(error).__name__
        finally:
            if not stop.is_set():
                self._log.add(Issue.DISCONNECT, FEED, "listen", why=why)
            try:
                await socket.close()
            except Exception:  # noqa: S110 - it is already gone.
                pass

    def follow(self, keys: Iterable[str]) -> None:
        """Add instruments while the feed runs, such as an option that was just bought.

        They stay until the feed ends. Call it from the feed's own event loop.
        """
        new = [k for k in dict.fromkeys(keys) if k not in self.keys]
        room = self._config.feed_max_instruments - len(self.keys)
        for key in new[room:]:
            self._log.add(Issue.SILENT, FEED, key, why="the feed is full")
        self.keys += tuple(new[:room])
        ready = slot(self._clock()) + FIVE_MINUTES + _FILL_DELAY
        for key in new[:room]:
            self._holes[key] = ready

    def _subscription(self, keys: Sequence[str]) -> bytes:
        return json.dumps(
            {
                "guid": uuid.uuid4().hex[:20],
                "method": "sub",
                "data": {"mode": "full", "instrumentKeys": list(keys)},
            }
        ).encode()  # Upstox accepts binary frames only.

    def _mark_holes(self) -> None:
        """The bar running now is lost, so history can fill the gap once it has closed."""
        moment = self._clock()
        ready = slot(moment) + FIVE_MINUTES + _FILL_DELAY
        for key in self.keys:
            self._holes[key] = ready

    # Messages

    def handle(self, message: bytes | str) -> None:
        """One bad message or instrument never stops the feed."""
        received = self._clock()
        try:
            if isinstance(message, str):
                raise ValueError("Text frame.")
            response = wire.decode(message)
            sent_ms = response.get("currentTs", 0)
            sent = _time(sent_ms)
        except (ValueError, OverflowError, OSError):
            self._log.add(Issue.INVALID, FEED, "message")
            return
        if response.get("type", wire.INITIAL) == wire.MARKET_INFO:
            return
        if sent - received > timedelta(seconds=self._config.clock_tolerance_seconds):
            self._log.add(Issue.FUTURE_TIME, FEED, "message", sent=sent.isoformat())
            return
        for entry in response.get("feeds", ()):
            key, value = entry.get("key", ""), entry.get("value", {})
            newest = self._newest.get(key)
            if newest and sent_ms < newest[0]:
                self._log.add(Issue.OUT_OF_ORDER, FEED, key)
                continue
            if newest and newest == (sent_ms, value):
                self._log.add(Issue.DUPLICATE, FEED, key)
                continue
            self._newest[key] = (sent_ms, value)
            try:
                self._instrument(key, value, sent, received)
            except (ValidationError, ValueError, TypeError, OverflowError, OSError):
                self._log.add(Issue.INVALID, FEED, key)

    def _instrument(
        self, key: str, value: dict[str, Any], sent: datetime, received: datetime
    ) -> None:
        full = value.get("fullFeed", {})
        data = full.get("marketFF") or full.get("indexFF")
        if not data or "ltpc" not in data:
            return
        last = data["ltpc"]
        oi = data.get("oi") if is_derivative(key) else None
        level = (data.get("marketLevel", {}).get("bidAskQuote") or [{}])[0]
        bid, ask = level.get("bidP") or None, level.get("askP") or None
        quote = Quote(
            instrument_key=key,
            ltp=last.get("ltp", 0),
            bid=bid,
            ask=ask,
            bid_qty=level.get("bidQ", 0) if bid else None,
            ask_qty=level.get("askQ", 0) if ask else None,
            volume=data.get("vtt", 0),
            oi=oi,
            vwap=data.get("atp") or None,
            provenance=Provenance(source=FEED, data_ts=sent, received_ts=received),
        )
        self._latest[key] = quote
        self._unsaved.add(key)
        if not last.get("ltt"):
            return
        traded = _time(last["ltt"])
        if traded - received > timedelta(seconds=self._config.clock_tolerance_seconds):
            self._log.add(Issue.FUTURE_TIME, FEED, key, trade_time=traded.isoformat())
            return
        minutes = [
            Minute(_time(bar["ts"]), bar["open"], bar["high"], bar["low"])
            for bar in data.get("marketOHLC", {}).get("ohlc", ())
            if bar.get("interval") == "I1" and bar.get("ts") and bar.get("low")
        ]
        trade = Trade(quote.ltp, traded, float(data.get("vtt", 0)), oi)
        finished = self._bars.add(key, trade, sent, minutes)
        if finished:
            self._ready.append((key, finished))

    # Upkeep

    async def _upkeep(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                # Closing bars stays on the event loop, where messages are handled too.
                self._ready.extend(self._bars.flush(self._clock()))
                for key in self._bars.dropped:
                    self._holes.setdefault(key, self._clock() + _FILL_DELAY)
                self._bars.dropped.clear()
                await asyncio.to_thread(self.maintain)
            except Exception as error:  # A failed write or download is tried again.
                self._log.add(Issue.API_FAILURE, FEED, "upkeep", why=type(error).__name__)
            try:
                await asyncio.wait_for(stop.wait(), 1)
            except TimeoutError:
                pass

    async def _repair(self, stop: asyncio.Event) -> None:
        """Runs apart from the upkeep, because a download may have to wait for a rate limit."""
        while not stop.is_set():
            if await asyncio.to_thread(self.fill_one_hole):
                continue
            try:
                await asyncio.wait_for(stop.wait(), 1)
            except TimeoutError:
                pass

    def maintain(self) -> None:
        """Writes finished bars, and once a minute the quotes. Called about once a second."""
        moment = self._clock()
        i = 0
        while i < len(self._ready):
            key, candle = self._ready[i]
            # The exchange's clock can be a little ahead: the next bar's first trade then
            # arrives before this bar's end has come here. The store would refuse it.
            if known_at(key, candle.start, candle.timeframe) > moment:
                i += 1
                continue
            saved = self._store.save_candles(key, [candle], FEED)
            self._ready.pop(i)
            if saved.skipped or saved.rejected:
                self._holes.setdefault(key, moment + _FILL_DELAY)
                self._log.add(Issue.GAP, FEED, key, why="not saved", start=str(candle.start))
        if self._quotes_saved_at is None or (
            (moment - self._quotes_saved_at).total_seconds() >= self._config.quote_snapshot_seconds
        ):
            self.save_quotes(moment)

    def save_quotes(self, moment: datetime) -> None:
        self._note_silence(moment)
        waiting = list(self._unsaved)
        self._unsaved.difference_update(waiting)
        try:
            self._store.save_quotes([self._latest[key] for key in waiting])
        except Exception:
            self._unsaved.update(waiting)
            raise
        self._quotes_saved_at = moment
        self._log.flush(moment)

    def _note_silence(self, moment: datetime) -> None:
        """Records instruments with no update for five minutes while they should trade."""
        if not self.connections or moment.astimezone(IST).weekday() >= 5:
            return
        for key in self.keys:
            quote = self._latest.get(key)
            if in_session(key, moment) and (
                quote is None or moment - quote.provenance.received_ts > FIVE_MINUTES
            ):
                self._log.add(Issue.SILENT, FEED, key)

    def fill_one_hole(self) -> bool:
        """Loads the missing bars of one instrument. False when nothing is due."""
        moment = self._clock()
        key = next((k for k, when in list(self._holes.items()) if when <= moment), None)
        if key is None:
            return False
        asked_for = self._holes[key]
        try:
            self._history.fill_today(key, Timeframe.M5)
        except Exception as error:  # Try this one again later, and go on with the others.
            self._holes[key] = moment + FIVE_MINUTES
            self._log.add(Issue.GAP, FEED, key, why=type(error).__name__)
            return True
        # A reconnection during the download has set a later time: keep that one.
        if self._holes.get(key) == asked_for:
            del self._holes[key]
        return True

    def latest(self, key: str) -> Quote | None:
        return self._latest.get(key)
