"""The trading day: which programs run when.

Two kinds of program. Services stay on: the dashboard, the alerts, and in market hours the
live prices and the news. Jobs end by themselves and run one at a time: the stock list, the
price history, the scans.

A day, in Indian time, when the window stays open:

    from 06:15  today's stock list, foreign markets, and price history that is missing
    09:00       live prices start, once the history of the stocks is in
    09:25       the first scan, then one every ten minutes until 15:25
    15:50       the day's final prices, the news once more, a closing scan, events, results
    19:30       investors' numbers

Started later, it first catches up, and scans ten minutes after live prices began.
Everything here can be stopped at any moment and started again: what was done is in
var/start.json or in the database.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from enum import Enum
from pathlib import Path
from typing import Protocol

from falcon.core.clock import SESSION_CLOSE, SESSION_OPEN
from falcon.data.sessions import at
from falcon.start.config import StartConfig

LIST_READY = time(6, 15)  # Upstox renews the file at about 6:00.
WORLD_READY = time(5, 0)  # US yields are out by then.
NEWS_FROM = time(8, 0)
QUIET_UNTIL = time(8, 30)  # Later, a long job could still run when the market opens.
LIVE_FROM = time(9, 0)
FIRST_SCAN = time(9, 25)
GIVE_UP = time(11, 0)  # By now even a late start should have loaded the price history.
LIVE_ENDS = time(15, 45)  # `falcon.data live` ends by itself at 15:46.
CLOSED = time(15, 50)
INVESTORS_READY = time(19, 30)
FILL = timedelta(minutes=10)  # Live prices first load the day's missing bars and the chains.
RETRY = timedelta(minutes=30)
HISTORY_REQUESTS = 4  # for each instrument that is only a few days behind
REQUESTS = 1400  # in 30 minutes, for everything but the live prices (config/data.yaml)
REQUESTS_A_MINUTE = 300  # provisional: with the time to store the answers
NEWS_WAIT = timedelta(minutes=30)  # provisional: then the closing scan runs with old news
NEWS_AGAIN = timedelta(minutes=5)
NEWS_JOB = "closing-news"  # Its log is not that of the service.
ENDED = "the Upstox token has ended"  # What to do about it is in data/token.py.
SCAN = ("falcon.pipeline", "scan", "--top", "0")


class News(Enum):
    FRESH = "fresh"
    SOON = "soon"  # Looked up, but only the next five-minute mark is late enough to see it.
    OLD = "old"


class Running(Protocol):
    def code(self) -> int | None: ...
    def lines(self) -> list[str]: ...
    def stop(self, *, asked: bool = False) -> None: ...


class Facts(Protocol):
    def list_day(self) -> date | None: ...
    def late(self, day: date) -> tuple[list[str], list[str]]: ...
    def prices_fresh(self, moment: datetime) -> bool: ...
    def has_scan(self) -> bool: ...
    def news(self, moment: datetime) -> News: ...


class Tell(Protocol):
    def add(self, kind: str, text: str, moment: datetime) -> None: ...
    def flush(self, moment: datetime) -> None: ...


@dataclass(frozen=True)
class Job:
    name: str
    arguments: tuple[str, ...]
    say: str
    mark: str  # What is done when it ends, and for which day.
    day: date


@dataclass
class Service:
    arguments: tuple[str, ...]
    label: str
    program: Running | None = None
    started: datetime | None = None
    failures: int = 0
    again: datetime | None = None


class Done:
    """For which day each kind of work was last done, kept over restarts."""

    def __init__(self, path: Path) -> None:
        self._path = path
        try:
            found = json.loads(path.read_text(encoding="utf-8"))
            self._days = {str(k): date.fromisoformat(v) for k, v in found.items()}
        except (OSError, ValueError, AttributeError, TypeError):
            self._days = {}  # Then some work is done once more, which harms nothing.

    def __getitem__(self, mark: str) -> date | None:
        return self._days.get(mark)

    def __setitem__(self, mark: str, day: date) -> None:
        self._days[mark] = day
        self._path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({k: str(v) for k, v in self._days.items()})
        self._path.write_text(text, encoding="utf-8")


def last_finished(moment: datetime) -> date:
    """The newest weekday whose prices are final. Holidays are not known here."""
    day = moment.date()
    if moment.time() < CLOSED:
        day -= timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


class Day:
    def __init__(
        self,
        facts: Facts,
        run: Callable[..., Running],
        done: Done,
        config: StartConfig,
        say: Callable[[str], None],
        *,
        prices: bool,
        alerts: bool,
        browser: bool = True,
        dashboard: bool = True,
        tell: Tell,
        token_ended: Callable[[datetime], bool] = lambda moment: False,
    ) -> None:
        self._facts, self._run, self._done, self._config = facts, run, done, config
        self._say = say
        self._prices = prices
        self._tell = tell
        self._token_ended = token_ended  # The caller tells the owner how to fix it.
        self._services: dict[str, Service] = {}
        if dashboard:
            self._services["dashboard"] = Service(
                ("falcon.dashboard", *(() if browser else ("--no-browser",))), "The dashboard"
            )
        if alerts:
            self._services["alerts"] = Service(("falcon.telegram", "run"), "Telegram alerts")
        if prices:
            self._services["live"] = Service(("falcon.data", "live"), "Live prices")
            self._services["news"] = Service(("falcon.news", "run"), "The news")
        self._job: tuple[Job, Running] | None = None
        self._stocks_ready: date | None = None  # For which day the stocks have their history.
        self._list_tried: datetime | None = None
        self._scanned: datetime | None = None
        self._live_since: datetime | None = None  # The day's first start.
        self._waiting = False
        self._has_list = False
        self._again: dict[str, datetime] = {}  # When to try failed work again.
        self._news_for: date | None = None  # The closing scan that waits for fresh news.
        self._news_waited = timedelta()
        self._news_look: datetime | None = None  # When to look at the stored news again.
        self._ticked: datetime | None = None
        self._checked: datetime | None = None  # When live prices were last looked for.
        self._flowing: bool | None = None
        self._made_up = dashboard and not facts.has_scan()  # What the dashboard shows.
        self.address: str | None = None  # Of the dashboard.

    def busy(self, moment: datetime) -> bool:
        """Whether the computer must stay awake: on market days until the day's data is in.
        A computer that a timer woke would otherwise sleep again after two minutes."""
        market_day = moment.weekday() < 5 and LIST_READY <= moment.time() < CLOSED
        waiting = self._job is not None or self._news_for is not None
        return waiting or (self._prices and market_day)

    def tick(self, moment: datetime) -> None:
        """Called every few seconds."""
        self._count_wait(moment)
        self._finish_job(moment)
        for name, service in self._services.items():
            self._keep(name, service, moment)
        self._show_address()
        self._watch_prices(moment)
        self._tell.flush(moment)
        if self._prices and self._job is None:
            job = self._next(moment)
            if job:
                if job.say:
                    self._say(job.say)
                self._job = job, self._run(job.name, job.arguments)

    def stop(self, *, asked: bool = False) -> None:
        for service in self._services.values():
            if service.program:
                service.program.stop(asked=asked)
        if self._job:
            self._job[1].stop(asked=asked)

    # Services

    def _wanted(self, name: str, moment: datetime) -> bool:
        clock, weekday = moment.time(), moment.weekday() < 5
        if name == "live":
            return weekday and self._ready(moment) and LIVE_FROM <= clock < LIVE_ENDS
        if name == "news":
            return weekday and NEWS_FROM <= clock < LIVE_ENDS and self._has_list
        return True

    def _keep(self, name: str, service: Service, moment: datetime) -> None:
        program, wanted = service.program, self._wanted(name, moment)
        if program and program.code() is not None:
            service.program = program = None
            if wanted:
                quick = service.started and moment - service.started < timedelta(minutes=2)
                service.failures = service.failures + 1 if quick else 1
                wait = min(10 * 2**service.failures, 300)
                service.again = moment + timedelta(seconds=wait)
                known = name == "live" and self._token_ended(moment)  # Said elsewhere.
                if service.failures in (1, 4) and not known:
                    self._say(f"{service.label} stopped and will start again by itself. The "
                              f"reason is in var\\logs\\{name}.log.")  # fmt: skip
        if program and not wanted:
            # Live prices end by themselves, after saving the last ones.
            if name != "live" or moment.time() >= CLOSED or moment.time() < LIVE_FROM:
                program.stop()
                service.program = None
        elif program is None and wanted and (service.again is None or moment >= service.again):
            if service.started is None or service.started.date() != moment.date():
                if name == "live":
                    self._live_since = moment
                if name == "live" and self._token_ended(moment):
                    self._say(f"No live prices and no new scans, because {ENDED}.")
                elif name in ("live", "alerts"):
                    late = name == "live" and moment.time() > SESSION_OPEN
                    more = " The first scan comes in about ten minutes." if late else ""
                    self._say(f"{service.label} are on.{more}")
            again = service.started is not None
            service.program = self._run(name, service.arguments, keep_log=again)
            service.started, service.again = moment, None

    def _show_address(self) -> None:
        service = self._services.get("dashboard")
        program = service.program if service else None
        if self.address or program is None:
            return
        found = re.search(r"http://localhost:\d+", "\n".join(program.lines()))
        if found:
            self.address = found[0]
            self._say(f"The dashboard is at {self.address}.")

    def _real_dashboard(self) -> None:
        """The dashboard started with made-up stocks, because there was no scan yet."""
        service = self._services["dashboard"]
        if service.program:
            service.program.stop()
        service.program = service.again = None
        service.arguments = ("falcon.dashboard", "--no-browser")  # The page reloads itself.
        self._made_up, self.address = False, None

    def _watch_prices(self, moment: datetime) -> None:
        """Tells the owner's phone, once a day each, that prices flow or that they stopped."""
        if "live" not in self._services:
            return
        market = moment.weekday() < 5 and FIRST_SCAN <= moment.time() < SESSION_CLOSE
        started = self._live_since
        if started and started.date() == moment.date():
            due = started + FILL
        else:
            due = at(moment.date(), GIVE_UP)
        if not market or moment < due:
            self._flowing = None
            return
        if self._checked and moment - self._checked < timedelta(minutes=1):
            return
        self._checked = moment
        flowing, before = self._facts.prices_fresh(moment), self._flowing
        self._flowing = flowing
        if flowing:
            if before is False:
                self._say("Live prices arrive again.")
                self._tell.add("back", "Live prices arrive again, and the scans go on.", moment)
            self._tell.add("works", "Falcon is running and live prices arrive.", moment)
        elif self._token_ended(moment):  # The owner was told that, and why there are no prices.
            if before:
                self._say(f"Live prices stopped, because {ENDED}.")
        elif before:
            self._say("Live prices stopped. Falcon keeps trying.")
            self._tell.add(
                "stopped", "PROBLEM: live prices stopped, so there are no new scans. Falcon "
                "keeps trying by itself. Check the internet connection.", moment,
            )  # fmt: skip
        elif before is None:
            self._tell.add(
                "none", "No live prices arrive. That is normal on a market holiday. On any other "
                "day something is wrong: look at the Falcon window.", moment,
            )  # fmt: skip

    # Jobs

    def _count_wait(self, moment: datetime) -> None:
        """Time in which the computer slept does not count: nothing could be looked up then."""
        passed = moment - (self._ticked or moment)
        self._ticked = moment
        if self._news_for is None:
            return
        self._news_waited += max(min(passed, timedelta(minutes=1)), timedelta())
        if self._job and self._job[0].name == NEWS_JOB and self._news_waited >= NEWS_WAIT:
            self._job[1].stop()

    def _finish_job(self, moment: datetime) -> None:
        if self._job is None or self._job[1].code() is None:
            return
        (job, program), self._job = self._job, None
        if job.name == NEWS_JOB:  # Whether it helped is read from the database.
            self._again[NEWS_JOB] = moment + NEWS_AGAIN
            return
        good = program.code() in (0, 1)  # 1: a part failed, such as one stock. The rest is stored.
        soon = moment.weekday() < 5 and QUIET_UNTIL <= moment.time() < CLOSED
        if job.mark == "stocks" or (job.mark == "history" and (good or soon)):
            # In market hours also after a failure: live prices should not wait for it.
            self._stocks_ready = job.day
        if good:
            self._done[job.mark] = job.day
        else:
            last = next((x for x in reversed(program.lines()) if x.strip()), "no reason given")
            self._say(f"PROBLEM: {job.name} did not work: {last.strip()[:200]}")
            self._again[job.mark] = moment + RETRY
            if job.name == "list" or (job.name == "history" and not self._token_ended(moment)):
                self._tell.add(
                    job.name, f"PROBLEM: {job.say.partition('.')[0]} did not work. Falcon tries "
                    "again by itself. The Upstox token or the internet connection may be the "
                    "reason.", moment,
                )  # fmt: skip
        if job.name == "scan":
            line = next((x for x in program.lines() if x.startswith("Scan of ")), None)
            if line:
                self._say(line)
                if self._made_up:
                    self._real_dashboard()

    def _next(self, moment: datetime) -> Job | None:
        for find in (self._list, self._world, self._history, self._scan, self._evening):
            job = find(moment)
            if job and moment >= self._again.get(job.mark, moment):
                return job
        return None

    def _list(self, moment: datetime) -> Job | None:
        """Tried again until the market opens, because the file can be late."""
        newest, today, clock = self._facts.list_day(), moment.date(), moment.time()
        if newest is not None:
            self._has_list = True
            tried = self._list_tried
            again = tried is None or tried.date() != today or (
                clock < SESSION_OPEN and moment - tried >= RETRY
            )  # fmt: skip
            if newest >= today or today.weekday() >= 5 or clock < LIST_READY or not again:
                return None
        elif self._list_tried and moment - self._list_tried < RETRY:
            return None
        self._list_tried = moment
        return Job("list", ("falcon.universe", "refresh"), "Getting the F&O stock list.",
                   "list", today)  # fmt: skip

    def _world(self, moment: datetime) -> Job | None:
        today = moment.date()
        due = today.weekday() < 5 and WORLD_READY <= moment.time() < SESSION_CLOSE
        if not due or self._done["world"] == today:
            return None
        return Job("world", ("falcon.global_markets", "refresh"), "Looking at foreign markets.",
                   "world", today)  # fmt: skip

    def _ready(self, moment: datetime) -> bool:
        return last_finished(moment) in (self._stocks_ready, self._done["history"])

    def _history(self, moment: datetime) -> Job | None:
        """Before the market opens, the futures wait for the evening if time is short."""
        day = last_finished(moment)
        if self._ready(moment) or not self._has_list:
            return None
        if moment < self._again.get("history", moment):
            return None
        stocks, futures = self._facts.late(day)
        keys, mark = [*stocks, *futures], "history"
        trading = moment.weekday() < 5 and moment.time() < CLOSED
        if trading:
            left = (at(moment.date(), LIVE_FROM) - moment).total_seconds() / 60
            if _minutes(keys) > left:
                keys, mark = stocks, "stocks"
        if not keys:
            self._stocks_ready = day
            if mark == "history":
                self._done["history"] = day
            return None
        minutes = max(1, round(_minutes(keys)))
        say = (
            f"Loading price history of {len(keys)} instruments. This takes about {minutes} "
            "minutes, the first time much longer."
        )
        if trading:
            say += " Live prices start after that."
        return Job("history", ("falcon.data", "history", *keys), say, mark, day)

    def _scan(self, moment: datetime) -> Job | None:
        if moment.weekday() >= 5 or not FIRST_SCAN <= moment.time() < SESSION_CLOSE:
            return None
        opening = at(moment.date(), SESSION_OPEN)
        every = timedelta(minutes=self._config.scan_every_minutes)
        slot = opening + (moment - opening) // every * every
        ready = slot + timedelta(seconds=self._config.scan_delay_seconds)
        if slot == opening or slot == self._scanned or moment < ready:
            return None
        if self._live_since is None or moment < self._live_since + FILL:
            return None
        if not self._facts.prices_fresh(moment):
            if not self._waiting and self._token_ended(moment):
                self._say(f"No scans, because {ENDED}.")
            elif not self._waiting:
                self._say("Waiting for live prices before the next scan. On a market holiday "
                          "there are none.")  # fmt: skip
            self._waiting = True
            return None
        self._waiting, self._scanned = False, slot
        return Job("scan", SCAN, "", "scan", moment.date())

    def _evening(self, moment: datetime) -> Job | None:
        """After the close, or before the next opening if the window was closed then."""
        day, clock = last_finished(moment), moment.time()
        quiet = moment.weekday() >= 5 or clock >= CLOSED or clock < QUIET_UNTIL
        if not quiet or self._done["history"] != day:
            return None
        if self._done["closing"] != day and moment >= self._again.get("closing", moment):
            return self._closing(moment, day)
        work = [
            Job("events", ("falcon.events", "refresh"), "Looking up company events.",
                "events", day),
            Job("results", ("falcon.fundamentals", "refresh"), "Looking up company results.",
                "results", day),
        ]  # fmt: skip
        if moment >= at(day, INVESTORS_READY):
            work.append(
                Job("investors", ("falcon.institutional", "refresh"),
                    "Looking up FII, DII and shareholding numbers.", "investors", day)
            )  # fmt: skip
        for job in work:
            if self._done[job.mark] != day and moment >= self._again.get(job.mark, moment):
                return job
        return None

    def _closing(self, moment: datetime, day: date) -> Job | None:
        """The closing scan, once the news is fresh. The news program stopped with the market,
        and old news blocks every stock, which would look as if nothing was found."""
        if self._news_for != day:
            self._news_for, self._news_waited = day, timedelta()
            self._news_look = moment
        if moment < self._news_look:
            return None
        state, over = self._facts.news(moment), self._news_waited >= NEWS_WAIT
        if state is News.FRESH or (state is News.OLD and over):
            if state is News.OLD:
                self._say("PROBLEM: the news could not be looked up, so the closing scan uses old "
                          "news and may miss setups. The reason is in "
                          f"var\\logs\\{NEWS_JOB}.log.")  # fmt: skip
            self._news_for = None
            return Job("scan", SCAN, "Scanning on closing prices.", "closing", day)
        if state is News.SOON or moment < self._again.get(NEWS_JOB, moment):
            self._news_look = moment + timedelta(seconds=20)
            return None
        say = "" if self._news_waited else "Looking up the news for the closing scan."
        return Job(NEWS_JOB, ("falcon.news", "refresh"), say, NEWS_JOB, day)


def _minutes(keys: Sequence[str]) -> float:
    waits, rest = divmod(len(keys) * HISTORY_REQUESTS, REQUESTS)
    return waits * 30 + rest / REQUESTS_A_MINUTE
