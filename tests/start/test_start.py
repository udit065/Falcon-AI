import base64
import json
import os
import subprocess
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from falcon.core.clock import IST
from falcon.core.db import CandleRow, UniverseMember, create_all, make_engine, session_factory
from falcon.data.config import load as load_data
from falcon.data.external import ExternalStore
from falcon.data.quality import QualityLog
from falcon.start import __main__ as start_program
from falcon.start.__main__ import write_env
from falcon.start.config import StartConfig, load
from falcon.start.day import NEWS_JOB, Day, Done, News, last_finished
from falcon.start.notices import Notices
from falcon.start.processes import Program, battery, only_one
from falcon.start.stored import Stored
from falcon.telegram.client import TelegramError

MONDAY = date(2026, 12, 28)
STOCKS, FUTURES = [f"NSE_EQ|{i}" for i in range(245)], [f"NSE_FO|{i}" for i in range(450)]
SCAN = "Scan of 28 Dec 2026 10:00 IST: 224 stocks, 0 BUY, 5 WATCH"


def at(clock, day=MONDAY):
    return datetime.combine(day, datetime.strptime(clock, "%H:%M").time(), IST)  # noqa: DTZ007


class World:
    """Stands in for the database and the programs, and moves the clock."""

    def __init__(self, path, start, *, minutes=None, codes=None, config=None, **options):
        self.moment, self.path = start, path
        self.minutes, self.codes = minutes or {}, codes or {}
        self.listed = self.moment.date() - timedelta(days=3)
        self.fresh, self.scan_stored = True, True
        self.done_history = None
        self.news_at = start  # When the news was last looked up.
        self.log, self.said = [], []
        self.running = {}
        self.phone = []
        done = Done(path / "start.json")
        options = {
            "prices": True, "alerts": True, "tell": Notices(self.phone.append, done), **options,
        }  # fmt: skip
        self.day = Day(
            self, self.run, done, config or StartConfig(), self.said.append,
            **options,
        )  # fmt: skip

    def list_day(self):
        return self.listed

    def late(self, day):
        return ([], []) if self.done_history == day else (STOCKS, FUTURES)

    def prices_fresh(self, moment):
        return self.fresh

    def has_scan(self):
        return self.scan_stored

    def news(self, moment):
        if moment - self.news_at > timedelta(minutes=110):
            return News.OLD
        mark = moment.replace(minute=moment.minute // 5 * 5, second=0)
        return News.FRESH if self.news_at <= mark else News.SOON

    def run(self, name, arguments, keep_log=False):
        world = self
        started = self.moment
        self.log.append((f"{started:%H:%M}", name, len(arguments)))
        short = ("scan", "list", "world", "history", NEWS_JOB)
        lasts = self.minutes.get(name, 2 if name in short else None)
        code = self.codes.get(name, 0)

        class Running:
            stopped = False

            def code(self):
                if self.stopped:
                    return -1
                over = lasts is not None and world.moment >= started + timedelta(minutes=lasts)
                if over and name == NEWS_JOB and code == 0:
                    world.news_at = world.moment
                return code if over else None

            def lines(self):
                if name == "scan":
                    return [SCAN]
                return ["open at http://localhost:8501."] if name == "dashboard" else ["why"]

            def stop(self, *, asked=False):
                self.stopped = True
                world.log.append((f"{world.moment:%H:%M}", f"stop {name}", 0))

        if name == "list" and code == 0:
            self.listed = started.date()
        return Running()

    def until(self, clock, day=None):
        end = at(clock, day or self.moment.date())
        while self.moment < end:
            self.day.tick(self.moment)
            self.moment += timedelta(seconds=15)
        return self

    def times(self, name):
        return [when for when, what, _ in self.log if what == name]


SHORT = {"events": 1, "results": 1, "investors": 1}


def test_a_whole_day(tmp_path):
    world = World(tmp_path, at("06:20"), minutes=SHORT).until("23:00")
    first = [name for _, name, _ in world.log[:6]]
    assert first == ["dashboard", "alerts", "list", "world", "history", "scan"]
    assert world.times("live") == ["09:00"]
    scans = world.times("scan")
    assert scans[1:4] == ["09:25", "09:35", "09:45"] and scans[-2] == "15:25"
    assert len(scans) == 39  # 37 in market hours, one on Friday's and one on today's closing prices
    assert "15:50" < world.times(NEWS_JOB)[-1] < scans[-1]
    assert world.times("history")[1] == "15:50" < scans[-1] < world.times("events")[1]
    assert world.times("investors")[1:] == ["19:30"]
    assert world.times("stop live") == ["15:50"]
    assert world.times("dashboard") == ["06:20"]


@pytest.mark.parametrize(
    "start, instruments", [("06:20", 695), ("08:50", 245), ("11:00", 245), ("16:30", 695)]
)
def test_futures_history_waits_when_the_market_is_near(tmp_path, start, instruments):
    world = World(tmp_path, at(start)).until("23:00")
    sizes = [size - 2 for _, name, size in world.log if name == "history"]
    assert sizes[0] == instruments and sizes[-1] == 695  # The evening loads everything.


def test_live_prices_wait_for_the_history_and_scans_for_live_prices(tmp_path):
    world = World(tmp_path, at("11:00"), minutes={"history": 7})
    world.fresh = False
    world.until("11:40")
    assert world.times("history") == ["11:04"] and world.times("live") == ["11:11"]
    assert world.times("scan") == []
    assert sum("market holiday" in text for text in world.said) == 1
    world.fresh = True
    world.until("11:44")
    assert world.times("scan") == ["11:40"]


def test_the_first_scan_waits_until_live_prices_have_filled_in(tmp_path):
    world = World(tmp_path, at("11:00"), minutes={"history": 7}).until("11:40")
    assert world.times("live") == ["11:11"] and world.times("scan") == ["11:21", "11:25", "11:35"]


def test_a_restart_repeats_nothing_that_is_done(tmp_path):
    World(tmp_path, at("16:00"), minutes=SHORT).until("20:00")
    again = World(tmp_path, at("20:01"), minutes=SHORT)
    again.listed = MONDAY
    again.until("23:00")
    assert [name for _, name, _ in again.log] == ["dashboard", "alerts"]


def test_the_weekend_catches_up_once_and_has_no_market_programs(tmp_path):
    saturday = date(2027, 1, 2)
    world = World(tmp_path, at("10:00", saturday), minutes=SHORT).until("18:00")
    names = [name for _, name, _ in world.log]
    assert names == [
        "dashboard", "alerts", "history", "scan", "events", "results", "investors",
    ]  # fmt: skip


def evening(tmp_path, clock, **options):
    """The news was last looked up at 15:39, just before its program ended with the market."""
    options["minutes"] = SHORT | options.get("minutes", {})
    world = World(tmp_path, at(clock), **options)
    world.listed, world.news_at = MONDAY, at("15:39")
    return world


def test_the_closing_scan_waits_for_fresh_news_also_after_a_sleep(tmp_path):
    world = evening(tmp_path, "15:51", minutes={"history": 118}).until("16:15")
    world.moment = at("17:20")  # The laptop slept.
    world.until("18:30")
    assert world.times(NEWS_JOB) == ["17:49"]
    # The news came at 17:51. A scan at 17:52 would take the time 17:50 and not see it.
    assert world.times("scan") == ["17:55"]
    assert not any("PROBLEM" in text for text in world.said)


def test_recent_news_is_not_looked_up_again(tmp_path):
    world = evening(tmp_path, "15:51").until("17:00")
    assert world.times(NEWS_JOB) == [] and world.times("scan") == ["15:53"]


def test_without_news_the_closing_scan_runs_after_a_while_and_says_so(tmp_path):
    world = evening(tmp_path, "18:00", codes={NEWS_JOB: 1}).until("19:00")
    assert 4 <= len(world.times(NEWS_JOB)) <= 6
    assert ["18:30" <= x <= "18:35" for x in world.times("scan")] == [True]
    assert sum("uses old news" in text for text in world.said) == 1
    assert world.times("events") and not world.day.busy(world.moment)


def test_a_stuck_news_look_up_is_stopped_but_sleep_does_not_count(tmp_path):
    world = evening(tmp_path, "18:00", minutes={NEWS_JOB: 500}).until("18:20")
    world.moment = at("21:00")  # The laptop slept.
    world.until("21:05")
    assert world.day.busy(world.moment) and world.times("scan") == []
    world.until("21:30")
    assert len(world.times(f"stop {NEWS_JOB}")) == 1
    assert ["21:10" <= x <= "21:15" for x in world.times("scan")] == [True]


def test_failed_work_waits_before_the_next_try_and_does_not_stop_the_rest(tmp_path):
    world = World(tmp_path, at("11:00"), codes={"history": 2, "live": 2}, minutes={"live": 0})
    world.until("12:00")
    assert len(world.times("history")) == 1
    assert any("PROBLEM: history" in text for text in world.said)
    lives = len(world.times("live"))
    assert 10 <= lives <= 20  # It is started again, with growing pauses.
    assert sum("Live prices stopped" in text for text in world.said) == 2
    evening = World(tmp_path, at("16:00"), codes={"history": 2}).until("18:00")
    assert len(evening.times("history")) == 4 and evening.times("scan") == []


def test_the_dashboard_moves_from_made_up_stocks_to_the_first_scan(tmp_path):
    world = World(tmp_path, at("10:00"))
    world.day._made_up = True
    world.until("10:40")
    assert len(world.times("dashboard")) == 2 and len(world.times("stop dashboard")) == 1


def test_without_tokens_only_the_dashboard_runs(tmp_path):
    world = World(tmp_path, at("08:00"), prices=False, alerts=False).until("20:00")
    assert [name for _, name, _ in world.log] == ["dashboard"]


def told(world):
    return [text.split("\n")[1] for text in world.phone]


def test_the_phone_hears_once_a_day_that_it_works_and_when_prices_stop(tmp_path):
    world = World(tmp_path, at("08:00")).until("10:00")
    assert told(world) == ["Falcon is running and live prices arrive."]
    assert "09:25" in world.phone[0]
    for clock in ("11:00", "13:00"):  # They stop twice.
        world.fresh = False
        world.until(clock)
        world.fresh = True
        world.until(clock.replace(":00", ":30"))
    assert len(world.phone) == 3
    assert "prices stopped" in world.phone[1] and "arrive again" in world.phone[2]
    world.until("20:00")
    assert len(world.phone) == 3


def test_the_phone_hears_when_no_prices_come_or_the_history_fails(tmp_path):
    world = World(tmp_path, at("08:00"), codes={"history": 2})
    world.fresh = False
    world.until("15:00")
    assert ["Loading price history" in world.phone[0], "holiday" in world.phone[1]] == [True, True]
    assert len(world.phone) == 2
    assert World(tmp_path, at("15:01"), prices=False).until("16:00").phone == []


def test_a_notice_waits_for_the_connection_and_is_not_repeated(tmp_path):
    sent, online = [], []

    def send(text):
        if not online:
            raise TelegramError("no network")
        sent.append(text)

    done = Done(tmp_path / "start.json")
    notices = Notices(send, done)
    notices.add("crash", "a <b> c", at("08:00"))
    online.append(True)
    notices.flush(at("08:00"))
    assert sent == []
    notices.flush(at("08:01"))
    assert len(sent) == 1 and "a &lt;b&gt; c" in sent[0]
    Notices(send, Done(tmp_path / "start.json")).add("crash", "again", at("09:00"))
    assert len(sent) == 1


def test_the_computer_stays_awake_until_the_data_is_in(tmp_path):
    world = World(tmp_path, at("06:20"), minutes=SHORT)
    awake = {}
    for clock in ("08:30", "12:00", "15:49", "15:51", "18:00", "23:00"):
        awake[clock] = world.until(clock).day.busy(world.moment)
    assert list(awake.values()) == [True, True, True, True, False, False]


def test_a_server_can_run_without_the_dashboard(tmp_path):
    world = World(tmp_path, at("09:00"), dashboard=False).until("10:00")
    assert world.times("dashboard") == [] and world.times("scan")


ON_WINDOWS_CI = os.name == "nt" and bool(os.environ.get("CI"))  # It changes the computer.
ROOT = Path(__file__).parents[2]


@pytest.mark.skipif(not ON_WINDOWS_CI, reason="needs a throwaway Windows computer")
def test_windows_starts_it_by_itself_and_stops_doing_so():
    def shell(*arguments):
        return subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", *arguments],
            capture_output=True, text=True, cwd=ROOT,
        )  # fmt: skip

    script = ("-File", r"falcon\start\windows_task.ps1", "-Do")
    turned_on = shell(*script, "on")
    assert turned_on.returncode == 0 and "Done." in turned_on.stdout, turned_on.stderr
    assert "PROBLEM" not in turned_on.stdout
    task = shell("-Command", "Export-ScheduledTask -TaskName 'Falcon AI'").stdout
    for part in ("<WakeToRun>true", "<StartWhenAvailable>true", "<ExecutionTimeLimit>PT0S",
                 "<DisallowStartIfOnBatteries>false", "Open Falcon.bat", "--unattended",
                 "<Friday"):  # fmt: skip
        assert part in task
    assert "<Saturday" not in task
    assert shell(*script, "off").returncode == 0
    assert "Falcon AI" not in shell("-Command", "Export-ScheduledTask 'Falcon AI'").stdout


@pytest.mark.skipif(not ON_WINDOWS_CI, reason="installs Falcon into .venv")
def test_the_start_file_installs_and_starts():
    ran = subprocess.run(
        ["cmd", "/c", "Open Falcon.bat", "--help"], capture_output=True, text=True, cwd=ROOT,
        stdin=subprocess.DEVNULL, timeout=900,
    )  # fmt: skip
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert "falcon.start" in ran.stdout


def test_stopping_stops_everything(tmp_path):
    world = World(tmp_path, at("09:00")).until("09:25")
    world.day.tick(at("09:26"))
    world.day.stop()
    assert {n for _, n, _ in world.log if n.startswith("stop")} >= {
        "stop dashboard", "stop alerts", "stop live", "stop news", "stop scan",
    }  # fmt: skip


@pytest.mark.parametrize(
    "moment, expected",
    [
        (at("15:49"), date(2026, 12, 25)), (at("15:50"), MONDAY),
        (at("12:00", date(2027, 1, 3)), date(2027, 1, 1)),
    ],
)  # fmt: skip
def test_last_finished(moment, expected):
    assert last_finished(moment) == expected


def test_what_the_database_has(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'x.sqlite'}"
    monkeypatch.setenv("DATABASE_URL", url)
    engine = make_engine(url)
    create_all(engine)
    seen = at("16:00")

    def bar(key, frame, start, source="upstox-history"):
        return CandleRow(instrument_key=key, timeframe=frame, start=start, open=1, high=1, low=1,
                         close=1, volume=1, source=source, data_ts=start, received_ts=seen,
                         status="VALID")  # fmt: skip

    with session_factory(engine).begin() as session:
        for name in "AB":
            session.add(
                UniverseMember(trade_date=MONDAY, symbol=name, instrument_key=f"NSE_EQ|{name}",
                               eligible=True, reason=None, source="x", data_ts=seen,
                               received_ts=seen, status="VALID")
            )  # fmt: skip
        session.add(bar("NSE_EQ|A", "1d", at("09:15")))
        session.add(bar("NSE_EQ|A", "5m", at("10:00"), "upstox-feed"))
    engine.dispose()
    stored = Stored()
    stocks, futures = stored.late(MONDAY)
    assert "NSE_EQ|B" in stocks and "NSE_EQ|A" not in stocks and futures == []
    assert stored.list_day() == MONDAY and not stored.has_scan()
    assert stored.prices_fresh(at("10:10")) and not stored.prices_fresh(at("10:16"))
    stored.close()


def test_a_scan_sees_only_news_from_before_its_five_minute_mark(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'x.sqlite'}"
    monkeypatch.setenv("DATABASE_URL", url)
    engine = make_engine(url)
    create_all(engine)
    seen = at("08:00")
    with session_factory(engine).begin() as session:
        for name in "AB":
            session.add(
                UniverseMember(trade_date=MONDAY, symbol=name, instrument_key=f"NSE_EQ|{name}",
                               eligible=True, reason=None, source="x", data_ts=seen,
                               received_ts=seen, status="VALID")
            )  # fmt: skip

    def look(clock, *about):
        log = QualityLog(session_factory(engine))
        store = ExternalStore(engine, load_data(), log, lambda: at(clock))
        for kind, symbol in about:
            store.save(kind, symbol, [])

    everything = (("world_news", None), ("news", "A"), ("news", "B"))
    stored = Stored()
    assert stored.news(at("15:50")) is News.OLD
    look("15:39", *everything)
    assert stored.news(at("15:50")) is News.FRESH and stored.news(at("17:50")) is News.OLD
    look("17:52", *everything[:2])
    assert stored.news(at("17:53")) is News.OLD  # One stock is missing.
    look("17:52", everything[2])
    assert stored.news(at("17:53")) is News.SOON and stored.news(at("17:55")) is News.FRESH
    stored.close()
    engine.dispose()


def test_a_program_is_logged_and_stopped(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ended = Program("one", ["platform"])
    while ended.code() is None:
        time.sleep(0.05)
    assert ended.code() == 0 and ended.lines()
    serving = Program("two", ["http.server", "0", "--bind", "127.0.0.1"])
    assert serving.code() is None
    serving.stop()
    assert serving.code() is not None


def test_the_battery_can_be_read():
    assert battery() in (None, *range(101))


def test_only_one_window(tmp_path):
    first = only_one(tmp_path / "lock")
    assert first and only_one(tmp_path / "lock") is None
    first.close()
    assert only_one(tmp_path / "lock")


@pytest.mark.parametrize("end", ["\n", "\r\n"])
def test_the_chat_id_changes_one_line_of_the_env_file(tmp_path, end):
    path = tmp_path / ".env"
    path.write_bytes(end.join(["\ufeffA=1", "TELEGRAM_CHAT_ID=", "B=ü"]).encode())
    write_env("TELEGRAM_CHAT_ID", "42", path)
    assert path.read_bytes().decode() == end.join(["\ufeffA=1", "B=ü", "TELEGRAM_CHAT_ID=42", ""])
    assert os.listdir(tmp_path) == [".env"]


def test_the_settings_file_is_valid():
    assert load().scan_every_minutes >= 5 and sys.version_info >= (3, 12)


def test_the_token_is_watched_while_the_window_is_open(tmp_path, monkeypatch, capsys):
    end = at("03:30", MONDAY + timedelta(days=1))
    content = base64.urlsafe_b64encode(json.dumps({"exp": int(end.timestamp())}).encode())
    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", f"head.{content.decode()}.signature")
    phone = []

    def watch():
        return start_program.TokenWatch(Notices(phone.append, Done(tmp_path / "start.json")))

    open_window, moment = watch(), end - timedelta(hours=30)
    while moment < end + timedelta(hours=3):
        open_window.look(moment)
        moment += timedelta(minutes=10)
    watch().look(moment)  # A restart shows it again, but does not send it again.
    said = [x for x in capsys.readouterr().out.splitlines() if "PROBLEM" in x]
    kinds = ["ended" if "token ended" in x else "ends" for x in said]
    assert kinds == ["ends", "ends", "ended", "ended"]
    assert len(phone) == 3 and content.decode() not in "".join([*phone, *said])


def test_an_ended_token_is_named_instead_of_other_reasons(tmp_path):
    codes, minutes = {"live": 2, "history": 2}, {"live": 1, **SHORT}
    world = World(
        tmp_path, at("08:50"), codes=codes, minutes=minutes, token_ended=lambda moment: True
    )
    world.fresh = False
    world.until("12:00")
    said = "\n".join(world.said)
    assert "No live prices and no new scans, because the Upstox token has ended." in said
    assert "No scans, because the Upstox token has ended." in said
    for wrong in ("Live prices are on", "market holiday", "start again by itself"):
        assert wrong not in said
    assert not world.phone  # The message about the token says it all.


def test_a_token_that_ends_while_prices_flow(tmp_path):
    end = at("11:00")
    world = World(tmp_path, at("08:50"), minutes=SHORT, token_ended=lambda moment: moment >= end)
    world.until("11:00")
    assert any(x.startswith("Live prices are on.") for x in world.said)
    world.fresh = False
    world.until("12:00")
    assert "Live prices stopped, because the Upstox token has ended." in world.said
    assert not any("keeps trying" in x for x in [*world.said, *world.phone])
