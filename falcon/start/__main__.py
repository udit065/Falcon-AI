"""Runs all of Falcon from one window. On Windows, double-click Open Falcon.bat.

    python -m falcon.start          live prices, repeated scans, Telegram alerts, dashboard
    python -m falcon.start --demo   only the dashboard, with made-up stocks
    python -m falcon.start --unattended   for a scheduled task or a server: opens no browser

Leave the window open. Close it, or press Ctrl+C, to stop everything. It is safe to start
again at any time. Paper trading (`falcon.pipeline trade`) is not part of it.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import sys
import time
import webbrowser
from datetime import date, datetime
from pathlib import Path

from falcon.core.clock import now
from falcon.core.config import load_env, secret
from falcon.core.safety import assert_paper_only
from falcon.data.token import token_ended, token_warning
from falcon.start.config import load
from falcon.start.day import Day, Done
from falcon.start.notices import Notices
from falcon.start.processes import Program, battery, only_one, stay_awake
from falcon.telegram.client import Telegram, TelegramError, own_chat

TICK_SECONDS = 3
LOW_BATTERY = 25  # percent
ADDRESS = Path("var") / "address.txt"


def say(text: str) -> None:
    print(f"{now():%H:%M}  {text}", flush=True)


def find_chat(token: str) -> str | None:
    """The chat id exists only once somebody wrote to the bot. The owner says which is theirs,
    because anybody can write to a bot."""
    telegram = Telegram(token)
    try:
        chats = telegram.chats()
    except TelegramError as error:
        say(f"Telegram alerts are off: {error}")
        return None
    finally:
        telegram.close()
    if sys.stdin and sys.stdin.isatty():
        for number, name in chats.items():
            if (
                input(f"Send alerts to the Telegram chat of {name}? Type y or n: ").strip().lower()
                == "y"
            ):
                write_env("TELEGRAM_CHAT_ID", number)
                os.environ["TELEGRAM_CHAT_ID"] = number
                return number
    say("Telegram alerts are off, because your chat is not known yet. Send your bot any message "
        "in Telegram, then close this window and start again.")  # fmt: skip
    return None


def write_env(name: str, value: str, path: Path = Path(".env")) -> None:
    """Fills in one line and leaves the others as they are."""
    with path.open(encoding="utf-8", newline="") as file:
        lines = file.read().splitlines(keepends=True)
    end = "\r\n" if lines and lines[0].endswith("\r\n") else "\n"
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += end
    kept = [x for x in lines if x.strip().lstrip("\ufeff").partition("=")[0].strip() != name]
    part = path.with_name(".env.part")
    with part.open("w", encoding="utf-8", newline="") as file:
        file.write("".join([*kept, f"{name}={value}{end}"]))
    os.replace(part, path)


def missing() -> tuple[bool, bool]:
    """Whether prices and alerts can run. Says what is not set up yet."""
    prices = bool(secret("UPSTOX_ANALYTICS_TOKEN"))
    if not prices:
        say("No prices and no scans: UPSTOX_ANALYTICS_TOKEN is empty in the .env file.")
    token, chat = secret("TELEGRAM_BOT_TOKEN"), secret("TELEGRAM_CHAT_ID")
    if not token:
        say("Telegram alerts are off: TELEGRAM_BOT_TOKEN is empty in the .env file.")
    elif not chat:
        chat = find_chat(token)
    return prices, bool(token and chat)


class TokenWatch:
    """Says once a day that the Upstox token ends soon, and once that it has ended."""

    def __init__(self, tell: Notices) -> None:
        self._tell = tell
        self._said: tuple[date, bool] | None = None

    def look(self, moment: datetime) -> None:
        found = token_warning(secret("UPSTOX_ANALYTICS_TOKEN"), moment)
        if found is None:
            return
        ended, text = found
        if self._said != (moment.date(), ended):
            self._said = moment.date(), ended
            say(text)
            self._tell.add("token ended" if ended else "token ends", text, moment)


def already_running(options: argparse.Namespace) -> int:
    if options.unattended:  # Left open since yesterday: the timer only had to wake the computer.
        return 0
    try:
        address = ADDRESS.read_text(encoding="utf-8").strip()
    except OSError:
        address = ""
    print("Falcon AI is already running in another window.")
    if re.fullmatch(r"http://localhost:\d+", address) and not options.no_browser:
        webbrowser.open(address)
        return 0
    print("Use that one, or close it first.")
    return 2


def _stop(*_) -> None:
    raise KeyboardInterrupt


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m falcon.start")
    parser.add_argument("--demo", action="store_true", help="only a dashboard of made-up stocks")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    parser.add_argument("--no-dashboard", action="store_true", help="scans and alerts only")
    parser.add_argument("--unattended", action="store_true", help="nobody is at the computer")
    options = parser.parse_args(arguments)
    if hasattr(sys.stdout, "reconfigure"):  # An older Windows window cannot print every sign.
        sys.stdout.reconfigure(errors="replace")
    if options.demo:
        from falcon.dashboard.__main__ import main as dashboard

        return dashboard(["--demo", *(["--no-browser"] if options.no_browser else [])])
    load_env()
    assert_paper_only()
    lock = only_one(Path("var") / "start.lock")
    if lock is None:
        return already_running(options)
    ADDRESS.unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, _stop)  # How a server ends a program.
    done = Done(Path("var") / "start.json")
    try:
        return run(options, done)
    except Exception as error:
        say(f"PROBLEM: Falcon stopped: {type(error).__name__}: {str(error)[:200]}")
        if phone := own_chat():
            Notices(phone.send, done).add(
                "crash", f"PROBLEM: Falcon stopped ({type(error).__name__}). Look at its window.",
                now(),
            )  # fmt: skip
            phone.close()
        return 1
    finally:
        lock.close()


def run(options: argparse.Namespace, done: Done) -> int:
    from falcon.start.stored import Stored

    print("Falcon AI. Paper trading only. Leave this window open; close it to stop everything.\n")
    prices, alerts = missing()
    if options.unattended and not prices and not alerts:
        return 0  # Trying again would not help.
    phone = own_chat() if alerts else None
    tell = Notices(phone.send if phone else None, done)
    if not prices and options.unattended:
        tell.add("token", "PROBLEM: UPSTOX_ANALYTICS_TOKEN is empty in the .env file.", now())
    token = TokenWatch(tell)
    stored = Stored()
    day = Day(
        stored, Program, done, load(), say, prices=prices, alerts=alerts, tell=tell,
        browser=not (options.no_browser or options.unattended),
        dashboard=not options.no_dashboard,
        token_ended=lambda moment: token_ended(secret("UPSTOX_ANALYTICS_TOKEN"), moment),
    )  # fmt: skip
    shown, failures = None, 0
    asked = False
    try:
        while True:
            try:
                token.look(now())
                day.tick(now())
                left = battery()
                if left is not None and left <= LOW_BATTERY and day.busy(now()):
                    tell.add("battery", f"The laptop's battery is at {left}%. Please plug it in, "
                             "or Falcon stops when it is empty.", now())  # fmt: skip
                stay_awake(day.busy(now()))
                if day.address != shown:
                    shown = day.address
                    ADDRESS.write_text(shown or "", encoding="utf-8")
                failures = 0
            except Exception as error:  # Such as a busy database; the next round tries again.
                failures += 1
                if failures == 20:  # Ten minutes. A fresh start may help.
                    raise
                say(f"PROBLEM: {type(error).__name__}: {str(error)[:200]}")
                time.sleep(30)
            time.sleep(TICK_SECONDS)
    except KeyboardInterrupt:
        asked = True
        print("Stopping. This takes a few seconds.")
        return 0
    finally:
        day.stop(asked=asked)
        stored.close()
        if phone:
            phone.close()


if __name__ == "__main__":
    raise SystemExit(main())
