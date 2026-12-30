"""Runs all of Falcon from one window. On Windows, double-click Open Falcon.bat.

    python -m falcon.start          live prices, repeated scans, Telegram alerts, dashboard
    python -m falcon.start --demo   only the dashboard, with made-up stocks

Leave the window open. Close it, or press Ctrl+C, to stop everything. It is safe to start
again at any time. Paper trading (`falcon.pipeline trade`) is not part of it.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from falcon.core.clock import now
from falcon.core.config import load_env, secret
from falcon.core.safety import assert_paper_only
from falcon.start.config import load
from falcon.start.day import Day, Done
from falcon.start.processes import Program, only_one, stay_awake
from falcon.telegram.client import Telegram, TelegramError

TICK_SECONDS = 3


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


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m falcon.start")
    parser.add_argument("--demo", action="store_true", help="only a dashboard of made-up stocks")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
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
        print("Falcon AI is already running in another window. Use that one, or close it first.")
        return 2
    from falcon.start.stored import Stored

    print("Falcon AI. Paper trading only. Leave this window open; close it to stop everything.\n")
    prices, alerts = missing()
    stored = Stored()
    day = Day(stored, Program, Done(Path("var") / "start.json"), load(), say, prices=prices,
              alerts=alerts, browser=not options.no_browser)  # fmt: skip
    asked = False
    try:
        while True:
            try:
                day.tick(now())
                stay_awake(day.busy)
            except Exception as error:  # Such as a busy database; the next round tries again.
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
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
