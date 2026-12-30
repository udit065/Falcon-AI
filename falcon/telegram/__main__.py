"""Telegram alerts from the command line.

    python -m falcon.telegram preview    show the alerts for a made-up stock, sends nothing
    python -m falcon.telegram chat-id    find your chat id, after you wrote to your bot
    python -m falcon.telegram test       send one test message
    python -m falcon.telegram run        send new alerts until the window is closed

All but the first need TELEGRAM_BOT_TOKEN in `.env`; `test` and `run` also TELEGRAM_CHAT_ID.
"""

from __future__ import annotations

import argparse
import html
import logging
import re
import sys
import time
from pathlib import Path

from falcon.contracts import Decision
from falcon.core.config import load_env, secret
from falcon.core.db import make_engine
from falcon.core.safety import assert_paper_only
from falcon.dashboard.read import Reader
from falcon.telegram.alerts import Alerts, Sent, follow
from falcon.telegram.client import Telegram, TelegramError
from falcon.telegram.config import load
from falcon.telegram.message import fitted

SENT = Path("var") / "telegram_sent.json"


def preview() -> int:
    from falcon.dashboard import demo  # The whole scanner; not needed otherwise.

    engine = make_engine(demo.database())
    try:
        scan = Reader(engine).scan()
    finally:
        engine.dispose()
    signals = [s for s in scan.signals if s.decision is not Decision.NO_TRADE] if scan else []
    if not signals:
        print("The made-up market has no setup to show.")
    for signal in signals[:2]:
        found = fitted(signal, load().max_lines, made_up=True)
        print(html.unescape(re.sub(r"</?b>", "", found)), end="\n\n")
    return 0


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m falcon.telegram")
    parser.add_argument("command", choices=("preview", "chat-id", "test", "run"))
    command = parser.parse_args(arguments).command
    if hasattr(sys.stdout, "reconfigure"):  # An older Windows window cannot print every sign.
        sys.stdout.reconfigure(errors="replace")
    load_env()
    assert_paper_only()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    if command == "preview":
        return preview()

    token, chat = secret("TELEGRAM_BOT_TOKEN"), secret("TELEGRAM_CHAT_ID")
    missing = [
        name
        for name, value in (("TELEGRAM_BOT_TOKEN", token), ("TELEGRAM_CHAT_ID", chat))
        if not value and (command != "chat-id" or name == "TELEGRAM_BOT_TOKEN")
    ]
    if missing or token is None:
        print(f"Alerts are off: {' and '.join(missing)} not set in .env.", file=sys.stderr)
        return 2
    telegram = Telegram(token, chat)
    try:
        if command == "chat-id":
            chats = telegram.chats()
            for number, name in chats.items():
                print(f"TELEGRAM_CHAT_ID={number}   ({name})")
            if not chats:
                print("No chat found. Open your bot in Telegram, send it any message, try again.")
            return 0 if chats else 1
        if command == "test":
            telegram.send(
                "✅ <b>Falcon AI test message</b>\nAlerts will arrive here. This is not a signal."
            )
            print("Sent. Look in Telegram.")
            return 0
        config = load()
        engine = make_engine()
        try:
            print("Waiting for new signals. Close this window to stop.")
            follow(Alerts(Reader(engine), telegram, Sent(SENT), config), config, time.sleep)
        finally:
            engine.dispose()
    except TelegramError as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        telegram.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
