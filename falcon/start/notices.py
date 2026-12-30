"""Short Telegram messages about Falcon itself: that it works today, or what went wrong.

Each kind is sent at most once a day, also over restarts. Without a connection a message waits.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from html import escape
from typing import Protocol

from falcon.telegram.client import TelegramError

PAUSE = timedelta(minutes=1)


class Days(Protocol):
    def __getitem__(self, mark: str): ...
    def __setitem__(self, mark: str, day) -> None: ...


class Notices:
    def __init__(self, send: Callable[[str], None] | None, done: Days) -> None:
        self._send, self._done = send, done
        self._waiting: list[tuple[str, str]] = []
        self._again: datetime | None = None

    def add(self, kind: str, text: str, moment: datetime) -> None:
        """`text` must hold no key or token: it is sent as it is."""
        mark, day = f"told {kind}", moment.date()
        if self._send is None or self._done[mark] == day:
            return
        self._done[mark] = day
        self._waiting.append((kind, f"{text}\n{moment:%d %b, %H:%M}"))
        self.flush(moment)

    def flush(self, moment: datetime) -> None:
        if self._again and moment < self._again:
            return
        while self._waiting and self._send:
            try:
                self._send(f"<b>Falcon AI</b>\n{escape(self._waiting[0][1])}")
            except TelegramError as error:
                if error.final:  # Only a changed setting can help.
                    self._waiting.clear()
                self._again = moment + PAUSE
                return
            self._waiting.pop(0)
