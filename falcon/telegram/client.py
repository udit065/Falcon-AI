"""Sends messages through Telegram's Bot API.

The token is part of the web address there, so no address or library error may reach a log
or the screen. Every failure becomes a `TelegramError` with words of its own.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from falcon.core.config import secret

API = "https://api.telegram.org"
HELP = {
    400: "Telegram did not accept the message. Check TELEGRAM_CHAT_ID.",
    401: "Telegram does not know this bot token. Check TELEGRAM_BOT_TOKEN.",
    403: "The bot may not write to this chat. Open the bot in Telegram and press Start.",
    404: "Telegram does not know this bot token. Check TELEGRAM_BOT_TOKEN.",
}


class TelegramError(RuntimeError):
    def __init__(self, text: str, retry_after: float | None = None, final: bool = False) -> None:
        super().__init__(text)
        self.retry_after = retry_after
        self.final = final
        """True when trying again cannot help until a setting is changed."""


def own_chat() -> Telegram | None:
    """For messages to the owner. None if Telegram is not set up."""
    token, chat = secret("TELEGRAM_BOT_TOKEN"), secret("TELEGRAM_CHAT_ID")
    return Telegram(token, chat) if token and chat else None


class Telegram:
    def __init__(
        self, token: str, chat_id: str | None = None, transport: httpx.BaseTransport | None = None
    ) -> None:
        # httpx logs every address at INFO level.
        for name in ("httpx", "httpcore"):
            logging.getLogger(name).setLevel(logging.WARNING)
        self._token = token
        self._chat = chat_id
        self._http = httpx.Client(timeout=20, transport=transport)

    def __repr__(self) -> str:
        return "Telegram()"

    def close(self) -> None:
        self._http.close()

    def _call(self, method: str, payload: dict[str, Any]) -> Any:
        problem = None
        try:
            answer = self._http.post(f"{API}/bot{self._token}/{method}", json=payload)
            body = answer.json()
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            problem = f"Telegram could not be reached ({type(error).__name__})."
        except ValueError:
            problem = f"Telegram gave an unreadable answer (HTTP {answer.status_code})."
        if problem:  # Raised here, so that the original error is not attached to it.
            raise TelegramError(problem)
        if isinstance(body, dict) and body.get("ok"):
            return body.get("result")
        code = answer.status_code
        if code == 429:
            details = body.get("parameters") if isinstance(body, dict) else None
            wait = (details or {}).get("retry_after", 30)
            raise TelegramError(f"Telegram asks to wait {wait} seconds.", retry_after=float(wait))
        raise TelegramError(
            HELP.get(code, f"Telegram refused the request (HTTP {code})."), final=code in HELP
        )

    def send(self, html: str) -> None:
        self._call(
            "sendMessage",
            {
                "chat_id": self._chat,
                "text": html,
                "parse_mode": "HTML",
                "link_preview_options": {"is_disabled": True},
            },
        )

    def chats(self) -> dict[str, str]:
        """Id and name of each chat that wrote to the bot in the last day."""
        found = {}
        for update in self._call("getUpdates", {"timeout": 0}) or ():
            for part in update.values():
                chat = part.get("chat") if isinstance(part, dict) else None
                if chat:
                    found[str(chat["id"])] = chat.get("title") or chat.get("first_name") or "?"
        return found
