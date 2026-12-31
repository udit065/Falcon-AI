"""When the Upstox token ends, read from the token itself. Nothing here shows or sends it."""

from __future__ import annotations

import base64
import json
from datetime import datetime, timedelta

from falcon.core.clock import IST

SOON = timedelta(days=1)
FIX = (
    "Fix: generate the Analytics Token, which lasts a year, in the Analytics tab of Upstox's "
    "Developer Apps page (https://account.upstox.com/developer/apps#analytics). Put it in the "
    ".env file as UPSTOX_ANALYTICS_TOKEN, then start this again."
)


def token_end(token: str | None) -> datetime | None:
    """None if the token does not say. Its signature is not checked: only Upstox can do that."""
    try:
        middle = (token or "").split(".")[1]
        content = json.loads(base64.urlsafe_b64decode(middle + "=" * (-len(middle) % 4)))
        return datetime.fromtimestamp(content["exp"], IST)
    except (IndexError, KeyError, TypeError, ValueError, OverflowError, OSError):
        return None


def token_ended(token: str | None, moment: datetime) -> bool:
    """False if the token does not say."""
    end = token_end(token)
    return end is not None and end <= moment


def token_warning(token: str | None, moment: datetime) -> tuple[bool, str] | None:
    """Whether the token has ended, and what to tell the owner. None if there is time left."""
    end = token_end(token)
    if end is None or end - moment > SOON:
        return None
    ended = end <= moment
    word = "ended" if ended else "ends"
    return ended, (
        f"PROBLEM: the Upstox token {word} at {end:%H:%M on %d %b %Y}. "
        f"{'There are' if ended else 'After that there are'} no new prices. {FIX}"
    )
