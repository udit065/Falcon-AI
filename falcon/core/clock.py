"""Time rules. All timestamps are timezone-aware; the market runs on IST."""

from __future__ import annotations

from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

from falcon.contracts.enums import Timeframe

IST = ZoneInfo("Asia/Kolkata")
SESSION_OPEN = time(9, 15)
SESSION_CLOSE = time(15, 30)


def now() -> datetime:
    return datetime.now(IST)


def bar_close(start: datetime, timeframe: Timeframe) -> datetime:
    """When the bar that starts at `start` is complete.

    Intraday bars are anchored to 09:15 and cut at 15:30, so the second 4H bar
    of a day runs from 13:15 to 15:30.
    """
    local = start.astimezone(IST)
    session_end = datetime.combine(local.date(), SESSION_CLOSE, IST)
    if timeframe is Timeframe.D1:
        return session_end
    return min(local + timedelta(minutes=timeframe.minutes), session_end)
