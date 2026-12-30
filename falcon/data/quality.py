"""The data quality engine: every data point is checked here, and every problem is counted."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any

from sqlalchemy.orm import sessionmaker

from falcon.contracts import Candle, DataStatus, OptionChain, Quote, Timeframe
from falcon.core.clock import IST, SESSION_OPEN, now
from falcon.core.db import DataQualityLog
from falcon.data.sessions import after_close, at, in_session, last_trade_time, slot


class Issue(StrEnum):
    INVALID = "INVALID"
    OUTSIDE_SESSION = "OUTSIDE_SESSION"
    NOT_CLOSED = "NOT_CLOSED"
    AFTER_CLOSE = "AFTER_CLOSE"
    FUTURE_TIME = "FUTURE_TIME"
    OUT_OF_ORDER = "OUT_OF_ORDER"
    LATE_TICK = "LATE_TICK"
    DUPLICATE = "DUPLICATE"
    CONFLICT = "CONFLICT"
    REVISED = "REVISED"
    ADJUSTED = "ADJUSTED"
    GAP = "GAP"
    SILENT = "SILENT"
    UNKNOWN_CONTRACT = "UNKNOWN_CONTRACT"
    API_FAILURE = "API_FAILURE"
    DISCONNECT = "DISCONNECT"


class QualityLog:
    """Collects issues in memory and writes one row per kind with a count.

    A noisy feed can repeat a problem thousands of times a minute, so nothing is
    written until `flush`.
    """

    def __init__(self, sessions: sessionmaker) -> None:
        self._sessions = sessions
        self._lock = threading.Lock()
        self._pending: dict[tuple[str, str, str], tuple[int, dict[str, Any]]] = {}

    def add(self, issue: Issue, source: str, subject: str, **detail: Any) -> None:
        key = (issue.value, source, subject)
        with self._lock:
            count, _ = self._pending.get(key, (0, {}))
            self._pending[key] = (count + 1, detail)

    def flush(self, at_time: datetime | None = None) -> None:
        with self._lock:
            pending, self._pending = self._pending, {}
        if not pending:
            return
        stamp = at_time or now()
        with self._sessions.begin() as session:
            for (issue, source, subject), (count, detail) in pending.items():
                session.add(
                    DataQualityLog(
                        at=stamp,
                        source=source,
                        subject=subject[:96],
                        issue=issue,
                        detail=detail,
                        count=count,
                    )  # fmt: skip
                )


def candle_problem(key: str, candle: Candle, data_ts: datetime, received: datetime) -> Issue | None:
    """Prices are already checked by the Candle model; this checks the time."""
    if data_ts > received:
        return Issue.NOT_CLOSED
    if candle.timeframe is Timeframe.D1:
        opening = at(candle.start.astimezone(IST).date(), SESSION_OPEN)
        return None if candle.start == opening else Issue.INVALID
    if after_close(key, candle.start):
        return Issue.AFTER_CLOSE
    if not in_session(key, candle.start):
        return Issue.OUTSIDE_SESSION
    if candle.timeframe is Timeframe.M5 and slot(candle.start) != candle.start:
        return Issue.INVALID
    return None


def freshness(key: str, data_ts: datetime, as_of: datetime, max_age: float) -> DataStatus:
    """STALE once the data is older than `max_age` seconds of market time.

    The last quote of a day stays usable after the close, because nothing newer can
    exist. It turns stale when the next weekday's session opens; on a holiday that is
    earlier than needed, which is the safe direction.
    """
    end = as_of.astimezone(IST)
    day = data_ts.astimezone(IST).date()
    if end.date() != day:
        following = day + timedelta(days=1)
        while following.weekday() >= 5:
            following += timedelta(days=1)
        if end >= at(following, SESSION_OPEN):
            return DataStatus.STALE
    end = min(end, last_trade_time(key, day))
    return DataStatus.STALE if (end - data_ts).total_seconds() > max_age else DataStatus.VALID


def crossed(bid: float | None, ask: float | None) -> bool:
    return bid is not None and ask is not None and ask < bid


def quote_score(quote: Quote) -> float:
    """Share of checks passed: a bid, an ask, a volume, and a last price near the book."""
    near = (
        quote.bid is not None
        and quote.ask is not None
        and quote.bid * 0.98 <= quote.ltp <= quote.ask * 1.02
    )
    checks = (quote.bid is not None, quote.ask is not None, quote.volume is not None, near)
    return sum(checks) / len(checks)


def chain_score(legs: Sequence) -> float:
    """Share of legs that have both a two-sided quote and Greeks."""
    good = sum(1 for x in legs if x.quote.bid and x.quote.ask and x.greeks is not None)
    return good / len(legs) if legs else 0.0


_ORDER = (DataStatus.VALID, DataStatus.STALE, DataStatus.CONFLICTING, DataStatus.UNKNOWN)


def worst(*statuses: DataStatus) -> DataStatus:
    return max(statuses, key=_ORDER.index)


def with_status(item: Quote | OptionChain, status: DataStatus, quality: float) -> Any:
    provenance = item.provenance.model_copy(update={"status": status, "quality": quality})
    return item.model_copy(update={"provenance": provenance})
