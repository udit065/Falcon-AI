"""Whether market data is recent enough to use, allowing for hours when the market is shut."""

from __future__ import annotations

from datetime import datetime, timedelta

from falcon.contracts import DataStatus, Provenance
from falcon.core.clock import IST, SESSION_CLOSE, SESSION_OPEN


def last_market_time(as_of: datetime) -> datetime:
    """`as_of` during a session, else the last close. Weekends are skipped. Exchange holidays
    are not known here, so on a holiday the previous session's data reads as stale."""
    local = as_of.astimezone(IST)
    if local.weekday() < 5 and local.time() >= SESSION_OPEN:
        return min(local, datetime.combine(local.date(), SESSION_CLOSE, IST))
    day = local.date() - timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return datetime.combine(day, SESSION_CLOSE, IST)


def data_status(provenance: Provenance, as_of: datetime, max_age_minutes: float) -> DataStatus:
    if provenance.status is not DataStatus.VALID:
        return provenance.status
    if provenance.data_ts > as_of:
        return DataStatus.CONFLICTING
    age = last_market_time(as_of) - provenance.data_ts
    return DataStatus.STALE if age > timedelta(minutes=max_age_minutes) else DataStatus.VALID
