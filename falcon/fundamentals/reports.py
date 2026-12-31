"""Reads the stored results as they were known at one moment, and compares them."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

from falcon.contracts import ExternalData, ExternalItem
from falcon.core.clock import IST
from falcon.fundamentals.config import FundamentalsConfig
from falcon.fundamentals.upstox import FINANCIALS, RATIOS, RESULTS, next_quarter, period_end

NOTES = "result_note"  # typed in by the owner
ANNOUNCEMENT = "announcement"  # the owner's calendar, written by falcon.events
# What Module 11 asks for and Upstox does not have. The owner can add these.
NOTE_NUMBERS = ("estimate_revenue", "estimate_net_profit", "ebitda", "debt", "order_book")
NOTE_TEXTS = ("segments", "guidance")


@dataclass(frozen=True)
class Report:
    end: date
    basis: str
    figures: Mapping[str, float]
    first_seen: datetime
    not_before: datetime | None  # an earlier look-up that did not have it yet
    item: ExternalItem

    @property
    def margin(self) -> float | None:
        """Net profit as a share of revenue, in percent."""
        revenue, profit = self.figures.get("revenue"), self.figures.get("net_profit")
        if revenue is None or profit is None or revenue <= 0:
            return None
        return profit / revenue * 100


@dataclass(frozen=True)
class Books:
    symbol: str
    checked: datetime | None
    quarters: tuple[Report, ...] = ()  # oldest first, all on one basis
    years: tuple[Report, ...] = ()
    ratios: Mapping[str, Any] = field(default_factory=dict)
    notes: Mapping[str, Any] = field(default_factory=dict)  # of the newest quarter
    note_items: tuple[ExternalItem, ...] = ()

    @property
    def latest(self) -> Report | None:
        return self.quarters[-1] if self.quarters else None

    @property
    def year_ago(self) -> Report | None:
        return same_period_before(self.quarters)


def same_period_before(reports: Sequence[Report]) -> Report | None:
    if not reports:
        return None
    end = reports[-1].end
    wanted = period_end(f"{end:%b} {end.year - 1}")
    return next((r for r in reports if r.end == wanted), None)


def deadline(end: date, year_end: date | None, cfg: FundamentalsConfig) -> date:
    """The last day that the law allows for the results of the period that ended on `end`."""
    month = year_end.month if year_end else 3
    days = cfg.year_deadline_days if end.month == month else cfg.quarter_deadline_days
    return end + timedelta(days=days)


def late(end: date, year_end: date | None, today: date, cfg: FundamentalsConfig) -> bool:
    """Whether Upstox should have shown the results of that period before `today`."""
    return today > deadline(end, year_end, cfg) + timedelta(days=cfg.publish_lag_days)


def read(data: ExternalData, symbol: str, as_of: datetime) -> Books:
    checked = data.external_checked(RESULTS, symbol, as_of)
    quarters = _reports(data.external(RESULTS, symbol, as_of))
    financials = data.external(FINANCIALS, symbol, as_of)
    basis = quarters[-1].basis if quarters else None
    notes, note_items = {}, []
    for item in data.external(NOTES, symbol, as_of):
        if quarters and item.payload["period"] == str(quarters[-1].end):
            notes[item.payload["field"]] = item.payload["value"]
            note_items.append(item)
    return Books(
        symbol=symbol, checked=checked, quarters=quarters,
        years=_reports([i for i in financials if i.key != RATIOS], basis),
        ratios=next((i.payload["ratios"] for i in financials if i.key == RATIOS), {}),
        notes=notes, note_items=tuple(note_items),
    )  # fmt: skip


def _reports(items: Sequence[ExternalItem], basis: str | None = None) -> tuple[Report, ...]:
    """One basis only: consolidated and standalone figures must never be compared."""
    skip = {"period", "basis", "first_seen", "not_before"}
    found = []
    for item in items:
        p = item.payload
        before = p["not_before"]
        found.append(
            Report(
                end=date.fromisoformat(p["period"]), basis=p["basis"],
                figures={k: v for k, v in p.items() if k not in skip},
                first_seen=datetime.fromisoformat(p["first_seen"]),
                not_before=datetime.fromisoformat(before) if before else None, item=item,
            )
        )  # fmt: skip
    if not found:
        return ()
    if basis is None:  # The one with the newest period; consolidated when both have it.
        basis = max(found, key=lambda r: (r.end, r.basis == "consolidated")).basis
    return tuple(sorted((r for r in found if r.basis == basis), key=lambda r: r.end))


def growth_pct(now: float | None, before: float | None) -> float | None:
    """None when the base is zero or a loss, because a percentage would say nothing then."""
    if now is None or before is None or before <= 0:
        return None
    return (now / before - 1) * 100


def published(
    books: Books, data: ExternalData, as_of: datetime, cfg: FundamentalsConfig
) -> tuple[datetime, datetime] | None:
    """The earliest and the latest time at which the newest results can have come out.

    From the owner's calendar if it has the date, and otherwise from the two look-ups between
    which they appeared. None when neither says it closely enough.
    """
    latest = books.latest
    if latest is None:
        return None
    day = known_date(data, books.symbol, latest.end, as_of)
    if day is not None and day <= latest.first_seen.astimezone(IST).date():
        start = datetime.combine(day, datetime.min.time(), IST)
        return start, start + timedelta(days=1)
    if latest.not_before is None:
        return None
    if latest.first_seen - latest.not_before > timedelta(days=cfg.max_window_days):
        return None
    return latest.not_before, latest.first_seen


def known_date(data: ExternalData, symbol: str, end: date, as_of: datetime) -> date | None:
    """The day in the owner's calendar for the results of the quarter that ended on `end`."""
    found = [
        date.fromisoformat(i.payload["date"])
        for i in data.external(ANNOUNCEMENT, symbol, as_of)
        if i.payload.get("type") == "results" and i.payload.get("date")
    ]
    fitting = [day for day in found if end < day <= next_quarter(end)]
    return max(fitting) if fitting else None


def pending(
    books: Books, data: ExternalData, as_of: datetime, until: date, cfg: FundamentalsConfig
) -> tuple[date, date] | None:
    """The quarter whose results may come out by `until` on a day that nobody has told us,
    and its deadline. None when there is none, or when its date is known."""
    latest = books.latest
    if latest is None:
        return None
    end = next_quarter(latest.end)
    if until <= end or known_date(data, books.symbol, end, as_of):
        return None
    return end, deadline(end, books.years[-1].end if books.years else None, cfg)
