"""The event calendar of each stock: what is coming, and whether anything may be missing.

Upstox has the dates of corporate actions but not of results or board meetings, and the terms
of the NSE and BSE websites do not allow programs to collect them there. So a results date
comes from the owner (`python -m falcon.events add results ...`). Without one, the legal
deadline still tells when results can come out, and the calendar is then UNKNOWN, not empty.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

from falcon.contracts import ExternalItem, MarketData, ScheduledEvent, Stock, Timeframe
from falcon.core.clock import IST
from falcon.core.external import external_data
from falcon.events.config import EventsConfig, load
from falcon.events.kinds import EventType
from falcon.events.upstox import ACTIONS
from falcon.fundamentals import reports
from falcon.fundamentals.config import load as load_results_config

ANNOUNCEMENTS = "announcement"
_DONE = (EventType.ORDER_WIN, EventType.ORDER_CANCELLATION)  # Their date is the past.


@dataclass(frozen=True)
class Outlook:
    """`gaps` says why an event may be missing from `events`. Without gaps, none is."""

    events: tuple[tuple[EventType, ScheduledEvent], ...]
    gaps: tuple[str, ...]


def outlook(
    stock: Stock, as_of: datetime, data: MarketData, config: EventsConfig, days: int
) -> Outlook:
    """The events from today until `days` ahead that can move the price or the contract."""
    outside = external_data(data)
    today = as_of.astimezone(IST).date()
    last = today + timedelta(days=days)
    bars = data.candles(stock.instrument_key, Timeframe.D1, as_of, 1)
    price = bars[-1].close if bars else None
    found = []
    for kind in (ACTIONS, ANNOUNCEMENTS):
        for item in outside.external(kind, stock.symbol, as_of):
            on = item.payload.get("date")
            if not on or not today <= date.fromisoformat(on) <= last:
                continue
            kind_of = EventType(item.payload["type"])
            if kind_of in _DONE or _small_dividend(item, price, config):
                continue
            found.append((kind_of, _event(stock, item)))
    found.sort(key=lambda pair: (pair[1].on, pair[1].name))
    return Outlook(tuple(found), tuple(_gaps(stock, as_of, data, config, last)))


def calendar(
    stock: Stock, as_of: datetime, data: MarketData, config: EventsConfig | None = None
) -> tuple[ScheduledEvent, ...] | None:
    """For the trap check of Module 19: the known events, or None when that is not enough.

    A known event in the next few days is a reason not to buy even if others may be missing.
    """
    config = config or load()
    near = outlook(stock, as_of, data, config, config.risk_days)
    if near.events or not near.gaps:
        return tuple(event for _, event in near.events)
    return None


def _event(stock: Stock, item: ExternalItem) -> ScheduledEvent:
    p = item.payload
    name = p.get("name") or EventType(p["type"]).label
    return ScheduledEvent(
        name=name, on=date.fromisoformat(p["date"]), symbol=stock.symbol,
        provenance=item.provenance,
    )  # fmt: skip


def _small_dividend(item: ExternalItem, price: float | None, config: EventsConfig) -> bool:
    amount = item.payload.get("amount")
    if item.payload["type"] != EventType.DIVIDEND or amount is None or price is None:
        return False
    return amount / price * 100 < config.min_dividend_pct


def _gaps(stock: Stock, as_of: datetime, data: MarketData, config: EventsConfig, last: date):
    outside = external_data(data)
    checked = outside.external_checked(ACTIONS, stock.symbol, as_of)
    if checked is None:
        yield "Corporate actions have not been looked up."
    elif as_of - checked > timedelta(days=config.max_check_age_days):
        yield f"Corporate actions were last looked up on {checked.astimezone(IST):%d %b %Y}."
    rules = load_results_config()
    books = reports.read(outside, stock.symbol, as_of)
    if books.latest is None or books.checked is None:
        yield "The date of the next results is unknown."
        return
    if as_of - books.checked > timedelta(days=rules.max_check_age_days):
        yield f"Results were last looked up on {books.checked.astimezone(IST):%d %b %Y}."
        return
    waiting = reports.pending(books, outside, as_of, last, rules)
    if waiting:
        end, due = waiting
        yield f"Results for {end:%b %Y} are due by {due:%d %b %Y}, on a day not known here."
