"""Turns Upstox's company fundamentals into external items.

Checked in Upstox's documentation and developer forum on 30 December 2026:

- Quarterly figures are revenue, "operating profit" and net profit for the last four quarters.
  In the documented example "operating profit" equals the profit before tax of the full
  statement, so it is called that here. It is not EBITDA.
- The full statements are yearly only, for four years.
- No answer says when a result was published. So an item is stamped when it was first seen, and
  `not_before` keeps the look-up before that, at which it was not there yet.
"""

from __future__ import annotations

import calendar
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, timedelta
from typing import Any, Protocol

from falcon.contracts import ExternalData, ExternalItem, Provenance, Stock

SOURCE = "upstox-fundamentals"
RESULTS = "results"  # quarterly figures
FINANCIALS = "financials"  # yearly statements and ratios
RATIOS = "ratios"
BASES = ("consolidated", "standalone")

_SUMMARY = {
    "revenue": "revenue", "operating_profit": "profit_before_tax", "net_profit": "net_profit",
}  # fmt: skip
_FULL = {
    "total revenue": "total_revenue", "profit before tax": "profit_before_tax",
    "profit after tax": "net_profit", "eps - basic": "eps_basic", "eps - diluted": "eps_diluted",
}  # fmt: skip
_CASH = {
    "operating": "cash_from_operations", "investing": "cash_from_investing",
    "financing": "cash_from_financing",
}  # fmt: skip
Report = Callable[[str], None]


class Client(Protocol):
    def get(self, path: str, params: Mapping[str, str] | None = None) -> Any: ...


class Store(Protocol):
    def save(self, kind: str, symbol: str | None, items: Sequence[ExternalItem]) -> Any: ...


def isin_of(stock: Stock) -> str:
    return stock.instrument_key.partition("|")[2]


def period_end(label: Any) -> date | None:
    """'Mar 2026' is the period that ended on 31 March 2026."""
    try:
        first = datetime.strptime(str(label).strip(), "%b %Y").date()  # noqa: DTZ007
    except ValueError:
        return None
    return first.replace(day=calendar.monthrange(first.year, first.month)[1])


def next_quarter(end: date) -> date:
    """The last day of the quarter after the one that ended on `end`."""
    first = (end + timedelta(days=1)).replace(day=1)
    later = (first + timedelta(days=95)).replace(day=1)
    return later - timedelta(days=1)


def number(value: Any) -> float | None:
    """None for anything that is not a plain number: a gap is never read as 0."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        found = float(str(value).replace(",", "").rstrip("% "))
    except ValueError:
        return None
    return found if math.isfinite(found) else None


def _collect(
    out: dict[date, dict[str, float]], rows: Any, name: str, fields: Mapping[str, str],
    bad: Report,
) -> None:  # fmt: skip
    for row in rows or ():
        field = fields.get(str(row.get(name, "")).strip().lower())
        if field is None:
            continue
        for entry in row.get("history") or ():
            end, value = period_end(entry.get("period")), number(entry.get("value"))
            if end is None or value is None:
                bad(f"{field} {entry.get('period')}")
                continue
            out.setdefault(end, {})[field] = value


def quarters(data: Any, bad: Report) -> dict[date, dict[str, float]]:
    out: dict[date, dict[str, float]] = {}
    if (data or {}).get("time_period") == "quarterly":
        _collect(out, data.get("income_statement"), "category", _SUMMARY, bad)
    return out


def years(income: Any, balance: Any, cash: Any, bad: Report) -> dict[date, dict[str, float]]:
    out: dict[date, dict[str, float]] = {}
    if (income or {}).get("time_period") == "yearly":
        _collect(out, income.get("full_statement"), "particular", _FULL, bad)
        # The summary can be a year ahead of the full statement.
        _collect(out, income.get("income_statement"), "category", _SUMMARY, bad)
    for entry in (balance or {}).get("history") or ():
        end = period_end(entry.get("period"))
        if end is None:
            bad(f"balance sheet {entry.get('period')}")
            continue
        for name, field in (("total_asset", "assets"), ("total_liability", "liabilities")):
            value = number(entry.get(name))
            if value is not None:
                out.setdefault(end, {})[field] = value
    _collect(out, (cash or {}).get("cash_flow"), "category", _CASH, bad)
    return out


def ratios(data: Any) -> dict[str, dict[str, float | None]]:
    return {
        str(row["name"]): {
            "company": number(row.get("company_value")), "sector": number(row.get("sector_value")),
        }
        for row in data or ()
        if row.get("name")
    }  # fmt: skip


def _items(
    kind: str, symbol: str, basis: str, found: Mapping[date, Mapping[str, float]],
    known: Mapping[str, ExternalItem], before: datetime | None, at: datetime,
    late: Callable[[date], bool] = lambda end: False,
) -> list[ExternalItem]:  # fmt: skip
    """`before` is the last look-up that would have shown a new period of this basis."""
    out = []
    names = ("first_seen", "not_before")
    for end, figures in sorted(found.items()):
        key = f"{basis}|{end}"
        old = known.get(key)
        # A corrected figure is not a new result, so it keeps the time of the first one. Neither
        # is a period that the other basis has shown before: a company files both together.
        old = old or next((known[k] for b in BASES if (k := f"{b}|{end}") in known), None)
        if old:
            times = {name: old.payload[name] for name in names}
        else:
            # Late means that Upstox caught up, which does not say when the results came out.
            since = None if before is None or late(end) else before.isoformat()
            times = {"first_seen": at.isoformat(), "not_before": since}
        out.append(
            _item(kind, symbol, key, {"period": str(end), "basis": basis, **times, **figures}, at)
        )
    return out


def _item(kind: str, symbol: str, key: str, payload: dict, at: datetime) -> ExternalItem:
    return ExternalItem(
        kind=kind, key=key, symbol=symbol, disclosed=True, payload=payload,
        provenance=Provenance(source=SOURCE, data_ts=at, received_ts=at),
    )  # fmt: skip


def refresh(
    stock: Stock, client: Client, store: Store, data: ExternalData, at: datetime,
    details_after: timedelta, late: Callable[[date], bool], bad: Report,
) -> list[date]:  # fmt: skip
    """Look one stock up and store it. Returns the quarters that are new since the last time.

    `late` says whether the results of a period should have been out for some time already.
    One request on most days, and two while the basis in use is late. Four more when there is a
    new quarter, or when the yearly figures were last read longer than `details_after` ago.
    """
    symbol, base = stock.symbol, f"/v2/fundamentals/{isin_of(stock)}"
    known = {i.key: i for i in data.external(RESULTS, symbol, at)}
    before = data.external_checked(RESULTS, symbol, at)
    read = data.external_checked(FINANCIALS, symbol, at)
    details_due = read is None or at - read > details_after
    newest = max(map(_rank, known.values()), default=None)

    best: tuple[date, bool] | None = None
    basis, found = BASES[0], {}
    for asked in _order(newest, details_due):
        answer = client.get(
            f"{base}/income-statement", {"type": asked, "time_period": "quarterly"}
        )
        got = quarters(answer, bad)
        if not got:
            continue
        rank = (max(got), asked == BASES[0])
        if best is None or rank > best:
            best, basis, found = rank, asked, got
        # Upstox can go on showing one basis that ended years ago while the other is current.
        behind = newest is not None and rank[0] < newest[0]
        if not behind and not late(next_quarter(rank[0])):
            break
    switched = newest is not None and basis != _basis(newest)
    items = _items(
        RESULTS, symbol, basis, found, known, None if switched else before, at, late
    )  # fmt: skip
    store.save(RESULTS, symbol, items)
    new = [i for i in items if i.key not in known]

    if found and (new or details_due):
        full = {"type": basis, "fs": "true"}
        yearly = years(
            client.get(f"{base}/income-statement", {**full, "time_period": "yearly"}),
            client.get(f"{base}/balance-sheet", full),
            client.get(f"{base}/cash-flow", full),
            bad,
        )
        old = {i.key: i for i in data.external(FINANCIALS, symbol, at)}
        details = _items(FINANCIALS, symbol, basis, yearly, old, read, at)
        table = ratios(client.get(f"{base}/key-ratios"))
        if table:
            details.append(_item(FINANCIALS, symbol, RATIOS, {"ratios": table}, at))
        store.save(FINANCIALS, symbol, details)
    periods = {i.payload["period"] for i in known.values()}
    fresh = (i.payload["period"] for i in new if i.payload["period"] not in periods)
    return [date.fromisoformat(period) for period in fresh] if before else []


def _rank(item: ExternalItem) -> tuple[date, bool]:
    """The newest period wins; consolidated when both have it. `reports` chooses the same way."""
    return date.fromisoformat(item.payload["period"]), item.payload["basis"] == BASES[0]


def _basis(rank: tuple[date, bool]) -> str:
    return BASES[0] if rank[1] else BASES[1]


def _order(newest: tuple[date, bool] | None, details_due: bool) -> tuple[str, ...]:
    """The basis in use first, so that one request is enough on most days. When the yearly
    figures are due, consolidated gets another chance."""
    if newest is None or details_due or _basis(newest) == BASES[0]:
        return BASES
    return tuple(reversed(BASES))
