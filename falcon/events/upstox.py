"""Corporate actions from Upstox: dividends, bonus and rights issues, splits, mergers.

Upstox refreshes them daily at 5 AM and returns recent ones, not the full history. It has no
announcements, board meetings or results dates; see `falcon.events.calendar`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, time
from typing import Any, Protocol

from falcon.contracts import ExternalData, ExternalItem, Provenance, Stock
from falcon.core.clock import IST
from falcon.events.kinds import EventType

SOURCE = "upstox-corporate-actions"
ACTIONS = "corporate_action"

_TYPES = {
    "dividend": EventType.DIVIDEND, "bonus": EventType.BONUS, "split": EventType.SPLIT,
    "stock split": EventType.SPLIT, "rights": EventType.RIGHTS, "merger": EventType.MERGER,
    "demerger": EventType.DEMERGER, "spin-off": EventType.DEMERGER,
}  # fmt: skip


class Client(Protocol):
    def get(self, path: str, params: Mapping[str, str] | None = None) -> Any: ...


class Store(Protocol):
    def save(self, kind: str, symbol: str | None, items: Sequence[ExternalItem]) -> Any: ...

    def withdraw(self, kind: str, symbol: str | None, keys: Sequence[str]) -> int: ...


def day_of(text: Any) -> date | None:
    try:
        return datetime.strptime(str(text).strip(), "%d %b %Y").date()  # noqa: DTZ007
    except ValueError:
        return None


def parse(symbol: str, data: Any, at: datetime, bad: Callable[[str], None]) -> list[ExternalItem]:
    out: dict[str, ExternalItem] = {}
    for row in data or ():
        name = str(row.get("name") or "").strip()
        details = {
            str(d.get("name", "")).strip().lower(): str(d.get("value", "")).strip()
            for d in row.get("event_details") or ()
        }
        on, announced = day_of(row.get("expiry_date")), day_of(details.get("announcement date"))
        if not name or on is None:
            bad(f"{name or 'unnamed'} {row.get('expiry_date')}")
            continue
        # The date can move, so it names the event only when nothing better does.
        key = f"{name}|{announced or on}|{details.get('dividend type', '')}"
        if key in out and out[key].payload["date"] != str(on):
            key += f"|{on}"
        amount = row.get("amount")
        # Only the day of the announcement is given. The end of it can not look ahead.
        told = datetime.combine(announced, time(23, 59), IST) if announced else at
        out[key] = ExternalItem(
            kind=ACTIONS, key=key, symbol=symbol, disclosed=True,
            payload={
                "type": _TYPES.get(name.lower(), EventType.OTHER).value, "name": name,
                "date": str(on), "announced": announced and str(announced),
                "amount": float(amount) if isinstance(amount, int | float) else None,
                "ratio": row.get("ratio"),
                "text": details.get("details") or name,
            },
            provenance=Provenance(source=SOURCE, data_ts=min(told, at), received_ts=at),
        )  # fmt: skip
    return list(out.values())


def refresh(
    stock: Stock, client: Client, store: Store, data: ExternalData, at: datetime,
    bad: Callable[[str], None],
) -> int:  # fmt: skip
    """Look one stock up and store it. Returns how many coming events were called off."""
    isin = stock.instrument_key.partition("|")[2]
    answer = client.get(f"/v2/fundamentals/{isin}/corporate-actions")
    items = parse(stock.symbol, answer, at, bad)
    today = at.astimezone(IST).date()
    keys = {i.key for i in items}
    # Past events drop off the list by themselves. An empty answer may be a fault, so it
    # cancels nothing: a warning too many is better than one too few.
    gone = [
        i.key for i in data.external(ACTIONS, stock.symbol, at)
        if items and i.key not in keys and date.fromisoformat(i.payload["date"]) >= today
    ]  # fmt: skip
    store.save(ACTIONS, stock.symbol, items)
    return store.withdraw(ACTIONS, stock.symbol, gone) if gone else 0
