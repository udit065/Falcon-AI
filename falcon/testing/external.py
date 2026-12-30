"""Made-up news, results and events on top of any made-up market."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from falcon.contracts import ExternalItem


class WithExternal:
    """`market` plus external items. `checked` says when each (kind, symbol) was looked up.

    A key given twice is a newer version of the same fact.
    """

    def __init__(
        self,
        market: Any,
        items: Sequence[ExternalItem] = (),
        checked: Mapping[tuple[str, str | None], datetime] | None = None,
    ) -> None:
        self.market = market
        self.items = tuple(items)
        self.checked = dict(checked or {})

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name == "market":
            raise AttributeError(name)
        return getattr(self.market, name)

    def external(self, kind, symbol, as_of, since=None, *, backfilled=False):
        newest: dict[str, ExternalItem] = {}
        for item in self.items:
            origin = item.provenance
            known = origin.data_ts if backfilled else max(origin.data_ts, origin.received_ts)
            if (item.kind, item.symbol) == (kind, symbol) and known <= as_of:
                newest[item.key] = item
        found = [i for i in newest.values() if since is None or i.provenance.data_ts >= since]
        return tuple(sorted(found, key=lambda i: i.provenance.data_ts))

    def external_checked(self, kind, symbol, as_of):
        at = self.checked.get((kind, symbol))
        return at if at is not None and at <= as_of else None
