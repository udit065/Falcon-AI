from __future__ import annotations

from typing import Any

from falcon.core.external import external_data


class Memo:
    """Remembers what the market data or universe behind it answered.

    Safe because an answer for a given `as_of` does not change while one stock is scanned.
    An error is not remembered.
    """

    def __init__(self, source: Any) -> None:
        self._source = source
        self._known: dict[tuple, Any] = {}

    @property
    def source(self) -> Any:
        """What this wraps. Two stocks of one scan have the same source, so an engine can use
        it to share a market-wide result between them."""
        return self._source

    def _ask(self, method: str, *arguments: Any) -> Any:
        key = (method, *arguments)
        if key not in self._known:
            self._known[key] = getattr(self._source, method)(*arguments)
        return self._known[key]

    def candles(self, instrument_key, timeframe, as_of, limit):
        """A longer answer already read serves a shorter question."""
        if limit <= 0:
            return ()
        key = ("candles", instrument_key, timeframe, as_of)
        asked, bars = self._known.get(key, (0, ()))
        if asked < limit:
            bars = tuple(self._source.candles(instrument_key, timeframe, as_of, limit))
            self._known[key] = (limit, bars)
        return bars[-limit:]

    def quote(self, instrument_key, as_of):
        return self._ask("quote", instrument_key, as_of)

    def chain(self, symbol, expiry, as_of):
        return self._ask("chain", symbol, expiry, as_of)

    def chain_history(self, symbol, expiry, as_of, limit):
        return self._ask("chain_history", symbol, expiry, as_of, limit)

    def external(self, kind, symbol, as_of, since=None, *, backfilled=False):
        key = ("external", kind, symbol, as_of, since, backfilled)
        if key not in self._known:
            self._known[key] = external_data(self._source).external(
                kind, symbol, as_of, since, backfilled=backfilled
            )
        return self._known[key]

    def external_checked(self, kind, symbol, as_of):
        key = ("external_checked", kind, symbol, as_of)
        if key not in self._known:
            self._known[key] = external_data(self._source).external_checked(kind, symbol, as_of)
        return self._known[key]

    def stocks(self, on):
        return self._ask("stocks", on)

    def contracts(self, symbol, on):
        return self._ask("contracts", symbol, on)
