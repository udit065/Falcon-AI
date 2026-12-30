"""Lets every engine ask for external items, whatever market data it was given."""

from __future__ import annotations

from typing import Any

from falcon.contracts import ExternalData


class NoExternalData:
    """Nobody looked, so everything is UNKNOWN."""

    def external(self, kind, symbol, as_of, since=None, *, backfilled=False):
        return ()

    def external_checked(self, kind, symbol, as_of):
        return None


def external_data(data: Any) -> ExternalData:
    """`data` itself when it can answer, such as the database. A made-up market cannot."""
    return data if isinstance(data, ExternalData) else NoExternalData()
