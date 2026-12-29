"""The interfaces between pieces. Depend on these, never on another piece's internals."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from typing import Protocol, runtime_checkable

from falcon.contracts.enums import Component, OptionType, Timeframe
from falcon.contracts.models import (
    Candle,
    Contract,
    ContractPick,
    Evidence,
    OptionChain,
    Quote,
    Stock,
)


@runtime_checkable
class MarketData(Protocol):
    """Read access to market data as it was known at `as_of`.

    Implementations must never return anything newer than `as_of`, and candles
    only once their bar has closed. Backtests and live runs share this
    interface, which is what keeps look-ahead out. Missing data is an empty
    sequence or None, never a filled-in value.
    """

    def candles(
        self, instrument_key: str, timeframe: Timeframe, as_of: datetime, limit: int
    ) -> Sequence[Candle]:
        """Oldest first, at most `limit`, closed bars only."""
        ...

    def quote(self, instrument_key: str, as_of: datetime) -> Quote | None: ...

    def chain(self, symbol: str, expiry: date, as_of: datetime) -> OptionChain | None: ...

    def chain_history(
        self, symbol: str, expiry: date, as_of: datetime, limit: int
    ) -> Sequence[OptionChain]:
        """Oldest first."""
        ...


@runtime_checkable
class Universe(Protocol):
    def stocks(self, on: date) -> Sequence[Stock]:
        """F&O stocks eligible on that day, including ones delisted since."""
        ...

    def contracts(self, symbol: str, on: date) -> Sequence[Contract]:
        """Futures and options listed on that day, not expired."""
        ...


@runtime_checkable
class EvidenceEngine(Protocol):
    name: str
    components: tuple[Component, ...]

    def evaluate(
        self, stock: Stock, as_of: datetime, data: MarketData, universe: Universe
    ) -> Sequence[Evidence]:
        """One Evidence per component. Must not raise for missing data: return unknown."""
        ...


@runtime_checkable
class ContractSelector(Protocol):
    def pick(
        self,
        stock: Stock,
        option_type: OptionType,
        as_of: datetime,
        data: MarketData,
        universe: Universe,
    ) -> ContractPick: ...
