"""The interfaces between pieces. Depend on these, never on another piece's internals."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from typing import Protocol, runtime_checkable

from falcon.contracts.enums import Component, OptionType, Timeframe
from falcon.contracts.models import (
    Account,
    Candle,
    Contract,
    ContractPick,
    Evidence,
    ExternalItem,
    OptionChain,
    OptionLeg,
    PortfolioRisk,
    Quote,
    RiskAssessment,
    ScheduledEvent,
    Signal,
    Stock,
    TradePlan,
    TrapReport,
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
class ExternalData(Protocol):
    """What was known at `as_of` from outside the price feed.

    The market data object that engines receive follows this too. Read it through
    `falcon.core.external.external_data`, which also covers a source that does not.
    """

    def external(
        self,
        kind: str,
        symbol: str | None,
        as_of: datetime,
        since: datetime | None = None,
        *,
        backfilled: bool = False,
    ) -> Sequence[ExternalItem]:
        """Oldest first, the newest version of each key, without withdrawn ones. `symbol` None
        gives the items of the whole market, not those of every stock.

        An item counts from when it was both published and received. `backfilled` looks at the
        publication alone, as candles do: only for history that is loaded later and not revised.
        """
        ...

    def external_checked(self, kind: str, symbol: str | None, as_of: datetime) -> datetime | None:
        """When this kind was last looked up successfully. None means that nobody looked, so
        that no items is not mistaken for no news."""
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


@runtime_checkable
class TrapDetector(Protocol):
    def check(
        self,
        stock: Stock,
        option_type: OptionType,
        as_of: datetime,
        data: MarketData,
        *,
        evidence: Sequence[Evidence] = (),
        leg: OptionLeg | None = None,
        signals: Sequence[Signal] | None = None,
        events: Sequence[ScheduledEvent] | None = None,
        signal_id: str | None = None,
        expires_at: datetime | None = None,
    ) -> TrapReport:
        """Look for reasons not to buy `option_type`.

        `evidence` is what the engines said at `as_of`, and `leg` the option that would be
        bought. `signals` are the earlier signals and `events` the known calendar: an empty
        sequence means there are none, None means nobody looked. When an existing signal is
        checked again, `signal_id` and `expires_at` are its own.
        """
        ...


@runtime_checkable
class RiskManager(Protocol):
    """Module 21. `account` None means that nobody could read the account: no new trades."""

    def assess(
        self,
        stock: Stock,
        plan: TradePlan,
        as_of: datetime,
        data: MarketData,
        account: Account | None,
    ) -> RiskAssessment:
        """May this trade be opened now, and with how many lots? Never ask this for an exit."""
        ...

    def review(self, as_of: datetime, data: MarketData, account: Account) -> PortfolioRisk:
        """The state of the whole account."""
        ...
