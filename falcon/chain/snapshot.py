"""One option chain with unusable options taken out, and the figures read from it alone."""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import datetime

from falcon.contracts import DataStatus, OptionChain, OptionLeg, OptionType

Key = tuple[float, OptionType]
CE, PE = OptionType.CE, OptionType.PE


def oi(leg: OptionLeg) -> float | None:
    return leg.quote.oi


def volume(leg: OptionLeg) -> float | None:
    return leg.quote.volume


def mid(leg: OptionLeg) -> float | None:
    """The middle of a two-sided market. The last trade can be hours old, so it is not used."""
    q = leg.quote
    return None if q.spread_pct is None else (q.bid + q.ask) / 2  # type: ignore[operator]


@dataclass(frozen=True, slots=True)
class Snapshot:
    at: datetime
    spot: float
    legs: dict[Key, OptionLeg]
    skipped: dict[str, str]

    def strikes(self) -> list[float]:
        return sorted({s for s, _ in self.legs})

    def near(self, each_side: int) -> list[float]:
        """The strike nearest to the stock price and its neighbours."""
        strikes = self.strikes()
        if not strikes:
            return []
        middle = min(range(len(strikes)), key=lambda i: abs(strikes[i] - self.spot))
        return strikes[max(0, middle - each_side) : middle + each_side + 1]

    def total(
        self, kind: OptionType, value: Callable[[OptionLeg], float | None]
    ) -> float | None:
        """Over the options that have the figure. None when none has it."""
        values = [value(leg) for (_, k), leg in self.legs.items() if k is kind]
        found = [v for v in values if v is not None]
        return sum(found) if found else None

    def ratio(
        self, value: Callable[[OptionLeg], float | None], min_coverage: float
    ) -> float | None:
        """Puts over calls, from strikes where both are known: a gap on one side must not
        look like a change of view."""
        calls = puts = 0.0
        known = 0
        strikes = self.strikes()
        for strike in strikes:
            pair = [self.legs.get((strike, kind)) for kind in (CE, PE)]
            values = [value(leg) if leg else None for leg in pair]
            if None not in values:
                calls, puts, known = calls + values[0], puts + values[1], known + 1  # type: ignore[operator]
        if not strikes or known / len(strikes) < min_coverage or calls <= 0:
            return None
        return puts / calls

    def largest_oi(self, kind: OptionType) -> float | None:
        sizes = {s: leg.quote.oi for (s, k), leg in self.legs.items() if k is kind and leg.quote.oi}
        return max(sizes, key=lambda s: (sizes[s], -s)) if sizes else None

    def atm_iv(self) -> float | None:
        """Mean of the call and put IV at the strike nearest to the stock price."""
        for strike in self.near(0):
            pair = [self.legs.get((strike, kind)) for kind in (CE, PE)]
            ivs = [leg.greeks.iv for leg in pair if leg and leg.greeks]
            if len(ivs) == 2:
                return sum(ivs) / 2
        return None


_LIVE = (DataStatus.VALID,)
PAST = (DataStatus.VALID, DataStatus.STALE)  # an earlier snapshot is old by intention


def read(chain: OptionChain, allowed: Collection[DataStatus] = _LIVE) -> Snapshot:
    legs: dict[Key, OptionLeg] = {}
    skipped: dict[str, str] = {}
    clash: set[Key] = set()
    for leg in chain.legs:
        c = leg.contract
        if c.kind == "FUT" or c.strike is None:
            continue
        if c.symbol != chain.symbol or c.expiry != chain.expiry:
            skipped[c.trading_symbol] = "belongs to another chain"
            continue
        if leg.quote.provenance.status not in allowed:
            skipped[c.trading_symbol] = f"quote is {leg.quote.provenance.status.value}"
            continue
        key = (c.strike, OptionType(c.kind))
        old = legs.get(key)
        if old is not None and old != leg:
            times = old.quote.provenance.data_ts, leg.quote.provenance.data_ts
            if times[0] == times[1]:
                clash.add(key)
            if times[0] >= times[1]:
                continue
            clash.discard(key)
        legs[key] = leg
    for key in clash:
        skipped[legs.pop(key).contract.trading_symbol] = "two different quotes for the same time"
    return Snapshot(chain.provenance.data_ts, chain.spot, legs, skipped)
