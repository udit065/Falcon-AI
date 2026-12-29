"""What changed between chains: open interest, premiums, and volume against the usual level."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean

from falcon.chain.snapshot import CE, PE, Key, Snapshot, mid
from falcon.contracts import OptionLeg, OptionType


def day_oi_change(leg: OptionLeg) -> float | None:
    """Since yesterday's close, from the previous OI that comes with the chain."""
    if leg.quote.oi is None or leg.prev_oi is None:
        return None
    return leg.quote.oi - leg.prev_oi


@dataclass(frozen=True, slots=True)
class OiChange:
    ce: float
    pe: float
    base: float  # earlier OI of the same options
    spot_pct: float

    @property
    def tilt_pct(self) -> float:
        """Put OI added less call OI added, as a share of all OI."""
        return (self.pe - self.ce) / self.base * 100


def oi_change(before: Snapshot, now: Snapshot, min_coverage: float) -> OiChange | None:
    """Only options whose OI is known in both snapshots are compared."""
    moved: dict[OptionType, float] = {CE: 0.0, PE: 0.0}
    base = 0.0
    known = 0
    for key, leg in now.legs.items():
        old = before.legs.get(key)
        if old is not None and old.quote.oi is not None and leg.quote.oi is not None:
            moved[key[1]] += leg.quote.oi - old.quote.oi
            base += old.quote.oi
            known += 1
    if not now.legs or known / len(now.legs) < min_coverage or base <= 0:
        return None
    return OiChange(moved[CE], moved[PE], base, (now.spot / before.spot - 1) * 100)


def divergence(change: OiChange, min_price: float, min_tilt: float) -> str | None:
    """Price and option OI that disagree.

    The usual reading of Indian stock options, which backtests still have to prove, is that
    OI is mostly led by sellers: new call OI is resistance and new put OI is support.
    """
    if change.spot_pct >= min_price and change.tilt_pct <= -min_tilt:
        return "BEARISH"
    if change.spot_pct <= -min_price and change.tilt_pct >= min_tilt:
        return "BULLISH"
    return None


@dataclass(frozen=True, slots=True)
class Momentum:
    change_pct: float  # of the premium
    beyond_stock_pct: float | None  # what is left after delta times the stock's move


def premium_momentum(
    before: Snapshot, now: Snapshot, kind: OptionType, each_side: int
) -> Momentum | None:
    """Mean over the options near the stock price, each compared with itself."""
    raw, rest = [], []
    for strike in now.near(each_side):
        leg, old = now.legs.get((strike, kind)), before.legs.get((strike, kind))
        new_mid = mid(leg) if leg else None
        old_mid = mid(old) if old else None
        if not new_mid or not old_mid:
            continue
        raw.append((new_mid / old_mid - 1) * 100)
        if old.greeks and leg.greeks:  # type: ignore[union-attr]
            delta = (old.greeks.delta + leg.greeks.delta) / 2  # type: ignore[union-attr]
            explained = delta * (now.spot - before.spot)
            rest.append((new_mid - old_mid - explained) / old_mid * 100)
    if not raw:
        return None
    return Momentum(fmean(raw), fmean(rest) if len(rest) == len(raw) else None)


@dataclass(frozen=True, slots=True)
class Unusual:
    key: Key
    lots: float
    times_usual: float
    volume_to_oi: float | None
    oi_change: float | None
    premium_change_pct: float | None


def unusual_activity(
    now: Snapshot,
    past: Sequence[Snapshot],
    before: Snapshot | None,
    multiple: float,
    min_lots: float,
) -> list[Unusual]:
    """Options with far more volume than at the same time on earlier sessions.

    It says that something is happening, not who is behind it.
    """
    out = []
    for key, leg in now.legs.items():
        lot = leg.contract.lot_size
        earlier = [
            old.quote.volume
            for s in past
            if (old := s.legs.get(key)) is not None and old.quote.volume is not None
        ]
        if leg.quote.volume is None or len(earlier) < len(past) or not earlier:
            continue
        lots = leg.quote.volume / lot
        # A usual volume near zero would make any trade look enormous.
        usual = max(fmean(earlier) / lot, min_lots / multiple)
        if lots < min_lots or lots / usual < multiple:
            continue
        old = before.legs.get(key) if before else None
        mids = (mid(old), mid(leg)) if old else (None, None)
        out.append(
            Unusual(
                key, lots, lots / usual,
                leg.quote.volume / leg.quote.oi if leg.quote.oi else None,
                day_oi_change(leg),
                (mids[1] / mids[0] - 1) * 100 if mids[0] and mids[1] else None,
            )  # fmt: skip
        )
    return sorted(out, key=lambda u: (-u.times_usual, u.key))
