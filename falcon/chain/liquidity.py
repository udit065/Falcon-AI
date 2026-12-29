"""How easily an option near the stock price can be bought, and later sold again."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from statistics import fmean, median

from falcon.chain.config import ChainConfig
from falcon.chain.snapshot import Snapshot
from falcon.contracts import OptionLeg, OptionType
from falcon.core.clock import IST, SESSION_CLOSE, SESSION_OPEN


def session_share(at: datetime) -> float:
    """How much of the trading day has passed, 0 to 1."""
    local = at.astimezone(IST)
    opening = datetime.combine(local.date(), SESSION_OPEN, IST)
    closing = datetime.combine(local.date(), SESSION_CLOSE, IST)
    return min(max((local - opening) / (closing - opening), 0.0), 1.0)


def leg_score(leg: OptionLeg, day_share: float, cfg: ChainConfig) -> float | None:
    """0 to 1, or None when a figure is missing. A wide spread cannot be made up for by high
    OI, so the spread is a ceiling and not one more item in an average."""
    q, lot = leg.quote, leg.contract.lot_size
    if q.spread_pct is None or None in (q.oi, q.volume, q.bid_qty, q.ask_qty):
        return None
    spread = (cfg.max_spread_pct - q.spread_pct) / (cfg.max_spread_pct - cfg.good_spread_pct)
    activity = fmean(
        (
            min(q.oi / lot / cfg.good_oi_lots, 1),  # type: ignore[operator]
            min(q.volume / lot / (cfg.good_volume_lots * day_share), 1),  # type: ignore[operator]
            min(min(q.bid_qty, q.ask_qty) / lot / cfg.good_depth_lots, 1),  # type: ignore[type-var]
        )
    )
    return min(max(spread, 0.0), 1.0, activity)


@dataclass(frozen=True, slots=True)
class Side:
    score: float
    spread_pct: float  # median of the near strikes
    oi_lots: float
    volume_lots: float
    legs: int  # near strikes with complete figures


def judge(snapshot: Snapshot, kind: OptionType, cfg: ChainConfig) -> Side | None:
    """From the best few near strikes, because a buyer needs one good contract, not all."""
    share = max(session_share(snapshot.at), cfg.min_session_share)
    found = []
    for strike in snapshot.near(cfg.near_strikes):
        leg = snapshot.legs.get((strike, kind))
        score = leg_score(leg, share, cfg) if leg else None
        if leg is not None and score is not None:
            found.append((score, leg))
    if not found:
        return None
    best = sorted((s for s, _ in found), reverse=True)[: cfg.best_legs]
    # Fewer known legs than wanted count as zeros: one good strike is a thin market.
    return Side(
        score=sum(best) / cfg.best_legs,
        spread_pct=median(leg.quote.spread_pct for _, leg in found),  # type: ignore[type-var]
        oi_lots=sum(leg.quote.oi / leg.contract.lot_size for _, leg in found),  # type: ignore[operator]
        volume_lots=sum(leg.quote.volume / leg.contract.lot_size for _, leg in found),  # type: ignore[operator]
        legs=len(found),
    )
