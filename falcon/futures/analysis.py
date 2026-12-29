"""The calculations of Module 6. Prices, volumes and OI in; no rules about direction here."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from enum import StrEnum

from falcon.contracts import Candle, Contract, MarketData, Timeframe, Universe
from falcon.core.clock import IST, SESSION_CLOSE, bar_close
from falcon.futures.bars import TF, Bars, day


class Buildup(StrEnum):
    LONG_BUILDUP = "LONG BUILDUP"  # price up, OI up: new buyers are the keener side
    SHORT_BUILDUP = "SHORT BUILDUP"  # price down, OI up: new sellers are
    SHORT_COVERING = "SHORT COVERING"  # price up, OI down: sellers are closing
    LONG_UNWINDING = "LONG UNWINDING"  # price down, OI down: buyers are closing
    NONE = "NO CLEAR BUILDUP"


def classify(price_pct: float, oi_pct: float, min_price: float, min_oi: float) -> Buildup:
    if abs(price_pct) < min_price or abs(oi_pct) < min_oi:
        return Buildup.NONE
    if oi_pct > 0:
        return Buildup.LONG_BUILDUP if price_pct > 0 else Buildup.SHORT_BUILDUP
    return Buildup.SHORT_COVERING if price_pct > 0 else Buildup.LONG_UNWINDING


@dataclass(frozen=True, slots=True)
class Future:
    contract: Contract
    bars: Bars

    @property
    def name(self) -> str:
        return f"{self.contract.expiry:%b %Y}"


@dataclass(frozen=True, slots=True)
class Move:
    """Price of one contract, and OI over all months, so that a rollover is not a change."""

    price_pct: float
    oi_before: float
    oi_now: float

    @property
    def oi_change(self) -> float:
        return self.oi_now - self.oi_before

    @property
    def oi_pct(self) -> float:
        return self.oi_change / self.oi_before * 100


def measure(
    futures: Sequence[Future],
    active: Future,
    before: datetime,
    now: datetime,
    material: float,
    max_age: timedelta,
) -> Move | str:
    """The change between two moments, or the reason it is not known.

    A month counts only when its OI is known at both moments. If a month that matters is
    known at one of them only, the total would show a change that never happened.
    """

    def oi(future: Future, at: datetime) -> float | None:
        bar = future.bars.last_at(at)
        return bar.oi if bar and bar_close(bar.start, TF) >= at - max_age else None

    start, end = active.bars.last_at(before), active.bars.last_at(now)
    if start is None or end is None or day(start) != before.astimezone(IST).date():
        return f"no {active.name} price at {before.astimezone(IST):%d %b %H:%M}"
    pairs, partial = [], []
    for future in futures:
        old_oi, new_oi = oi(future, before), oi(future, now)
        if old_oi is not None and new_oi is not None:
            pairs.append((old_oi, new_oi))
        else:
            known = [c.oi for c in future.bars.items if c.oi is not None]
            if future is active or not known:
                return f"open interest of {future.name} is missing"
            partial.append((future, known[-1]))
    oi_before, oi_now = (sum(p[i] for p in pairs) for i in (0, 1))
    for future, size in partial:
        if size > material * oi_now:
            return f"open interest of {future.name} is incomplete"
    if oi_before <= 0:
        return "open interest was zero"
    return Move((end.close / start.close - 1) * 100, oi_before, oi_now)


def relative_volume(
    futures: Sequence[Future], session: date, sessions: int, least: int
) -> float | None:
    """Today's volume against the average for the same times of day on earlier sessions.

    Matching by time of day keeps a morning from always looking quiet, and a bar
    that is missing today is left out of the average as well.
    """
    by_day: dict[date, dict[object, float]] = defaultdict(lambda: defaultdict(float))
    for future in futures:
        for c in future.bars.items:
            by_day[day(c)][c.start.astimezone(IST).time()] += c.volume
    today = by_day.get(session, {})
    past = [by_day[d] for d in sorted(by_day) if d < session][-sessions:]
    past = [p for p in past if all(slot in p for slot in today)]
    if not today or len(past) < least:
        return None
    normal = sum(p[slot] for p in past for slot in today) / len(past)
    return sum(today.values()) / normal if normal > 0 else None


@dataclass(frozen=True, slots=True)
class Basis:
    pct: float  # futures price over stock price
    fair_pct: float  # what interest until expiry explains

    @property
    def excess_pct(self) -> float:
        return self.pct - self.fair_pct


def basis(future: Future, spot: Bars, session: date, rate: float) -> Basis | None:
    """At the session's last bar that both the stock and the future have."""
    stock = {c.start: c.close for c in spot.items if day(c) == session}
    both = [c for c in future.bars.items if c.start in stock]
    if not both:
        return None
    return _basis(both[-1], stock[both[-1].start], future.contract.expiry, rate)


def _basis(bar: Candle, stock_price: float, expiry: date, rate: float) -> Basis:
    at = bar_close(bar.start, TF)
    years = (datetime.combine(expiry, SESSION_CLOSE, IST) - at).total_seconds() / (365 * 86_400)
    return Basis((bar.close / stock_price - 1) * 100, rate * years * 100)


@dataclass(frozen=True, slots=True)
class Rollover:
    rolled_pct: float  # share of OI already in the later months
    cost_pct: float | None  # next month's price over this month's


def rollover(bars: Sequence[tuple[Contract, Candle | None]]) -> Rollover | None:
    """From the newest bar of each month, nearest expiry first."""
    known = [(c, b) for c, b in bars if b is not None and b.oi is not None]
    total = sum(b.oi for _, b in known)
    if len(known) < 2 or known[0][0] is not bars[0][0] or total <= 0:
        return None
    near, following = known[0][1], known[1][1]
    cost = (following.close / near.close - 1) * 100 if following.start == near.start else None
    return Rollover((total - near.oi) / total * 100, cost)


def futures_of(universe: Universe, symbol: str, on: date) -> list[Contract]:
    """Nearest first, one for each expiry."""
    found = {c.expiry: c for c in universe.contracts(symbol, on) if c.kind == "FUT"}
    return [found[e] for e in sorted(found) if e >= on]


def past_rollovers(
    symbol: str, expiry: date, days_left: int, cycles: int, data: MarketData, universe: Universe
) -> list[float]:
    """Rolled share at the same number of days before each earlier expiry."""
    out = []
    for _ in range(cycles):
        # Monthly expiries are 28 or 35 days apart, a few days less or more around holidays.
        # So 40 days back is always before the previous expiry and after the one before it.
        earlier = futures_of(universe, symbol, expiry - timedelta(days=40))
        if not earlier or earlier[0].expiry >= expiry:
            break
        expiry = earlier[0].expiry
        # Late in the evening, because a daily bar is final only after the closing auction.
        close = datetime.combine(expiry - timedelta(days=days_left), time(23, 0), IST)
        months = futures_of(universe, symbol, close.date())
        bars = []
        for contract in months:
            found = data.candles(contract.instrument_key, Timeframe.D1, close, 1)
            fresh = found and close - found[-1].start < timedelta(days=5)
            bars.append((contract, found[-1] if fresh else None))
        past = rollover(bars) if months and months[0].expiry == expiry else None
        if past is not None:
            out.append(past.rolled_pct)
    return out
