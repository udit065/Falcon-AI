"""The account valued at one moment: cash, equity, today's result and drawdown.

Everything is worked out from the fills and the market's prices at `as_of`. Fills and
recorded marks from later are ignored, so a backtest cannot see ahead. When a price is
missing or old, the values that depend on it are None.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, time, timedelta

from falcon.contracts import Account, DataStatus, MarketData, Position, Quote
from falcon.core.clock import IST, SESSION_CLOSE, SESSION_OPEN
from falcon.risk.config import RiskConfig

# How old the price that starts the day may be: covers a weekend with holidays beside it.
_OVERNIGHT = timedelta(days=6)


def last_market_time(as_of: datetime) -> datetime:
    """`as_of` during a session, else the last close. Holidays are not known here, so on a
    holiday prices read as old, which is the safe direction."""
    local = as_of.astimezone(IST)
    if local.weekday() < 5 and local.time() >= SESSION_OPEN:
        return min(local, datetime.combine(local.date(), SESSION_CLOSE, IST))
    day = local.date() - timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return datetime.combine(day, SESSION_CLOSE, IST)


def fresh_quote(data: MarketData, key: str, as_of: datetime, max_age: timedelta) -> Quote | None:
    quote = data.quote(key, as_of)
    if quote is None or quote.provenance.status is not DataStatus.VALID:
        return None
    age = last_market_time(as_of) - quote.provenance.data_ts
    return quote if quote.provenance.data_ts <= as_of and age <= max_age else None


def sale_price(quote: Quote) -> float:
    """What a long option would fetch: the bid, or the last price when there is no bid."""
    return quote.bid or quote.ltp


@dataclass(frozen=True)
class Holding:
    position: Position
    quantity: int
    price: float | None  # None: no usable price now

    @property
    def cost(self) -> float:
        return self.quantity * self.position.entry.price

    @property
    def symbol(self) -> str:
        return self.position.stock.symbol


@dataclass(frozen=True)
class Book:
    as_of: datetime
    capital: float
    cash: float
    holdings: tuple[Holding, ...]
    equity: float | None
    day_start: float | None
    day_low: float | None
    peak: float | None

    @property
    def day_pnl(self) -> float | None:
        return _minus(self.equity, self.day_start)

    @property
    def day_low_pnl(self) -> float | None:
        """The worst of today so far. A loss limit that was hit stays hit until tomorrow."""
        low = _minus(self.day_low, self.day_start)
        return None if low is None else min(low, 0.0)

    @property
    def drawdown_pct(self) -> float | None:
        fall = _minus(self.peak, self.equity)
        return None if fall is None or not self.peak else max(fall / self.peak * 100, 0.0)

    @property
    def base(self) -> float:
        """What the limits are a percentage of. It shrinks with losses, not grows with profits."""
        return max(min(self.capital, self.capital if self.equity is None else self.equity), 0.0)

    @property
    def deployed(self) -> float:
        return sum(h.cost for h in self.holdings)


def _minus(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def _cash(capital: float, account: Account, at: datetime) -> float:
    cash = capital
    for position in account.positions:
        for fill in position.fills:
            if fill.at <= at:
                sign = -1 if fill.side == "OPEN" else 1
                cash += sign * fill.quantity * fill.price - fill.costs
    return cash


def _equity(
    capital: float, account: Account, at: datetime, price: Callable[[Position], float | None]
) -> float | None:
    total = _cash(capital, account, at)
    for position in account.positions:
        if quantity := position.quantity_at(at):
            mark = price(position)
            if mark is None:
                return None
            total += quantity * mark
    return total


def build(as_of: datetime, data: MarketData, account: Account, config: RiskConfig) -> Book:
    max_age = timedelta(minutes=config.max_quote_age_minutes)

    def price(position: Position) -> float | None:
        # An option past its expiry has no price: closing it is the paper engine's job.
        if position.contract.expiry < as_of.astimezone(IST).date():
            return None
        quote = fresh_quote(data, position.contract.instrument_key, as_of, max_age)
        return sale_price(quote) if quote else None

    holdings = tuple(
        Holding(p, quantity, price(p))
        for p in account.positions
        if (quantity := p.quantity_at(as_of))
    )
    midnight = datetime.combine(as_of.astimezone(IST).date(), time(0), IST)
    before = midnight - timedelta(microseconds=1)

    def closing_price(position: Position) -> float | None:
        quote = data.quote(position.contract.instrument_key, before)
        if quote is None or not before - _OVERNIGHT <= quote.provenance.data_ts <= before:
            return None
        return sale_price(quote)

    prices = {h.position.id: h.price for h in holdings}
    equity = _equity(config.capital, account, as_of, lambda p: prices[p.id])
    day_start = _equity(config.capital, account, before, closing_price)
    known = [m for m in account.marks if m.at <= as_of]
    now = [] if equity is None else [equity]
    today = [m.equity for m in known if m.at >= midnight]
    reset = account.drawdown_reset_at
    if reset is not None and reset <= as_of:
        since = [m.equity for m in known if m.at >= reset]
    else:
        since = [config.capital, *(m.equity for m in known)]
    return Book(
        as_of=as_of,
        capital=config.capital,
        cash=_cash(config.capital, account, as_of),
        holdings=holdings,
        equity=equity,
        day_start=day_start,
        day_low=min(today + now) if equity is not None else None,
        peak=max(since + now) if equity is not None else None,
    )
