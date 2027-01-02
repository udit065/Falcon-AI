"""Module 22: what to sell of one long option, and where its stop is now.

`advance` takes the position as it was after the last check and moves it to `now`: first
through the option's 5-minute bars that closed since then, then to the current bid. So a
program that was switched off for an hour finds the stop that was hit in that hour. It reads
no database and stores nothing, which lets live runs and backtests use the same rules.

Rules, on the unfavourable side:
- All levels are bid prices, because that is what a seller gets. Half the spread is taken off
  the traded prices in bars, and only off those: a stop is a bid already.
- In a bar, the stop comes before the targets, and it is the stop that was in force when the
  bar began.
- A stop sells at the price found, which after a gap is worse than the stop. A target never
  sells for more than the target.
- The stop only rises.
- Without a fresh two-sided price nothing is sold; there is a warning instead.

Everything sold here closes a long option. `Sale.quantity` can never pass what is held.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Annotated

from pydantic import AwareDatetime, Field

from falcon.contracts import (
    Bias,
    Component,
    Contract,
    DataStatus,
    Evidence,
    MarketData,
    OptionType,
    Quote,
    Stock,
    Timeframe,
    TradePlan,
)
from falcon.contracts.models import Model, Price
from falcon.core.clock import IST, SESSION_OPEN
from falcon.data.sessions import FIVE_MINUTES, at, day_final_time, last_trade_time, market_open
from falcon.management.config import ManagementConfig

Amount = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Reason(StrEnum):
    STOP = "STOP"
    BREAKEVEN = "BREAKEVEN STOP"
    TRAILING = "TRAILING STOP"
    TARGET_1 = "TARGET 1"
    TARGET_2 = "TARGET 2"
    TARGET_3 = "TARGET 3"
    TIME = "TIME"
    EXPIRY = "EXPIRY NEAR"
    IV = "IV FELL"
    THETA = "TIME DECAY"
    MOMENTUM = "MOMENTUM TURNED"
    INVALID = "SETUP INVALID"
    EVIDENCE = "EVIDENCE TURNED"
    SETTLED = "SETTLED AT EXPIRY"
    ADJUSTED = "CONTRACT ADJUSTED"


_TARGETS = (Reason.TARGET_1, Reason.TARGET_2, Reason.TARGET_3)


class StopLevel(Model):
    at: AwareDatetime
    price: Price
    kind: Reason


class Held(Model):
    """An open position with everything that must survive a restart."""

    stock: Stock
    plan: TradePlan
    bought_at: AwareDatetime
    paid: Price
    breakeven: Price = Field(description="The bid that returns the premium and all charges")
    opened: Annotated[int, Field(gt=0, description="Shares bought")]
    quantity: Annotated[int, Field(ge=0, description="Shares still held")]
    stops: tuple[StopLevel, ...] = Field(min_length=1, description="Oldest first, rising")
    peak: Amount = Field(description="Highest bid seen")
    targets_hit: Annotated[int, Field(ge=0, le=3)] = 0
    bars_from: AwareDatetime
    half_spread: Amount
    last_bid: Price
    last_bid_at: AwareDatetime
    entry_iv: Annotated[float, Field(gt=0)] | None = None

    @classmethod
    def bought(
        cls, stock: Stock, plan: TradePlan, quote: Quote, now: datetime, paid: float,
        breakeven: float, quantity: int, iv: float | None,
    ) -> Held:  # fmt: skip
        if quote.bid is None or quote.ask is None:
            raise ValueError("Bought without a two-sided price.")
        opening = at(now.astimezone(IST).date(), SESSION_OPEN)
        # The bar running at the entry also holds prices from before it, so it is left out.
        first_bar = opening + ((now - opening) // FIVE_MINUTES + 1) * FIVE_MINUTES
        return cls(
            stock=stock, plan=plan, bought_at=now, paid=paid, breakeven=breakeven,
            opened=quantity, quantity=quantity, peak=quote.bid, bars_from=first_bar,
            stops=(StopLevel(at=now, price=plan.stop_loss, kind=Reason.STOP),),
            half_spread=(quote.ask - quote.bid) / 2, last_bid=quote.bid, last_bid_at=now,
            entry_iv=iv,
        )  # fmt: skip

    @property
    def stop(self) -> StopLevel:
        return self.stops[-1]

    @property
    def risk(self) -> float:
        """R: rupees a share between the price paid and the first stop."""
        return self.paid - self.stops[0].price

    def stop_at(self, moment: datetime) -> StopLevel:
        return next((s for s in reversed(self.stops) if s.at <= moment), self.stops[0])


class Sale(Model):
    """Part or all of a position to close. `price` is before slippage and charges."""

    quantity: Annotated[int, Field(gt=0)]
    price: Amount
    at: AwareDatetime
    reason: Reason
    detail: str
    slips: bool = Field(description="False for a limit order or a settlement")


class Advice(Model):
    held: Held
    sales: tuple[Sale, ...] = ()
    warnings: tuple[str, ...] = ()


def booked_lots(lots: int, target: int, shares: Sequence[float]) -> int:
    """Lots of a position sold in all once a target (1 to 3) is reached. The last sells the rest."""
    return lots if target == 3 else math.floor(lots * shares[target - 1] + 0.5)


def usable(quote: Quote | None, now: datetime, max_age_minutes: float) -> bool:
    """Whether an order could be filled at this quote now."""
    return (
        quote is not None
        and market_open(now)
        and quote.provenance.status is DataStatus.VALID
        and quote.spread_pct is not None
        and quote.provenance.data_ts <= now
        and now - quote.provenance.data_ts <= timedelta(minutes=max_age_minutes)
    )


def deadline(contract: Contract, bought_at: datetime, cfg: ManagementConfig):
    """When the position is closed whatever its price, and why."""
    hold = bought_at + timedelta(days=cfg.holding_days)
    out = at(contract.expiry - timedelta(days=cfg.expiry_exit_days), SESSION_OPEN)
    if out <= hold:
        return out, Reason.EXPIRY, f"The option expires on {contract.expiry:%d %b %Y}."
    return hold, Reason.TIME, f"{cfg.holding_days:g} days is the longest that a trade is kept."


def sell_all(held: Held, price: float, now: datetime, reason: Reason, detail: str) -> Advice:
    """Close what is left at a price that slips. For an exit that another engine asked for."""
    walk = _Walk(held)
    walk.sell(walk.held.quantity, price, now, reason, detail)
    return walk.advice()


def advance(
    held: Held,
    now: datetime,
    data: MarketData,
    cfg: ManagementConfig,
    evidence: Sequence[Evidence] = (),
    listed: Contract | None = None,
) -> Advice:
    """`listed` is the contract as the exchange lists it today, or None if nobody looked."""
    walk = _Walk(held, cfg)
    contract = held.plan.contract
    if listed is not None and listed.strike != contract.strike:
        walk.sell(
            held.quantity, held.last_bid, now, Reason.ADJUSTED,
            f"The strike changed from {contract.strike:g} to {listed.strike or 0:g}, a corporate "
            f"action. Closed at the last bid before it, {held.last_bid:.2f}.",
        )  # fmt: skip
        return walk.advice()

    quote = data.quote(contract.instrument_key, now)
    fresh = usable(quote, now, cfg.max_quote_age_minutes)
    if fresh:
        walk.change(half_spread=(quote.ask - quote.bid) / 2)
    walk.bars(_new_bars(walk.held, now, data))
    if walk.held.quantity and fresh:
        walk.bid(quote.bid, now)
        walk.soft_exits(quote.bid, now, data, evidence)
    if walk.held.quantity and now >= _settled_at(held):
        walk.settle(now, data)
    elif walk.held.quantity and not fresh and market_open(now):
        walk.warnings.append(
            f"{contract.trading_symbol} has no fresh bid and ask, so its stop and targets "
            "cannot be checked."
        )
    return walk.advice()


def _new_bars(held: Held, now: datetime, data: MarketData):
    if now < held.bars_from + FIVE_MINUTES:
        return ()
    days = (now.astimezone(IST).date() - held.bars_from.astimezone(IST).date()).days
    count = (days + 1) * 75
    bars = data.candles(held.plan.contract.instrument_key, Timeframe.M5, now, count)
    return [b for b in bars if b.start >= held.bars_from]


def _settled_at(held: Held) -> datetime:
    day = held.plan.contract.expiry
    return max(
        last_trade_time(held.plan.contract.instrument_key, day),
        day_final_time(held.stock.instrument_key, day),
    )


class _Walk:
    """One pass over a position. Keeps the changes until `advice`."""

    def __init__(self, held: Held, cfg: ManagementConfig | None = None) -> None:
        self.held = held
        self.cfg = cfg or ManagementConfig()
        self.sales: list[Sale] = []
        self.warnings: list[str] = []

    def advice(self) -> Advice:
        return Advice(held=self.held, sales=tuple(self.sales), warnings=tuple(self.warnings))

    def change(self, **values) -> None:
        self.held = self.held.model_copy(update=values)

    def sell(
        self, quantity: int, price: float, moment: datetime, reason: Reason, detail: str,
        slips: bool = True,
    ) -> None:  # fmt: skip
        quantity = min(quantity, self.held.quantity)
        if quantity <= 0:
            return
        self.sales.append(
            Sale(quantity=quantity, price=max(price, 0.0), at=moment, reason=reason,
                 detail=detail, slips=slips)
        )  # fmt: skip
        self.change(quantity=self.held.quantity - quantity)

    # Prices

    def bars(self, bars) -> None:
        half = self.held.half_spread
        until, reason, why = deadline(self.held.plan.contract, self.held.bought_at, self.cfg)
        for bar in bars:
            if not self.held.quantity:
                return
            end = bar.start + FIVE_MINUTES
            stop = self.held.stop_at(bar.start)
            if bar.low - half <= stop.price:
                self._stopped(stop, min(stop.price, bar.open - half), end)
                return
            self._rise(bar.high - half, end)
            close = max(bar.close - half, self.held.plan.contract.tick_size)
            self.change(bars_from=end, last_bid=close, last_bid_at=end)
            if self.held.quantity and end >= until:
                self.sell(self.held.quantity, close, end, reason, why)

    def bid(self, bid: float, now: datetime) -> None:
        stop = self.held.stop
        self.change(last_bid=bid, last_bid_at=now)
        if bid <= stop.price:
            self._stopped(stop, bid, now)
            return
        self._rise(bid, now)
        until, reason, why = deadline(self.held.plan.contract, self.held.bought_at, self.cfg)
        if now >= until:
            self.sell(self.held.quantity, bid, now, reason, why)

    def _stopped(self, stop: StopLevel, price: float, moment: datetime) -> None:
        self.sell(
            self.held.quantity, price, moment, stop.kind,
            f"The option fell to its stop at {stop.price:.2f} and sells at {max(price, 0):.2f}.",
        )  # fmt: skip

    def _rise(self, high: float, moment: datetime) -> None:
        """Book parts at the targets reached, then raise the stop."""
        plan, cfg = self.held.plan, self.cfg
        self.change(peak=max(self.held.peak, high))
        targets = (plan.target1, plan.target2, plan.target3)
        while self.held.targets_hit < 3 and high >= targets[self.held.targets_hit]:
            n = self.held.targets_hit
            self.change(targets_hit=n + 1)
            lot = plan.contract.lot_size
            due = self.held.opened if n == 2 else (
                booked_lots(self.held.opened // lot, n + 1, cfg.booked_after_target) * lot
            )  # fmt: skip
            sold = self.held.opened - self.held.quantity
            self.sell(
                due - sold, targets[n], moment, _TARGETS[n],
                f"The option reached target {n + 1} at {targets[n]:.2f}.", slips=False,
            )  # fmt: skip
        if self.held.quantity:
            self._raise_stop(moment)

    def _raise_stop(self, moment: datetime) -> None:
        held, cfg = self.held, self.cfg
        levels: list[tuple[float, Reason]] = []
        if held.peak > held.breakeven and (
            held.targets_hit or held.peak >= held.paid + cfg.breakeven_r * held.risk
        ):
            levels.append((held.breakeven, Reason.BREAKEVEN))
        if held.targets_hit:
            tick = held.plan.contract.tick_size
            trail = held.peak - cfg.trail_r * held.risk
            levels.append((round(math.floor(trail / tick + 1e-6) * tick, 4), Reason.TRAILING))
        if held.targets_hit >= 2:
            levels.append((held.plan.target1, Reason.TRAILING))
        price, kind = max(levels, default=(0.0, Reason.STOP))
        if price > held.stop.price:
            level = StopLevel(at=moment, price=price, kind=kind)
            self.change(stops=(*held.stops, level))

    # Reasons other than the price

    def soft_exits(
        self, bid: float, now: datetime, data: MarketData, evidence: Sequence[Evidence]
    ) -> None:
        held = self.held
        if not held.quantity:
            return
        for reason, why in (*self._option_worn(bid, now, data), *self._turned(bid, now, evidence)):
            self.sell(held.quantity, bid, now, reason, why)
            return

    def _option_worn(self, bid: float, now: datetime, data: MarketData):
        held, cfg = self.held, self.cfg
        contract = held.plan.contract
        chain = data.chain(contract.symbol, contract.expiry, now)
        leg = None
        if chain is not None and chain.provenance.status is DataStatus.VALID:
            leg = chain.leg(contract.strike, OptionType(contract.kind))
        greeks = leg.greeks if leg else None
        if greeks is None:
            self.warnings.append("IV and time decay are UNKNOWN now, so they are not checked.")
            return
        if held.targets_hit or bid >= held.paid:
            return
        if held.entry_iv is None:
            self.warnings.append("IV at the entry was UNKNOWN, so a fall cannot be seen.")
        elif greeks.iv <= held.entry_iv * (1 - cfg.max_iv_drop_pct / 100):
            yield (
                Reason.IV,
                f"IV fell from {held.entry_iv:.1%} to {greeks.iv:.1%} while the trade is behind.",
            )
        daily = -greeks.theta / bid * 100
        if daily >= cfg.max_daily_theta_pct:
            yield (
                Reason.THETA,
                f"Time decay takes {daily:.1f}% of the premium a day while the trade is behind.",
            )

    def _turned(self, bid: float, now: datetime, evidence: Sequence[Evidence]):
        held, cfg = self.held, self.cfg
        oldest = now - timedelta(minutes=cfg.max_evidence_age_minutes)
        against = Bias.BEARISH if held.plan.contract.kind == OptionType.CE else Bias.BULLISH
        for e in evidence:
            if e.symbol != held.stock.symbol or not oldest <= e.as_of <= now:
                continue
            if e.status is not DataStatus.VALID or e.bias is not against or e.strength is None:
                continue
            why = f"{e.engine} is {e.bias} now: {e.reasons[0]}"
            if (
                e.component is Component.TREND_STRUCTURE
                and e.strength >= cfg.invalidation_strength
            ):
                yield Reason.INVALID, why
            if (
                e.component is Component.PRICE_MOMENTUM
                and held.stop.kind is not Reason.STOP  # It has had its run.
                and bid > held.breakeven
                and e.strength >= cfg.exhaustion_strength
            ):
                yield Reason.MOMENTUM, why

    # Expiry

    def settle(self, now: datetime, data: MarketData) -> None:
        """An option still held after its expiry is worth what exercising it is worth.

        NSE settles at the stock's average price over the last 30 minutes of trading. The
        5-minute bars give that closely; without them the day's close is used.
        """
        held, contract = self.held, self.held.plan.contract
        final = _settled_at(held)
        key = held.stock.instrument_key
        end = last_trade_time(key, contract.expiry)
        bars = [
            b for b in data.candles(key, Timeframe.M5, final, 6)
            if end - 6 * FIVE_MINUTES <= b.start < end
        ]  # fmt: skip
        volume = sum(b.volume for b in bars)
        if len(bars) == 6 and volume > 0:
            spot = sum((b.high + b.low + b.close) / 3 * b.volume for b in bars) / volume
            how = "average of the last 30 minutes"
        else:
            day = data.candles(key, Timeframe.D1, final, 1)
            if not day or day[-1].start.astimezone(IST).date() != contract.expiry:
                self.warnings.append(
                    f"{contract.trading_symbol} has expired, but the stock's price of that day "
                    "is UNKNOWN, so it cannot be settled."
                )
                return
            spot, how = day[-1].close, "day's close"
        strike = contract.strike or 0.0
        value = max(spot - strike if contract.kind == OptionType.CE else strike - spot, 0.0)
        self.sell(
            held.quantity, round(value, 2), final, Reason.SETTLED,
            f"Expired with {held.stock.symbol} at {spot:.2f} ({how}); worth {value:.2f} a share.",
            slips=False,
        )  # fmt: skip
