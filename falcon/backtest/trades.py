"""One simulated option purchase, from decision to exit, for each way of exiting.

The entry range, stop and targets are those of the live trade plan. The exits are made by
`falcon.management.advance`, the same code that manages paper trades: part sales at the targets,
the breakeven and trailing stops, and the exits for time, expiry, IV and time decay.

Rules, all on the unfavourable side:
- The order goes in `entry_delay_minutes` after the decision and pays the ask.
- Every position is checked every five minutes. IV and time decay are checked at the scan times
  only, because an option chain is slow to rebuild.
- A trade that never gets a price again is closed at its last known bid, as `NO_MORE_PRICES`.
Not simulated: the exits that need fresh evidence (momentum turned, setup invalid, evidence
turned) and strike changes after a corporate action.
Slippage and charges come later (`portfolio`), so one simulation serves every cost scenario.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from datetime import date, datetime, timedelta
from typing import Literal

from pydantic import AwareDatetime, Field

from falcon.backtest.config import BacktestConfig
from falcon.backtest.market import REBUILT
from falcon.backtest.size import lots_allowed
from falcon.contracts import (
    Candle,
    DataStatus,
    MarketData,
    OptionChain,
    OptionType,
    Quote,
    Stock,
    Timeframe,
    TradePlan,
)
from falcon.contracts.models import Model
from falcon.core.clock import IST, SESSION_OPEN
from falcon.data.sessions import FIVE_MINUTES, at, last_trade_time
from falcon.management import Held, ManagementConfig, Reason, advance, usable
from falcon.management.engine import booked_lots, deadline
from falcon.paper.costs import breakeven

NO_MORE_PRICES = "NO MORE PRICES"
_TARGETS = {Reason.TARGET_1.value: 1, Reason.TARGET_2.value: 2, Reason.TARGET_3.value: 3}


class Exit(Model):
    """A target reached, or the end of the trade. The price is before slippage and charges."""

    at: AwareDatetime
    price: float
    reason: str  # a `falcon.management.Reason`, or NO_MORE_PRICES
    slips: bool  # False for a limit order or a settlement
    half_spread: float = Field(
        default=0, ge=0,
        description="The part of an assumed spread in the price. 0 where the spread was recorded, "
        "and for a target or a stop inside a bar: their level is a bid already.",
    )


class Outcome(Model):
    """Prices are option premiums before slippage and charges."""

    entry_at: AwareDatetime
    entry: float
    entry_half_spread: float = Field(default=0, ge=0, description="As for an exit")
    stop: float
    lots: int = Field(gt=0, description="The largest size the limits allow, as simulated")
    booked: tuple[float, float, float]  # share of the lots sold after each target
    exits: tuple[Exit, ...] = Field(min_length=1)  # targets in order, then what closed the rest
    # Whether the bid reached the plan's targets before the exit. For the probability engine.
    reached_target1: bool
    reached_target2: bool
    # The last bid of each day held, for the daily value of the portfolio.
    marks: dict[date, float]
    prices: Literal["recorded", "rebuilt", "synthetic"]

    @property
    def exit_at(self) -> datetime:
        """When the last lot was sold. A smaller position can end earlier."""
        return self.exits[-1].at

    @property
    def stopped(self) -> bool:
        """Whether it ended at the first stop, before the stop was raised."""
        return self.exits[-1].reason == Reason.STOP

    @property
    def ran_out(self) -> bool:
        """Whether prices ended before the trade did, so that the exit is a guess."""
        return self.exits[-1].reason == NO_MORE_PRICES

    def sold(self, lots: int) -> tuple[tuple[int, Exit], ...]:
        """The lots sold at each exit by a position of this size, up to `self.lots`.

        Paper trading sells whole lots, so a single lot closes at one target.
        """
        out, left = [], lots
        for number, exit in enumerate(self.exits, 1):
            target = _TARGETS.get(exit.reason)
            if number == len(self.exits) or target is None:
                part = left
            else:
                part = min(booked_lots(lots, target, self.booked) - (lots - left), left)
            if part > 0:
                out.append((part, exit))
                left -= part
        return tuple(out)


def _kind(source: str) -> Literal["recorded", "rebuilt", "synthetic"]:
    if source == REBUILT:
        return "rebuilt"
    return "synthetic" if source == "synthetic" else "recorded"


def _grid(days: Sequence[date], after: datetime) -> Iterator[datetime]:
    """Every five minutes of option trading after a moment."""
    for day in days:
        moment, end = at(day, SESSION_OPEN) + FIVE_MINUTES, last_trade_time("NSE_FO|", day)
        while moment <= end:
            if moment > after:
                yield moment
            moment += FIVE_MINUTES


def _down(price: float, tick: float) -> float:
    return round(max(math.floor(price / tick + 1e-9) * tick, tick), 4)


def simulate(
    stock: Stock,
    plan: TradePlan,
    as_of: datetime,
    data: MarketData,
    days: Sequence[date],
    cfg: BacktestConfig,
    volume_lots: float,
) -> dict[str, Outcome] | str:
    """The outcome for each exit rule, or why the order did not fill.

    `days` are the trading days there is data for, in order. `volume_lots` is what the option
    had traded that day, which limits the size.
    """
    contract = plan.contract
    key, tick = contract.instrument_key, contract.tick_size
    first, final = as_of.astimezone(IST).date(), contract.expiry + timedelta(days=7)
    days = [d for d in days if first <= d <= final]

    send = as_of + timedelta(minutes=cfg.entry_delay_minutes)
    drop = as_of + timedelta(minutes=cfg.entry_window_minutes)
    entry, seen = None, False
    for now in _grid(days[:1], send - timedelta(seconds=1)):
        if now > drop:
            break
        quote = data.quote(key, now)
        if not usable(quote, now, cfg.max_quote_age_minutes):
            continue
        seen = True
        if quote.ask <= plan.entry_high:  # type: ignore[union-attr, operator]
            entry = (now, quote)
            break
    if entry is None:
        return "the price moved away" if seen else "no usable price"
    bought_at, quote = entry

    view = _View(data, key, bought_at, cfg)
    paid = quote.ask * (1 + cfg.slippage_pct / 100)
    iv = _iv(data.chain(contract.symbol, contract.expiry, bought_at), plan)
    open_: dict[str, _Position] = {}
    for name, rule in cfg.exits.items():
        stop = _down(plan.entry - (plan.entry - plan.stop_loss) * rule.stop_scale, tick)
        if quote.bid <= stop:
            return "the price fell to the stop before the entry"
        rules = rule.management(cfg.management)
        if deadline(contract, bought_at, rules)[0] <= bought_at:
            return "the option expires too soon"
        lots = max(
            1,
            lots_allowed(
                cfg, paid, stop, contract.lot_size, volume_lots, cfg.portfolio.capital
            ),
        )
        quantity = lots * contract.lot_size
        held = Held.bought(
            stock, plan.model_copy(update={"stop_loss": stop}), quote, bought_at, paid,
            # The rates by date have the same names in both settings.
            breakeven(cfg, first, paid, quantity, tick),  # type: ignore[arg-type]
            quantity, iv,
        )  # fmt: skip
        open_[name] = _Position(held, rules, lots)
    done: dict[str, Outcome] = {}

    for now in _grid(days, bought_at):
        if not open_:
            break
        view.move(now)
        for name in list(open_):
            position = open_[name]
            position.check(now, view)
            if not position.held.quantity:
                done[name] = open_.pop(name).outcome(quote, view.kind)
    for name, position in open_.items():
        held = position.held
        position.exits.append(
            Exit(
                at=held.last_bid_at, price=held.last_bid, reason=NO_MORE_PRICES, slips=True,
                half_spread=held.half_spread if view.assumed else 0,
            )
        )  # fmt: skip
        done[name] = position.outcome(quote, view.kind)
    return {name: done[name] for name in cfg.exits}


def _iv(chain: OptionChain | None, plan: TradePlan) -> float | None:
    if chain is None or chain.provenance.status is not DataStatus.VALID:
        return None
    leg = chain.leg(plan.contract.strike, OptionType(plan.contract.kind))
    return leg.greeks.iv if leg and leg.greeks else None


class _View:
    """The market for one option at one moment. Follows `MarketData`.

    Management asks for whole days of bars at every check. They are read once and kept here.
    """

    def __init__(
        self, data: MarketData, key: str, bought_at: datetime, cfg: BacktestConfig
    ) -> None:
        self._data, self._key, self._cfg = data, key, cfg
        self._bars: list[Candle] = []
        self._read_to = bought_at
        self._sources: set[str] = set()
        self.assumed = False  # whether the newest spread was assumed
        self.move(bought_at)

    @property
    def kind(self) -> Literal["recorded", "rebuilt", "synthetic"]:
        """The least trustworthy kind of price that was used."""
        found = {_kind(source) for source in self._sources}
        return next(k for k in ("synthetic", "rebuilt", "recorded") if k in found)

    def move(self, now: datetime) -> None:
        quote = self._data.quote(self._key, now)
        if usable(quote, now, self._cfg.management.max_quote_age_minutes):
            source = quote.provenance.source  # type: ignore[union-attr]
            self._sources.add(source)
            self.assumed = source == REBUILT
        opening = at(now.astimezone(IST).date(), SESSION_OPEN)
        count = (now - max(self._read_to, opening)) // FIVE_MINUTES + 1
        known = self._bars[-1].start if self._bars else None
        self._bars += [
            b
            for b in self._data.candles(self._key, Timeframe.M5, now, count)
            if known is None or b.start > known
        ]
        self._read_to = now

    def candles(
        self, instrument_key: str, timeframe: Timeframe, as_of: datetime, limit: int
    ) -> Sequence[Candle]:
        if (instrument_key, timeframe) == (self._key, Timeframe.M5):
            return self._bars[-limit:]
        return self._data.candles(instrument_key, timeframe, as_of, limit)

    def quote(self, instrument_key: str, as_of: datetime) -> Quote | None:
        return self._data.quote(instrument_key, as_of)

    def chain(self, symbol: str, expiry: date, as_of: datetime) -> OptionChain | None:
        if as_of.astimezone(IST).time() not in self._cfg.scan_times:
            return None
        return self._data.chain(symbol, expiry, as_of)

    def chain_history(
        self, symbol: str, expiry: date, as_of: datetime, limit: int
    ) -> Sequence[OptionChain]:
        return self._data.chain_history(symbol, expiry, as_of, limit)


class _Position:
    def __init__(self, held: Held, rules: ManagementConfig, lots: int) -> None:
        self.held, self.rules, self.lots = held, rules, lots
        self.exits: list[Exit] = []
        self.marks = {held.bought_at.astimezone(IST).date(): held.last_bid}

    def check(self, now: datetime, data: _View) -> None:
        before = self.held.targets_hit
        advice = advance(self.held, now, data, self.rules)
        self.held = advice.held
        sales = {s.reason.value: s for s in advice.sales}
        plan = self.held.plan
        # A target can be reached without a sale, when the position has too few lots to split.
        # It is kept, because a smaller position may sell there.
        for reason, number in _TARGETS.items():
            if before < number <= self.held.targets_hit:
                sale = sales.pop(reason, None)
                moment = sale.at if sale else advice.sales[-1].at if advice.sales else now
                price = (plan.target1, plan.target2, plan.target3)[number - 1]
                self.exits.append(Exit(at=moment, price=price, reason=reason, slips=False))
        half = self.held.half_spread if data.assumed else 0
        levels = {level.price for level in self.held.stops}
        self.exits += [
            Exit(
                at=s.at, price=s.price, reason=reason, slips=s.slips,
                half_spread=half if s.slips and s.price not in levels else 0,
            )
            for reason, s in sales.items()
        ]  # fmt: skip
        if self.held.last_bid_at > self.held.bought_at:
            self.marks[self.held.last_bid_at.astimezone(IST).date()] = self.held.last_bid

    def outcome(self, bought: Quote, kind) -> Outcome:
        held = self.held
        return Outcome(
            entry_at=held.bought_at, entry=bought.ask,
            entry_half_spread=(
                (bought.ask - bought.bid) / 2 if bought.provenance.source == REBUILT else 0
            ),
            stop=held.stops[0].price, lots=self.lots,
            booked=self.rules.booked_after_target, exits=tuple(self.exits),
            reached_target1=held.targets_hit >= 1, reached_target2=held.targets_hit >= 2,
            marks=self.marks, prices=kind,
        )  # fmt: skip
