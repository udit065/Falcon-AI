"""One simulated option purchase, from decision to exit, for each way of exiting.

The entry range, stop and targets are those of the live trade plan.

Rules, all on the unfavourable side:
- The order goes in `entry_delay_minutes` after the decision and pays the ask.
- A stop is a market order. It fills at the stop or, after a gap, at the worse opening price,
  less half the spread. A target is a limit order: it never fills better than the target.
- When a bar touches both the stop and the target, the stop is taken.
- Without a fresh two-sided price nothing fills. A trade that never gets one again is closed
  at its last known bid and counted as `DATA_END`.
Slippage and charges come later (`portfolio`), so one simulation serves every cost scenario.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from datetime import date, datetime, timedelta
from enum import StrEnum
from typing import Literal

from pydantic import AwareDatetime

from falcon.backtest.config import BacktestConfig, ExitRule
from falcon.backtest.market import REBUILT
from falcon.contracts import Candle, DataStatus, MarketData, Quote, Timeframe, TradePlan
from falcon.contracts.models import Model
from falcon.core.clock import IST, SESSION_OPEN
from falcon.data.sessions import FIVE_MINUTES, at, last_trade_time


class Why(StrEnum):
    STOP = "STOP"
    TARGET = "TARGET"
    TIME = "TIME"
    EXPIRY = "EXPIRY"
    DATA_END = "DATA_END"


class Outcome(Model):
    """Prices are option premiums before slippage and charges."""

    entry_at: AwareDatetime
    entry: float
    stop: float
    target: float
    exit_at: AwareDatetime
    exit: float
    why: Why
    # Whether the bid reached the plan's targets before the exit. For the probability engine.
    reached_target1: bool
    reached_target2: bool
    # The last bid of each day held, for the daily value of the portfolio.
    marks: dict[date, float]
    prices: Literal["recorded", "rebuilt", "synthetic"]


def usable(quote: Quote | None, now: datetime, cfg: BacktestConfig) -> bool:
    return (
        quote is not None
        and quote.provenance.status is DataStatus.VALID
        and quote.spread_pct is not None
        and now - quote.provenance.data_ts <= timedelta(minutes=cfg.max_quote_age_minutes)
    )


def _kind(source: str) -> Literal["recorded", "rebuilt", "synthetic"]:
    if source == REBUILT:
        return "rebuilt"
    return "synthetic" if source == "synthetic" else "recorded"


def _grid(days: Sequence[date], after: datetime) -> Iterator[tuple[datetime, bool]]:
    """Every five minutes of option trading after a moment, and whether the day ends there."""
    for day in days:
        moment, end = at(day, SESSION_OPEN) + FIVE_MINUTES, last_trade_time("NSE_FO|", day)
        while moment <= end:
            if moment > after:
                yield moment, moment + FIVE_MINUTES > end
            moment += FIVE_MINUTES


def _down(price: float, tick: float) -> float:
    return round(max(math.floor(price / tick + 1e-9) * tick, tick), 4)


def simulate(
    plan: TradePlan,
    as_of: datetime,
    data: MarketData,
    days: Sequence[date],
    cfg: BacktestConfig,
    rules: Mapping[str, ExitRule] | None = None,
) -> dict[str, Outcome] | str:
    """The outcome for each exit rule, or why the order did not fill.

    `days` are the trading days there is data for, in order.
    """
    rules = rules or cfg.exits
    today = as_of.astimezone(IST).date()
    days = [d for d in days if d >= today]
    contract = plan.contract
    key = contract.instrument_key

    send = as_of + timedelta(minutes=cfg.entry_delay_minutes)
    drop = as_of + timedelta(minutes=cfg.entry_window_minutes)
    entry, seen = None, False
    for now, _ in _grid(days[:1], send - timedelta(seconds=1)):
        if now > drop:
            break
        quote = data.quote(key, now)
        if not usable(quote, now, cfg):
            continue
        seen = True
        if quote.ask <= plan.entry_high:  # type: ignore[union-attr, operator]
            entry = (now, quote)
            break
    if entry is None:
        return "the price moved away" if seen else "no usable price"
    bought_at, quote = entry
    paid = quote.ask

    open_: dict[str, _Position] = {}
    for name, rule in rules.items():
        stop = _down(
            plan.entry - (plan.entry - plan.stop_loss) * rule.stop_scale, contract.tick_size
        )
        if quote.bid <= stop:
            return "the price fell to the stop before the entry"
        open_[name] = _Position(plan, rule, bought_at, stop, quote.bid)
    kinds = {_kind(quote.provenance.source)}
    done: dict[str, Outcome] = {}

    def close(name: str, moment: datetime, price: float, why: Why) -> None:
        p = open_.pop(name)
        kind = next(k for k in ("synthetic", "rebuilt", "recorded") if k in kinds)
        done[name] = Outcome(
            entry_at=bought_at, entry=paid, stop=p.stop, target=p.target, exit_at=moment,
            exit=max(price, 0.0), why=why, reached_target1=p.best >= plan.target1,
            reached_target2=p.best >= plan.target2, marks=dict(p.marks), prices=kind,
        )  # fmt: skip

    last_bid, last_at = quote.bid, bought_at
    for now, day_ends in _grid(days, bought_at):
        if not open_:
            break
        quote = data.quote(key, now)
        if not usable(quote, now, cfg):
            continue
        bid, half = quote.bid, (quote.ask - quote.bid) / 2
        kinds.add(_kind(quote.provenance.source))
        bars = _new_bars(data, key, last_at, now)
        day = now.astimezone(IST).date()
        expiring = (contract.expiry - day).days <= cfg.expiry_exit_days
        for name in list(open_):
            p = open_[name]
            p.marks[day] = bid
            stopped = p.follow(bars, half)
            if stopped is None and p.best < p.target:
                if bid <= p.stop:
                    stopped = bid
                p.best = max(p.best, bid)
            if stopped is not None:
                close(name, now, stopped, Why.STOP)
            elif p.best >= p.target:
                close(name, now, p.target, Why.TARGET)
            elif expiring:
                close(name, now, bid, Why.EXPIRY)
            elif now >= p.until or (day_ends and day >= p.until.date()):
                close(name, now, bid, Why.TIME)
        last_bid, last_at = bid, now
    for name in list(open_):
        close(name, last_at, last_bid, Why.DATA_END)
    return {name: done[name] for name in rules}


def _new_bars(
    data: MarketData, key: str, since: datetime, now: datetime
) -> Sequence[Candle]:
    """The option's closed bars that began after the last price seen, oldest first."""
    opening = at(now.astimezone(IST).date(), SESSION_OPEN)
    count = max(1, (now - max(since, opening)) // FIVE_MINUTES)
    return [b for b in data.candles(key, Timeframe.M5, now, count) if b.start >= since]


class _Position:
    def __init__(
        self, plan: TradePlan, rule: ExitRule, bought_at: datetime, stop: float, bid: float
    ) -> None:
        self.stop = stop
        self.target = (plan.target1, plan.target2, plan.target3)[rule.target - 1]
        self.until = bought_at + timedelta(days=rule.holding_days)
        self.best = bid
        self.marks = {bought_at.astimezone(IST).date(): bid}

    def follow(self, bars: Sequence[Candle], half: float) -> float | None:
        """Walk through the bars. Returns the selling price if the stop was hit."""
        for bar in bars:
            if bar.low - half <= self.stop:
                return min(self.stop, bar.open) - half
            self.best = max(self.best, bar.high - half)
            if self.best >= self.target:
                return None
        return None
