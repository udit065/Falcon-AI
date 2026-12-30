"""Turns setups into one paper portfolio: thresholds, position limits, lot sizes and charges.

Decisions use only what was known then. A position's result counts from its exit time on,
and the size of a new trade comes from the capital realised before it. The limits are those of
config/risk.yaml.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime

from falcon.backtest.collect import Setup
from falcon.backtest.config import BacktestConfig
from falcon.backtest.costs import order_cost
from falcon.backtest.strategies import Strategy, View, judge
from falcon.backtest.trades import Outcome, Why
from falcon.contracts import OptionType
from falcon.core.clock import IST


@dataclass(frozen=True)
class Choice:
    """What validation is allowed to choose."""

    min_score: float
    min_lead: float
    exit: str


@dataclass(frozen=True)
class Trade:
    symbol: str
    side: OptionType
    as_of: datetime
    regime: tuple[str, ...]
    outcome: Outcome
    quantity: int
    buy: float  # after slippage
    sell: float
    costs: float
    score: float
    assumed_universe: bool

    @property
    def net(self) -> float:
        return (self.sell - self.buy) * self.quantity - self.costs

    @property
    def risk(self) -> float:
        """Rupees at risk between the entry and the stop, as planned."""
        return (self.outcome.entry - self.outcome.stop) * self.quantity

    @property
    def r(self) -> float:
        """Net result in units of planned risk. Position size hardly matters to it."""
        return self.net / self.risk

    @property
    def day(self) -> date:
        return self.as_of.astimezone(IST).date()


@dataclass
class Run:
    strategy: Strategy
    trades: list[Trade] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)


def bought_sold(outcome: Outcome, slippage_pct: float) -> tuple[float, float]:
    """Slippage worsens every fill except a target, which is a limit order."""
    slip = slippage_pct / 100
    sell = outcome.exit if outcome.why is Why.TARGET else outcome.exit * (1 - slip)
    return outcome.entry * (1 + slip), sell


def round_trip_cost(
    cfg: BacktestConfig, outcome: Outcome, buy: float, sell: float, quantity: int
) -> float:
    entered = outcome.entry_at.astimezone(IST).date()
    left = outcome.exit_at.astimezone(IST).date()
    return order_cost(cfg, entered, buy * quantity, sell=False) + order_cost(
        cfg, left, sell * quantity, sell=True
    )


def wanted(setup: Setup, strategy: Strategy, choice: Choice, cfg: BacktestConfig) -> View | None:
    """The strategy's view of a setup when it is good enough to buy."""
    view = judge(setup.points, strategy)
    if view.side is None or view.coverage < cfg.min_coverage:
        return None
    return view if view.score >= choice.min_score and view.lead >= choice.min_lead else None


def run(
    setups: Sequence[Setup],
    strategy: Strategy,
    choice: Choice,
    cfg: BacktestConfig,
    slippage_multiple: float = 1,
) -> Run:
    limits, result = cfg.portfolio, Run(strategy)
    slippage = cfg.slippage_pct * slippage_multiple
    cash = limits.capital
    held: list[Trade] = []
    realised: defaultdict[date, float] = defaultdict(float)

    good = [(s, v) for s in setups if (v := wanted(s, strategy, choice, cfg)) is not None]
    good.sort(key=lambda x: (x[0].as_of, -x[1].score, -x[1].lead, x[0].symbol))
    for setup, view in good:
        for trade in [t for t in held if t.outcome.exit_at <= setup.as_of]:
            held.remove(trade)
            cash += trade.buy * trade.quantity + trade.net
            realised[trade.outcome.exit_at.astimezone(IST).date()] += trade.net
        deployed = sum(t.buy * t.quantity for t in held)
        # As in the live risk engine, profits do not raise the limits and losses lower them.
        base = min(limits.capital, cash + deployed)
        today = setup.as_of.astimezone(IST).date()
        candidate = setup.candidates.get(view.side)  # type: ignore[arg-type]

        if any(t.symbol == setup.symbol for t in held):
            result.skipped["already holds this stock"] += 1
        elif len(held) >= limits.max_open_positions:
            result.skipped["maximum open positions"] += 1
        elif realised[today] <= -base * limits.max_daily_loss_pct / 100:
            result.skipped["maximum daily loss"] += 1
        elif candidate is None:
            result.skipped["not simulated"] += 1
        elif strategy.traps and candidate.traps:
            result.skipped["trap"] += 1
        elif candidate.why_not:
            result.skipped[candidate.why_not.split(":")[0]] += 1
        else:
            assert candidate.contract is not None
            outcome, lot = candidate.outcomes[choice.exit], candidate.contract.lot_size
            buy, sell = bought_sold(outcome, slippage)
            risk = (buy - outcome.stop) * lot
            lots = min(
                int(base * limits.risk_per_trade_pct / 100 // risk),
                max(1, int(candidate.volume_lots * cfg.max_volume_share_pct / 100)),
                int(base * limits.max_stock_premium_pct / 100 // (buy * lot)),
                int((base * limits.max_premium_deployed_pct / 100 - deployed) // (buy * lot)),
                int(cash // (buy * lot)),
            )
            if lots < 1:
                result.skipped["one lot is too large"] += 1
                continue
            quantity = lots * lot
            trade = Trade(
                symbol=setup.symbol, side=view.side, as_of=setup.as_of,  # type: ignore[arg-type]
                regime=setup.regime, outcome=outcome, quantity=quantity, buy=buy, sell=sell,
                costs=round_trip_cost(cfg, outcome, buy, sell, quantity), score=view.score,
                assumed_universe=setup.assumed_universe,
            )  # fmt: skip
            cash -= buy * quantity
            held.append(trade)
            result.trades.append(trade)
    return result


def daily_equity(trades: Sequence[Trade], days: Sequence[date], capital: float) -> list[float]:
    """Value at the end of each day, with open options at their last bid."""
    out = []
    for day in days:
        value = capital
        for t in trades:
            if t.outcome.entry_at.astimezone(IST).date() > day:
                continue
            if t.outcome.exit_at.astimezone(IST).date() <= day:
                value += t.net
            else:
                known = [d for d in t.outcome.marks if d <= day]
                mark = t.outcome.marks[max(known)] if known else t.buy
                value += (mark - t.buy) * t.quantity
        out.append(value)
    return out
