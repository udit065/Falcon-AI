"""Turns setups into one paper portfolio: thresholds, position limits, lot sizes and charges.

Decisions use only what was known then. A position's result counts from the time of each sale on,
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
from falcon.backtest.size import lots_allowed
from falcon.backtest.strategies import Strategy, View, judge
from falcon.backtest.trades import Exit, Outcome
from falcon.contracts import OptionType
from falcon.core.clock import IST


@dataclass(frozen=True)
class Choice:
    """What validation is allowed to choose."""

    min_score: float
    min_lead: float
    exit: str


@dataclass(frozen=True)
class Sale:
    at: datetime
    quantity: int
    price: float  # after slippage
    cost: float
    reason: str

    @property
    def day(self) -> date:
        return self.at.astimezone(IST).date()


@dataclass(frozen=True)
class Closed:
    """A purchase and its sales after slippage and charges. Every sale is an order of its own."""

    quantity: int
    buy: float
    buy_cost: float
    sales: tuple[Sale, ...]

    @property
    def costs(self) -> float:
        return self.buy_cost + sum(s.cost for s in self.sales)

    @property
    def net(self) -> float:
        return sum(self.gain(s) for s in self.sales)

    def gain(self, sale: Sale) -> float:
        """What one sale earned, with its share of the charges for buying."""
        share = sale.quantity / self.quantity
        return (sale.price - self.buy) * sale.quantity - sale.cost - self.buy_cost * share


@dataclass(frozen=True)
class Scenario:
    """Costs to try on the same trades: times the normal slippage and the assumed spread."""

    slippage: float = 1
    spread: float = 1

    def buy(self, cfg: BacktestConfig, outcome: Outcome) -> float:
        ask = outcome.entry + outcome.entry_half_spread * (self.spread - 1)
        return ask * (1 + cfg.slippage_pct * self.slippage / 100)

    def sell(self, cfg: BacktestConfig, exit: Exit) -> float:
        bid = max(exit.price - exit.half_spread * (self.spread - 1), 0.0)
        return bid * (1 - cfg.slippage_pct * self.slippage / 100) if exit.slips else bid


NORMAL = Scenario()


def close_out(
    cfg: BacktestConfig, outcome: Outcome, lots: int, lot_size: int, costs: Scenario = NORMAL
) -> Closed:
    """The result of holding this many lots. Slippage worsens every fill except a target, which
    is a limit order. The exits stay those found with the normal slippage and spread."""
    quantity, buy = lots * lot_size, costs.buy(cfg, outcome)
    sales = []
    for part, exit in outcome.sold(lots):
        price = costs.sell(cfg, exit)
        shares, day = part * lot_size, exit.at.astimezone(IST).date()
        # An option that expires worthless is not sold, so it costs nothing.
        cost = order_cost(cfg, day, price * shares, sell=True) if price else 0.0
        sales.append(Sale(exit.at, shares, price, cost, exit.reason))
    entered = outcome.entry_at.astimezone(IST).date()
    return Closed(
        quantity, buy, order_cost(cfg, entered, buy * quantity, sell=False), tuple(sales)
    )


@dataclass(frozen=True)
class Trade:
    symbol: str
    side: OptionType
    as_of: datetime
    regime: tuple[str, ...]
    outcome: Outcome
    closed: Closed
    score: float
    assumed_universe: bool

    @property
    def quantity(self) -> int:
        return self.closed.quantity

    @property
    def buy(self) -> float:
        return self.closed.buy

    @property
    def costs(self) -> float:
        return self.closed.costs

    @property
    def net(self) -> float:
        return self.closed.net

    @property
    def why(self) -> str:
        """What closed the last part."""
        return self.closed.sales[-1].reason

    @property
    def r(self) -> float:
        """Net result in units of the risk between the price paid and the first stop, as in
        the paper trading journal. Position size hardly matters to it."""
        return self.net / ((self.buy - self.outcome.stop) * self.quantity)

    @property
    def day(self) -> date:
        return self.as_of.astimezone(IST).date()


@dataclass
class _Open:
    trade: Trade
    left: int
    to_come: list[Sale]


@dataclass
class Run:
    strategy: Strategy
    trades: list[Trade] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)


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
    costs: Scenario = NORMAL,
) -> Run:
    limits, result = cfg.portfolio, Run(strategy)
    cash = limits.capital
    held: list[_Open] = []
    realised: defaultdict[date, float] = defaultdict(float)

    good = [(s, v) for s in setups if (v := wanted(s, strategy, choice, cfg)) is not None]
    good.sort(key=lambda x: (x[0].as_of, -x[1].score, -x[1].lead, x[0].symbol))
    for setup, view in good:
        for position in held:
            closed = position.trade.closed
            while position.to_come and position.to_come[0].at <= setup.as_of:
                sale = position.to_come.pop(0)
                position.left -= sale.quantity
                cash += closed.buy * sale.quantity + closed.gain(sale)
                realised[sale.day] += closed.gain(sale)
        held = [p for p in held if p.left]
        deployed = sum(p.trade.buy * p.left for p in held)
        # As in the live risk engine, profits do not raise the limits and losses lower them.
        base = min(limits.capital, cash + deployed)
        today = setup.as_of.astimezone(IST).date()
        candidate = setup.candidates.get(view.side)  # type: ignore[arg-type]

        if any(p.trade.symbol == setup.symbol for p in held):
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
            buy = costs.buy(cfg, outcome)
            lots = lots_allowed(
                cfg, buy, outcome.stop, lot, candidate.volume_lots, base, deployed, cash
            )
            if lots < 1:
                result.skipped["one lot is too large"] += 1
                continue
            trade = Trade(
                symbol=setup.symbol, side=view.side, as_of=setup.as_of,  # type: ignore[arg-type]
                regime=setup.regime, outcome=outcome,
                closed=close_out(cfg, outcome, lots, lot, costs), score=view.score,
                assumed_universe=setup.assumed_universe,
            )  # fmt: skip
            cash -= trade.buy * trade.quantity
            held.append(_Open(trade, trade.quantity, list(trade.closed.sales)))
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
            sold = [x for x in t.closed.sales if x.day <= day]
            value += sum(t.closed.gain(x) for x in sold)
            left = t.quantity - sum(x.quantity for x in sold)
            if left:
                known = [d for d in t.outcome.marks if d <= day]
                mark = t.outcome.marks[max(known)] if known else t.buy
                value += (mark - t.buy) * left
        out.append(value)
    return out
