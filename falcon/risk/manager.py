"""Module 21: may a new trade be opened, and how large?

Every rule gives its own answer and the most lots it would allow; the smallest wins. A rule
that cannot be checked does not pass quietly: without the account or its value there is no
new trade, and an unknown sector, correlation or stress price is counted as the bad case.

These rules are only for opening. An exit never needs their permission.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime
from itertools import combinations

from falcon.contracts import (
    Account,
    Contract,
    MarketData,
    PortfolioRisk,
    Position,
    RiskAssessment,
    RiskCheck,
    RiskRule,
    RiskState,
    Stock,
    TradePlan,
)
from falcon.risk import stress
from falcon.risk.book import Book, build
from falcon.risk.config import RiskConfig, load, load_sectors
from falcon.risk.correlation import correlation, same_bet

UNKNOWN_SECTOR = "UNKNOWN"


def rupees(amount: float) -> str:
    """Indian grouping: 1234567 is Rs 12,34,567."""
    digits = f"{abs(amount):.0f}"
    head, tail = digits[:-3], digits[-3:]
    while head:
        head, tail = head[:-2], f"{head[-2:]},{tail}"
    return f"{'-' if amount <= -0.5 else ''}Rs {tail}"


def _lots(room: float, per_lot: float) -> int:
    """Whole lots that fit. The tiny extra keeps 50,000 / 5,000 at 10 lots, not 9.99999."""
    return max(math.floor(room / per_lot + 1e-9), 0)


class PortfolioRiskManager:
    """Follows `falcon.contracts.RiskManager`."""

    def __init__(
        self, config: RiskConfig | None = None, sectors: Mapping[str, str] | None = None
    ) -> None:
        self._config = config or load()
        self._sectors = load_sectors() if sectors is None else sectors

    def sector(self, stock: Stock) -> str:
        return stock.sector or self._sectors.get(stock.symbol) or UNKNOWN_SECTOR

    # One planned trade

    def assess(
        self,
        stock: Stock,
        plan: TradePlan,
        as_of: datetime,
        data: MarketData,
        account: Account | None,
    ) -> RiskAssessment:
        if plan.contract.symbol != stock.symbol:
            raise ValueError("The plan is for another stock.")
        checks = [self._risk_reward(plan)]
        if account is None:
            checks += [
                _unknown(rule, "The paper account could not be read.")
                for rule in RiskRule
                if rule is not RiskRule.RISK_REWARD
            ]
        else:
            book = build(as_of, data, account, self._config)
            checks += [
                self._enabled(account),
                self._daily_loss(book),
                self._drawdown(book),
                self._positions(book),
                self._risk_per_trade(plan, book),
                self._open_risk(plan, book),
                self._deployed(plan, book),
                self._stock(stock, plan, book),
                self._sector(stock, plan, book),
                self._correlated(stock, plan, book, data),
                self._stress(stock, plan, book, data),
            ]
        order = list(RiskRule)
        checks.sort(key=lambda c: order.index(c.rule))
        caps = [c.max_lots for c in checks if c.max_lots is not None]
        lots = 0 if any(c.blocks for c in checks) else min(caps)
        quantity = lots * plan.contract.lot_size
        return RiskAssessment(
            symbol=stock.symbol, as_of=as_of, lots=lots, quantity=quantity,
            premium=quantity * plan.entry_high, risk=quantity * self._risk_per_share(plan),
            checks=tuple(checks),
        )  # fmt: skip

    def _risk_per_share(self, plan: TradePlan) -> float:
        """From the worst allowed entry to a stop that fills a little late."""
        return plan.entry_high - self._stop_fill(plan.stop_loss)

    def _stop_fill(self, stop: float) -> float:
        return stop * (1 - self._config.stop_slippage_pct / 100)

    def _at_risk(self, position: Position, quantity: int) -> float:
        """Capital lost at the stop. Zero once the stop has been raised to protect the entry."""
        return quantity * max(position.entry.price - self._stop_fill(position.stop_loss), 0.0)

    def _risk_reward(self, plan: TradePlan) -> RiskCheck:
        ratio = (plan.target2 - plan.entry_high) / (plan.entry_high - plan.stop_loss)
        needed = self._config.min_risk_reward
        ok = ratio >= needed - 1e-9
        return RiskCheck(
            rule=RiskRule.RISK_REWARD, state=RiskState.PASS if ok else RiskState.BREACH,
            blocks=not ok,
            detail=f"Target 2 pays {ratio:.2f} times the risk; at least {needed:g} is needed.",
        )  # fmt: skip

    def _enabled(self, account: Account) -> RiskCheck:
        if account.halted:
            why = account.halt_reason or "no reason was given"
            return _breach(RiskRule.TRADING_ENABLED, f"The emergency stop is on: {why}.")
        return _pass(RiskRule.TRADING_ENABLED, "The emergency stop is off.")

    def _daily_loss(self, book: Book) -> RiskCheck:
        rule = RiskRule.DAILY_LOSS
        low = book.day_low_pnl
        if low is None or book.day_start is None:
            return _unknown(rule, "Today's result is unknown: an open position has no price.")
        limit = min(book.capital, book.day_start) * self._config.max_daily_loss_pct / 100
        if -low >= limit:
            return _breach(
                rule,
                f"Today's loss reached {rupees(-low)}; the limit is {rupees(limit)}. "
                "No new trades until tomorrow.",
            )
        return _pass(rule, f"Today's largest loss is {rupees(-low)} of {rupees(limit)} allowed.")

    def _drawdown(self, book: Book) -> RiskCheck:
        rule, limit = RiskRule.DRAWDOWN, self._config.max_drawdown_pct
        fall = book.drawdown_pct
        if fall is None:
            return _unknown(rule, "The drawdown is unknown: an open position has no price.")
        text = f"The account is {fall:.1f}% below its peak; the limit is {limit:g}%."
        return _breach(rule, text) if fall >= limit else _pass(rule, text)

    def _positions(self, book: Book) -> RiskCheck:
        rule, limit = RiskRule.OPEN_POSITIONS, self._config.max_open_positions
        text = f"{len(book.holdings)} of {limit} positions are open."
        return _breach(rule, text) if len(book.holdings) >= limit else _pass(rule, text)

    def _risk_per_trade(self, plan: TradePlan, book: Book) -> RiskCheck:
        """Also keeps the trade inside what is left of the daily loss limit."""
        config = self._config
        room = book.base * config.risk_per_trade_pct / 100
        text = f"{rupees(room)} may be lost at the stop"
        low = book.day_low_pnl
        if low is not None and book.day_start is not None:
            daily = min(book.capital, book.day_start) * config.max_daily_loss_pct / 100 + low
            if daily < room:
                room = max(daily, 0.0)
                text = f"{rupees(room)} is left of today's loss limit"
        return self._capped(
            RiskRule.RISK_PER_TRADE, room, self._risk_per_share(plan), plan.contract, text
        )

    def _open_risk(self, plan: TradePlan, book: Book) -> RiskCheck:
        limit = book.base * self._config.max_open_risk_pct / 100
        used = sum(self._at_risk(h.position, h.quantity) for h in book.holdings)
        text = f"{rupees(used)} of {rupees(limit)} is already at risk if every stop is hit"
        return self._capped(
            RiskRule.OPEN_RISK, limit - used, self._risk_per_share(plan), plan.contract, text
        )

    def _deployed(self, plan: TradePlan, book: Book) -> RiskCheck:
        limit = book.base * self._config.max_premium_deployed_pct / 100
        text = f"{rupees(book.deployed)} of {rupees(limit)} premium is in use"
        room = min(limit - book.deployed, book.cash)
        return self._capped(RiskRule.PREMIUM_DEPLOYED, room, plan.entry_high, plan.contract, text)

    def _stock(self, stock: Stock, plan: TradePlan, book: Book) -> RiskCheck:
        rule = RiskRule.STOCK_EXPOSURE
        same = [h for h in book.holdings if h.symbol == stock.symbol]
        if len(same) >= self._config.max_positions_per_stock:
            return _breach(rule, f"{stock.symbol} already has {len(same)} open position(s).")
        return self._exposure(
            rule, self._config.max_stock_premium_pct, sum(h.cost for h in same), plan, book,
            f"in {stock.symbol}",
        )  # fmt: skip

    def _sector(self, stock: Stock, plan: TradePlan, book: Book) -> RiskCheck:
        name = self.sector(stock)
        known = name != UNKNOWN_SECTOR
        # A position without a sector could be in this one, and the other way round.
        used = sum(
            h.cost
            for h in book.holdings
            if not known or self.sector(h.position.stock) in (name, UNKNOWN_SECTOR)
        )
        where = f"in {name}" if known else f"counted with {stock.symbol}, whose sector is unknown"
        return self._exposure(
            RiskRule.SECTOR_EXPOSURE, self._config.max_sector_premium_pct, used, plan, book, where,
            certain=known,
        )  # fmt: skip

    def _correlated(self, stock: Stock, plan: TradePlan, book: Book, data: MarketData) -> RiskCheck:
        used, together, unsure = 0.0, [], []
        for holding in book.holdings:
            position = holding.position
            rho = correlation(stock, position.stock, book.as_of, data, self._config)
            if rho is None:
                unsure.append(holding.symbol)
            if same_bet(rho, plan.contract, position.contract, self._config):
                used += holding.cost
                together.append(holding.symbol)
        where = f"in positions that move with it ({', '.join(together) or 'none'})"
        if unsure:
            where += f", counting {', '.join(unsure)} without enough history to tell"
        return self._exposure(
            RiskRule.CORRELATED_EXPOSURE, self._config.max_correlated_premium_pct, used, plan,
            book, where, certain=not unsure,
        )  # fmt: skip

    def _stress(self, stock: Stock, plan: TradePlan, book: Book, data: MarketData) -> RiskCheck:
        config, lot = self._config, plan.contract.lot_size
        limit = book.base * config.max_stress_loss_pct / 100
        before = {s.name: s for s in stress.portfolio(book, data, config)}
        new = stress.per_share(stock, plan.contract, plan.entry, book.as_of, data, config)
        slip = plan.entry_high - plan.entry
        caps: dict[str, int] = {}
        for name, change in new.items():
            loss = (plan.entry_high if change is None else slip - change) * lot
            room = limit + before[name].pnl
            if room < 0:
                caps[name] = 0
            elif loss > 0:
                caps[name] = _lots(room, loss)
        unsure = any(c is None for c in new.values()) or any(
            s.assumed_total_loss for s in before.values()
        )
        if not caps:
            return _pass(RiskRule.STRESS_LOSS, "The trade loses in none of the scenarios.")
        name = min(caps, key=caps.__getitem__)
        text = (
            f"The tightest scenario is {name}: open positions would make "
            f"{rupees(before[name].pnl)}, and the limit is a loss of {rupees(limit)}"
        )
        if unsure:
            text += "; what could not be priced counts as fully lost"
        return _limited(RiskRule.STRESS_LOSS, caps[name], text, certain=not unsure)

    def _exposure(
        self, rule: RiskRule, percent: float, used: float, plan: TradePlan, book: Book,
        where: str, certain: bool = True,
    ) -> RiskCheck:  # fmt: skip
        limit = book.base * percent / 100
        text = f"{rupees(used)} of {rupees(limit)} premium is already {where}"
        return self._capped(rule, limit - used, plan.entry_high, plan.contract, text, certain)

    @staticmethod
    def _capped(
        rule: RiskRule, room: float, per_share: float, contract: Contract, text: str,
        certain: bool = True,
    ) -> RiskCheck:  # fmt: skip
        per_lot = per_share * contract.lot_size
        return _limited(
            rule, _lots(room, per_lot), f"{text}; one lot needs {rupees(per_lot)}", certain
        )

    # The whole account

    def review(self, as_of: datetime, data: MarketData, account: Account) -> PortfolioRisk:
        config = self._config
        book = build(as_of, data, account, config)
        by_stock: defaultdict[str, float] = defaultdict(float)
        by_sector: defaultdict[str, float] = defaultdict(float)
        for h in book.holdings:
            by_stock[h.symbol] += h.cost
            by_sector[self.sector(h.position.stock)] += h.cost
        pairs, unsure = [], []
        for a, b in combinations([h.position for h in book.holdings], 2):
            rho = correlation(a.stock, b.stock, as_of, data, config)
            if rho is None:
                unsure.append(f"{a.stock.symbol} and {b.stock.symbol}")
            elif same_bet(rho, a.contract, b.contract, config):
                pairs.append((a.stock.symbol, b.stock.symbol))
        scenarios = stress.portfolio(book, data, config)
        at_risk = sum(self._at_risk(h.position, h.quantity) for h in book.holdings)

        warnings = [f"{h.symbol} has no usable price now." for h in book.holdings if not h.price]
        if book.day_start is None:
            warnings.append("Today's result is unknown: a position has no price from yesterday.")
        if UNKNOWN_SECTOR in by_sector:
            warnings.append("The sector of a position is unknown.")
        warnings += [f"Too little history to compare {pair}." for pair in unsure]
        warnings += self._over_limit(book, at_risk, by_stock, by_sector, scenarios)
        return PortfolioRisk(
            as_of=as_of, capital=book.capital, cash=book.cash, equity=book.equity,
            day_pnl=book.day_pnl, day_low_pnl=book.day_low_pnl, drawdown_pct=book.drawdown_pct,
            open_positions=len(book.holdings), premium_deployed=book.deployed,
            premium_at_risk=at_risk, by_stock=dict(by_stock), by_sector=dict(by_sector),
            correlated=tuple(pairs), scenarios=scenarios, halted=account.halted,
            warnings=tuple(warnings),
        )  # fmt: skip

    def _over_limit(self, book, at_risk, by_stock, by_sector, scenarios) -> list[str]:
        """Limits can be passed after the entry too, through losses or a changed setting."""
        config = self._config
        found = [
            check.detail
            for check in (self._daily_loss(book), self._drawdown(book))
            if check.state is RiskState.BREACH
        ]
        if len(book.holdings) > config.max_open_positions:
            found.append(f"{len(book.holdings)} positions are open; the limit is "
                         f"{config.max_open_positions}.")  # fmt: skip
        amounts: list[tuple[str, float, float]] = [
            ("The loss if every stop is hit", at_risk, config.max_open_risk_pct),
            ("The premium in use", book.deployed, config.max_premium_deployed_pct),
            *((f"The premium in {k}", v, config.max_stock_premium_pct)
              for k, v in by_stock.items()),
            *((f"The premium in sector {k}", v, config.max_sector_premium_pct)
              for k, v in by_sector.items()),
            *((f"The loss in scenario {s.name}", -s.pnl, config.max_stress_loss_pct)
              for s in scenarios),
        ]  # fmt: skip
        for label, amount, percent in amounts:
            limit = book.base * percent / 100
            if amount > limit * (1 + 1e-9):
                found.append(f"{label} is {rupees(amount)}; the limit is {rupees(limit)}.")
        return found


def _pass(rule: RiskRule, detail: str) -> RiskCheck:
    return RiskCheck(rule=rule, state=RiskState.PASS, detail=detail)


def _breach(rule: RiskRule, detail: str) -> RiskCheck:
    return RiskCheck(rule=rule, state=RiskState.BREACH, blocks=True, detail=detail, max_lots=0)


def _unknown(rule: RiskRule, detail: str) -> RiskCheck:
    return RiskCheck(rule=rule, state=RiskState.UNKNOWN, blocks=True, detail=detail, max_lots=0)


def _limited(rule: RiskRule, lots: int, text: str, certain: bool = True) -> RiskCheck:
    if lots < 1:
        return _breach(rule, f"{text}. Not even one lot fits.")
    state = RiskState.PASS if certain else RiskState.UNKNOWN
    return RiskCheck(rule=rule, state=state, detail=f"{text}. Up to {lots} lots.", max_lots=lots)


__all__ = ["UNKNOWN_SECTOR", "PortfolioRiskManager", "rupees"]
