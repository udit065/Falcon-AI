"""The paper account from the command line, and the risk check that the decision engine asks."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from sqlalchemy import Engine

from falcon.contracts import MarketData, PortfolioRisk, RiskManager, Stock, TradePlan
from falcon.core.clock import IST
from falcon.data.config import load as load_data_config
from falcon.data.market import DbMarketData
from falcon.risk import PortfolioRiskManager, RiskStore, rupees


class AccountGate:
    """Follows `falcon.decision.engine.RiskGate`.

    Each stock is checked against the account as it is stored, so two BUY signals of one scan
    do not know of each other. Whoever opens a position must ask `RiskManager.assess` again
    at that moment, which also gives the size.
    """

    def __init__(
        self, engine: Engine, data: MarketData, manager: RiskManager | None = None
    ) -> None:
        self._store = RiskStore(engine)
        self._data = data
        self._manager = manager or PortfolioRiskManager()

    def __call__(self, stock: Stock, plan: TradePlan, as_of: datetime) -> Sequence[str]:
        account = self._store.account(as_of)
        if account is None:
            return ["the paper account could not be read."]
        return [c.detail for c in self._manager.assess(
            stock, plan, as_of, self._data, account).blockers]  # fmt: skip


def _known(amount: float | None) -> str:
    return "UNKNOWN" if amount is None else rupees(amount)


def report(risk: PortfolioRisk) -> str:
    fall = "UNKNOWN" if risk.drawdown_pct is None else f"{risk.drawdown_pct:.1f}%"
    lines = [
        f"Paper account at {risk.as_of.astimezone(IST):%d %b %Y %H:%M} IST",
        f"Emergency stop:      {'ON, no new trades' if risk.halted else 'off'}",
        f"Account value:       {_known(risk.equity)} (started with {rupees(risk.capital)})",
        f"Today:               {_known(risk.day_pnl)} (lowest {_known(risk.day_low_pnl)})",
        f"Below the peak:      {fall}",
        f"Open positions:      {risk.open_positions}",
        f"Premium in use:      {rupees(risk.premium_deployed)}",
        f"Lost at the stops:   {rupees(risk.premium_at_risk)}",
    ]
    lines += [f"  {name}: {rupees(cost)}" for name, cost in sorted(risk.by_sector.items())]
    if risk.open_positions:
        lines.append("If this happened now:")
        lines += [f"  {s.name}: {rupees(s.pnl)}" for s in risk.scenarios]
    lines += [f"WARNING: {warning}" for warning in risk.warnings]
    return "\n".join(lines)


def show(engine: Engine, at: datetime) -> int:
    account = RiskStore(engine).account(at)
    if account is None:
        print("PROBLEM: the stored account does not add up, so there are no new trades. "
              "The log has the reason.")  # fmt: skip
        return 1
    data = DbMarketData(engine, load_data_config())
    print(report(PortfolioRiskManager().review(at, data, account)))
    return 0


def halt(engine: Engine, at: datetime, reason: str) -> int:
    RiskStore(engine).halt(reason, at)
    print("Emergency stop is ON: no new trades. Open positions can still be closed.")
    return 0


def resume(engine: Engine, at: datetime, reason: str, accept_drawdown: bool) -> int:
    RiskStore(engine).resume(reason, at, accept_drawdown)
    print("Emergency stop is off. Every other limit still applies.")
    return 0
