"""The trade journal: every closed paper trade and what they add up to, after charges."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime
from statistics import mean

from pydantic import AwareDatetime
from sqlalchemy import Engine, select

from falcon.contracts.models import Model
from falcon.core.db import FillRow, PositionRow, session_factory
from falcon.management import Held


class Trade(Model):
    symbol: str
    contract: str
    option_type: str
    opened_at: AwareDatetime
    closed_at: AwareDatetime
    quantity: int
    paid: float
    sold: float  # average
    costs: float
    net: float
    r: float  # net result in units of the risk that was planned
    reasons: tuple[str, ...]


class Summary(Model):
    """A value is None when there are no trades to work it out from."""

    trades: int
    wins: int
    net: float
    costs: float
    win_rate: float | None = None
    average_win: float | None = None
    average_loss: float | None = None
    expectancy: float | None = None
    average_r: float | None = None
    profit_factor: float | None = None


def closed(engine: Engine, since: datetime | None = None) -> list[Trade]:
    """Oldest exit first."""
    with session_factory(engine)() as session:
        query = select(PositionRow).where(PositionRow.closed_at.is_not(None))
        if since:
            query = query.where(PositionRow.closed_at >= since)
        rows = session.scalars(query.order_by(PositionRow.closed_at, PositionRow.id)).all()
        fills = defaultdict(list)
        wanted = select(FillRow).where(FillRow.position_id.in_([r.id for r in rows]))
        for fill in session.scalars(wanted.order_by(FillRow.at, FillRow.quantity)):
            fills[fill.position_id].append(fill)
    return [_trade(row, fills[row.id]) for row in rows]


def _trade(row: PositionRow, fills: Sequence[FillRow]) -> Trade:
    held = Held.model_validate(row.state)
    exits = [f for f in fills if f.side == "CLOSE"]
    received = sum(f.price * f.quantity for f in exits)
    costs = sum(f.costs for f in fills)
    net = received - row.entry_price * row.quantity_opened - costs
    return Trade(
        symbol=row.symbol, contract=held.plan.contract.trading_symbol,
        option_type=row.option_type, opened_at=row.opened_at, closed_at=row.closed_at,
        quantity=row.quantity_opened, paid=row.entry_price,
        sold=received / row.quantity_opened, costs=costs, net=net,
        r=net / (held.risk * row.quantity_opened),
        reasons=tuple(dict.fromkeys(f.reason for f in exits)),
    )  # fmt: skip


def summary(trades: Sequence[Trade]) -> Summary:
    net = [t.net for t in trades]
    wins, losses = [n for n in net if n > 0], [n for n in net if n <= 0]
    return Summary(
        trades=len(net), wins=len(wins), net=sum(net), costs=sum(t.costs for t in trades),
        win_rate=len(wins) / len(net) if net else None,
        average_win=mean(wins) if wins else None,
        average_loss=mean(losses) if losses else None,
        expectancy=mean(net) if net else None,
        average_r=mean(t.r for t in trades) if net else None,
        profit_factor=sum(wins) / -sum(losses) if losses and sum(losses) else None,
    )  # fmt: skip
