"""Reads the paper account from the database, and keeps the emergency stop and the equity record.

Positions and fills are written by the paper trading engine. This only reads them.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime, time

from pydantic import ValidationError
from sqlalchemy import Engine, select

from falcon.contracts import Account, Contract, EquityMark, Fill, PortfolioRisk, Position, Stock
from falcon.core.clock import IST
from falcon.core.db import Contract as ContractRow
from falcon.core.db import (
    EquityRow,
    FillRow,
    HaltRow,
    PositionRow,
    UniverseMember,
    session_factory,
)

log = logging.getLogger(__name__)


class RiskStore:
    def __init__(self, engine: Engine) -> None:
        self._sessions = session_factory(engine)

    def account(self, as_of: datetime) -> Account | None:
        """None when the stored account does not add up. That stops new trades, not exits."""
        try:
            return self._account(as_of)
        except (LookupError, ValidationError) as problem:
            log.error("The paper account cannot be used: %s", problem)
            return None

    def _account(self, as_of: datetime) -> Account:
        midnight = datetime.combine(as_of.astimezone(IST).date(), time(0), IST)
        with self._sessions() as session:
            # The newest switch counts whatever `as_of` is: a scan looks at the start of its five
            # minutes, and an emergency stop pressed after that must still work.
            halts = select(HaltRow).order_by(HaltRow.id.desc()).limit(1)
            halt = session.scalars(halts).first()
            reset = session.scalars(
                halts.where(HaltRow.drawdown_reset, HaltRow.at <= as_of)
            ).first()
            reset_at = reset.at if reset else None

            known = select(EquityRow).where(EquityRow.at <= as_of).limit(1)
            since = known.where(EquityRow.at >= reset_at) if reset_at else known
            rows = (
                session.scalars(since.order_by(EquityRow.equity.desc())).first(),
                session.scalars(
                    known.where(EquityRow.at >= midnight).order_by(EquityRow.equity)
                ).first(),
            )
            marks = {r.at: EquityMark(at=r.at, equity=r.equity) for r in rows if r}

            fills = defaultdict(list)
            for row in session.scalars(select(FillRow).order_by(FillRow.at, FillRow.side.desc())):
                fills[row.position_id].append(row)
            positions = tuple(
                self._position(session, row, fills[row.id])
                for row in session.scalars(
                    select(PositionRow)
                    .where(PositionRow.opened_at <= as_of)
                    .order_by(PositionRow.opened_at, PositionRow.id)
                )
            )
        return Account(
            positions=positions,
            marks=tuple(marks[at] for at in sorted(marks)),
            halted=halt.halted if halt else False,
            halt_reason=halt.reason if halt and halt.halted else None,
            drawdown_reset_at=reset_at,
        )

    @staticmethod
    def _position(session, row: PositionRow, fills: list[FillRow]) -> Position:
        contract = session.get(ContractRow, (row.instrument_key, row.expiry))
        if contract is None:
            raise LookupError(f"Position {row.id}: its contract is not stored.")
        key = session.scalars(
            select(UniverseMember.instrument_key)
            .where(UniverseMember.symbol == row.symbol)
            .order_by(UniverseMember.trade_date.desc())
            .limit(1)
        ).first()
        if key is None:
            raise LookupError(f"Position {row.id}: {row.symbol} is not in the stock list.")
        opened = sum(f.quantity for f in fills if f.side == "OPEN")
        left = opened - sum(f.quantity for f in fills if f.side == "CLOSE")
        if (opened, left) != (row.quantity_opened, row.quantity_open):
            raise LookupError(f"Position {row.id}: its fills and its quantity do not match.")
        return Position(
            id=row.id,
            signal_id=row.signal_id,
            stock=Stock(symbol=row.symbol, instrument_key=key),
            contract=Contract(
                instrument_key=contract.instrument_key, symbol=contract.symbol,
                kind=contract.kind, expiry=contract.expiry, strike=contract.strike,
                lot_size=row.lot_size, tick_size=contract.tick_size,
                trading_symbol=contract.trading_symbol,
            ),
            stop_loss=row.stop_loss,
            fills=tuple(
                Fill(id=f.id, side=f.side, quantity=f.quantity, price=f.price, costs=f.costs,
                     at=f.at)
                for f in fills
            ),
        )  # fmt: skip

    def record(self, risk: PortfolioRisk) -> bool:
        """Keep the account's value. Call it each time open positions are checked.

        The daily loss limit and the drawdown only know the lows and peaks recorded here.
        """
        if risk.equity is None:
            return False
        with self._sessions.begin() as session:
            session.merge(
                EquityRow(at=risk.as_of, equity=risk.equity, payload=risk.model_dump(mode="json"))
            )
        return True

    def halt(self, reason: str, at: datetime) -> None:
        """The emergency stop: no new trades until `resume`. Exits go on."""
        self._switch(at, reason, halted=True)

    def resume(self, reason: str, at: datetime, accept_drawdown: bool = False) -> None:
        """`accept_drawdown` measures the drawdown afresh from now on."""
        self._switch(at, reason, halted=False, drawdown_reset=accept_drawdown)

    def _switch(self, at: datetime, reason: str, halted: bool, drawdown_reset=False) -> None:
        if not reason.strip():
            raise ValueError("Say why, so that it can be looked up later.")
        with self._sessions.begin() as session:
            session.add(
                HaltRow(at=at, halted=halted, drawdown_reset=drawdown_reset, reason=reason[:256])
            )
