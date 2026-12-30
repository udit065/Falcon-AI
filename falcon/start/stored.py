"""What the database already has, which decides what must be loaded."""

from __future__ import annotations

from datetime import date, datetime, timedelta

from sqlalchemy import func, select

from falcon.contracts import Timeframe
from falcon.core.clock import IST
from falcon.core.db import CandleRow, UniverseMember, create_all, make_engine, session_factory
from falcon.dashboard.read import Reader
from falcon.data.__main__ import App
from falcon.data.sessions import is_derivative
from falcon.data.upstox import FEED


class Stored:
    def __init__(self) -> None:
        self._engine = make_engine()
        create_all(self._engine)
        self._sessions = session_factory(self._engine)

    def close(self) -> None:
        self._engine.dispose()

    def list_day(self) -> date | None:
        """The day of the newest F&O stock list."""
        with self._sessions() as session:
            return session.scalar(select(func.max(UniverseMember.trade_date)))

    def late(self, day: date) -> tuple[list[str], list[str]]:
        """Instruments without that day's final prices: stocks and indices, then futures."""
        app = App()
        try:
            keys = app.default_keys()
        finally:
            app.close()
        with self._sessions() as session:
            rows = session.execute(
                select(CandleRow.instrument_key, func.max(CandleRow.start))
                .where(CandleRow.timeframe == Timeframe.D1.value, CandleRow.source != FEED)
                .group_by(CandleRow.instrument_key)
            ).all()
        have = {key for key, start in rows if start.astimezone(IST).date() >= day}
        keys = [k for k in keys if k not in have]
        return [k for k in keys if not is_derivative(k)], [k for k in keys if is_derivative(k)]

    def prices_fresh(self, moment: datetime) -> bool:
        """Whether live 5-minute prices are arriving. False on a holiday."""
        with self._sessions() as session:
            found = session.scalar(
                select(CandleRow.instrument_key)
                .where(
                    CandleRow.timeframe == Timeframe.M5.value,
                    CandleRow.start >= moment - timedelta(minutes=15),
                    CandleRow.instrument_key.in_(
                        select(UniverseMember.instrument_key).distinct()
                    ),
                )
                .limit(1)
            )  # fmt: skip
        return found is not None

    def has_scan(self) -> bool:
        return Reader(self._engine).ready()
