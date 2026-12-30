"""Past bars of futures and options, packed into one value per contract.

Written once by `python -m falcon.backtest past` and only read by backtests. The live
engines never look here.
"""

from __future__ import annotations

import zlib
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
from sqlalchemy import Engine

from falcon.contracts import Candle, Timeframe
from falcon.core.db import PastBarsRow, session_factory
from falcon.data.sessions import known_at

SOURCE = "upstox-past"
_COLUMNS = 7  # start, open, high, low, close, volume, open interest


@dataclass(frozen=True, slots=True)
class PastBar:
    """Has the fields of a `candle` row that readers use."""

    instrument_key: str
    start: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    oi: float | None
    data_ts: datetime
    received_ts: datetime
    source: str = SOURCE


def pack(candles: Sequence[Candle]) -> bytes | None:
    if not candles:
        return None
    table = np.array(
        [
            (c.start.timestamp(), c.open, c.high, c.low, c.close, c.volume,
             np.nan if c.oi is None else c.oi)
            for c in sorted(candles, key=lambda c: c.start)
        ],
        dtype="<f8",
    )  # fmt: skip
    # Column by column, because neighbouring values of one column are alike and pack better.
    return zlib.compress(table.T.tobytes(), 6)


def unpack(data: bytes | None) -> np.ndarray:
    if data is None:
        return np.empty((0, _COLUMNS))
    return np.frombuffer(zlib.decompress(data), dtype="<f8").reshape(_COLUMNS, -1).T


class PastBars:
    def __init__(self, engine: Engine, keep: int = 200) -> None:
        self._sessions = session_factory(engine)
        self._keep = keep
        self._read: OrderedDict[tuple[str, Timeframe], tuple[np.ndarray, datetime | None]] = (
            OrderedDict()
        )

    def between(
        self, key: str, timeframe: Timeframe, first: datetime, end: datetime
    ) -> list[PastBar]:
        """Bars that start from `first` on and before `end`, oldest first."""
        table, received = self.table(key, timeframe)
        low, high = np.searchsorted(table[:, 0], (first.timestamp(), end.timestamp()))
        return self._bars(key, timeframe, table[low:high], received)

    def before(self, key: str, timeframe: Timeframe, as_of: datetime, count: int) -> list[PastBar]:
        """The newest `count` bars that were complete at `as_of`, oldest first."""
        table, received = self.table(key, timeframe)
        high = int(np.searchsorted(table[:, 0], as_of.timestamp()))
        # At most the newest one had started but was not complete.
        found = self._bars(key, timeframe, table[max(0, high - count - 1) : high], received)
        return [b for b in found if b.data_ts <= as_of][-count:]

    @staticmethod
    def known(key: str, start: float, timeframe: Timeframe) -> float:
        return known_at(key, datetime.fromtimestamp(start, UTC), timeframe).timestamp()

    def table(self, key: str, timeframe: Timeframe) -> tuple[np.ndarray, datetime | None]:
        name = (key, timeframe)
        if name in self._read:
            self._read.move_to_end(name)
            return self._read[name]
        with self._sessions() as session:
            row = session.get(PastBarsRow, (key, timeframe.value))
            found = (unpack(row.data), row.received_ts) if row else (unpack(None), None)
        self._read[name] = found
        if len(self._read) > self._keep:
            self._read.popitem(last=False)
        return found

    @staticmethod
    def _bars(
        key: str, timeframe: Timeframe, table: np.ndarray, received: datetime | None
    ) -> list[PastBar]:
        out = []
        for start, *prices, volume, oi in table.tolist():
            begins = datetime.fromtimestamp(start, UTC)
            out.append(
                PastBar(
                    key, begins, *prices, volume, None if oi != oi else oi,
                    known_at(key, begins, timeframe), received,
                )  # fmt: skip
            )
        return out
