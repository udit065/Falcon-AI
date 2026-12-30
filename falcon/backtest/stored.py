"""The stored market for backtests: the same answers as the live one, with far less work.

A backtest asks for the same bars again and again, a few minutes later each time.
`StoredMarket` therefore keeps the newest bars of an instrument as plain numbers, and
`StoredList` keeps the lists of contracts. tests/backtest/test_stored.py compares every
answer with `DbMarketData`, which live runs use.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
from sqlalchemy import Engine, func, select

from falcon.contracts import Candle, Contract, OptionChain, Quote, Stock, Timeframe
from falcon.core.clock import IST, SESSION_CLOSE, SESSION_OPEN, bar_close
from falcon.core.db import CandleRow, ChainSnapshot, QuoteRow
from falcon.data.config import DataConfig
from falcon.data.market import _PER_DAY, DbMarketData
from falcon.data.past import PastBars
from falcon.data.sessions import at, last_trade_time
from falcon.data.upstox import FEED

_IST_SECONDS = 19_800
_DAY = 86_400
_FIVE = 300
_OPEN = (SESSION_OPEN.hour * 60 + SESSION_OPEN.minute) * 60
_CLOSE = (SESSION_CLOSE.hour * 60 + SESSION_CLOSE.minute) * 60
_START, _KNOWN, _RECEIVED, _FEED = 0, 7, 8, 9  # columns; 1 to 6 are prices, volume, interest
_COLUMNS = 10


class Recent:
    """A small cache that forgets what was used longest ago."""

    def __init__(self, size: int) -> None:
        self._size = size
        self._items: OrderedDict[Hashable, Any] = OrderedDict()

    def get(self, key: Hashable, make) -> Any:
        if key in self._items:
            self._items.move_to_end(key)
            return self._items[key]
        value = self._items[key] = make()
        if len(self._items) > self._size:
            self._items.popitem(last=False)
        return value

    def clear(self) -> None:
        self._items.clear()


def _day_of(start: float) -> int:
    return int(start + _IST_SECONDS) // _DAY


def _as_date(day: int) -> date:
    return date(1970, 1, 1) + timedelta(days=day)


def known_times(key: str, starts: np.ndarray, timeframe: Timeframe) -> np.ndarray:
    """`falcon.data.sessions.known_at` for many five-minute bars."""
    days = (starts + _IST_SECONDS) // _DAY
    out = starts + timeframe.minutes * 60
    for day in np.unique(days):
        last = last_trade_time(key, _as_date(int(day))).timestamp()
        mine = days == day
        out[mine] = np.minimum(out[mine], last)
    return out


@dataclass
class _Bars:
    """Bars from some moment on, oldest first."""

    rows: np.ndarray  # one row per bar
    until: datetime  # every bar that started before this is here
    whole: bool  # nothing older is stored
    # Finished bars of days that lie wholly in `rows`, by timeframe and start.
    made: dict[tuple[Timeframe, float], Candle | None] = field(default_factory=dict)


class StoredMarket(DbMarketData):
    """`DbMarketData` for reading the past."""

    def __init__(
        self, engine: Engine, config: DataConfig | None = None, past: PastBars | None = None
    ) -> None:
        super().__init__(engine, config, past)
        self._bars: OrderedDict[tuple[str, Timeframe], _Bars] = OrderedDict()
        with self._sessions() as session:
            # Before the first recorded quote and chain there is nothing to look up.
            self._first_quote = session.scalar(select(func.min(QuoteRow.data_ts)))
            self._first_chain = session.scalar(select(func.min(ChainSnapshot.data_ts)))

    def forget(self) -> None:
        """Drops the finished bars, which take far more memory than the numbers."""
        for bars in self._bars.values():
            bars.made.clear()

    # Quotes and chains

    def quote(self, instrument_key: str, as_of: datetime) -> Quote | None:
        no_quote = self._first_quote is None or as_of < self._first_quote
        if no_quote and (self._first_chain is None or as_of < self._first_chain):
            return None
        return super().quote(instrument_key, as_of)

    def chain_history(
        self, symbol: str, expiry: date, as_of: datetime, limit: int
    ) -> Sequence[OptionChain]:
        if self._first_chain is None or as_of < self._first_chain:
            return ()
        return super().chain_history(symbol, expiry, as_of, limit)

    # Candles

    def candles(
        self, instrument_key: str, timeframe: Timeframe, as_of: datetime, limit: int
    ) -> Sequence[Candle]:
        if limit <= 0:
            return ()
        if timeframe in (Timeframe.M5, Timeframe.D1):
            bars, rows = self._newest(instrument_key, timeframe, as_of, limit)
            return tuple(_single(bars, timeframe, row) for row in rows[-limit:])
        need = (limit // _PER_DAY[timeframe] + 2) * 75
        while True:
            bars, rows = self._newest(instrument_key, Timeframe.M5, as_of, need)
            cut = len(rows) >= need
            # One more than asked, because the oldest bar may have been cut.
            found = _join(instrument_key, bars, rows, timeframe, as_of, limit + 1)
            if cut and len(found) <= limit:
                found = found[1:]
            if len(found) >= limit or not cut:
                return tuple(found[-limit:])
            need *= 2

    def _newest(
        self, key: str, timeframe: Timeframe, as_of: datetime, need: int
    ) -> tuple[_Bars, np.ndarray]:
        """The same rows as `DbMarketData._rows`."""
        extra = (need // 75 + 2) * 3 if timeframe is Timeframe.M5 else 0
        bars = self._read(key, timeframe, as_of, need + extra)
        known = bars.rows[bars.rows[:, _KNOWN] <= as_of.timestamp()][-(need + extra) :]
        return bars, known[(known[:, _START] + _IST_SECONDS) % _DAY < _CLOSE]

    def _read(self, key: str, timeframe: Timeframe, as_of: datetime, count: int) -> _Bars:
        name, moment = (key, timeframe), as_of.timestamp()
        bars = self._bars.get(name)
        end = at(as_of.astimezone(IST).date() + timedelta(days=1), SESSION_OPEN)
        if bars is not None:
            self._bars.move_to_end(name)
            if bars.until < end:
                gap = (end - bars.until).days
                if gap > 30:
                    bars = None
                else:
                    new = self._load(key, timeframe, end, None, bars.until)
                    rows = np.concatenate([bars.rows, new])
                    # Long runs go on for years; only the newest part is ever asked for.
                    keep = max(2 * count, 2000)
                    bars.whole = bars.whole and len(rows) <= 2 * keep
                    if len(rows) > 2 * keep:
                        rows = _from_whole_day(rows, len(rows) - keep)
                        oldest = rows[0, _START]
                        bars.made = {k: v for k, v in bars.made.items() if k[1] >= oldest}
                    bars.rows, bars.until = rows, end
        if bars is not None:
            enough = int(np.count_nonzero(bars.rows[:, _KNOWN] <= moment)) >= count
            if bars.whole or enough:
                return bars
        # Some more than needed, so that the next question seldom has to read again.
        asked = count + 200
        rows = self._load(key, timeframe, end, asked)
        bars = _Bars(rows, end, whole=len(rows) < asked)
        self._bars[name] = bars
        self._bars.move_to_end(name)
        if len(self._bars) > 200:
            self._bars.popitem(last=False)
        return bars

    def _load(
        self, key: str, timeframe: Timeframe, end: datetime, count: int | None,
        first: datetime | None = None,
    ) -> np.ndarray:  # fmt: skip
        """Bars that start before `end`: the newest `count`, or all from `first` on."""
        c = CandleRow
        query = (
            select(
                c.start, c.open, c.high, c.low, c.close, c.volume, c.oi, c.data_ts, c.received_ts,
                c.source,
            )
            .where(c.instrument_key == key, c.timeframe == timeframe.value, c.start < end)
            .order_by(c.start.desc())
        )  # fmt: skip
        if first is not None:
            query = query.where(c.start >= first)
        if count is not None:
            query = query.limit(count)
        with self._sessions() as session:
            found = session.execute(query).all()
        rows = np.array(
            [
                (
                    s.timestamp(), o, h, low, close, v, np.nan if oi is None else oi,
                    known.timestamp(), received.timestamp(), source == FEED,
                )
                for s, o, h, low, close, v, oi, known, received, source in reversed(found)
            ],
            dtype=float,
        ).reshape(-1, _COLUMNS)  # fmt: skip
        if self._past is None or not key.startswith("NSE_FO|"):
            return rows
        packed, received = self._past.table(key, timeframe)
        starts = packed[:, 0]
        packed = packed[
            (starts < end.timestamp()) & (starts >= (first.timestamp() if first else -np.inf))
        ]
        if received is None or not len(packed):
            return rows
        if timeframe is Timeframe.D1:
            known_ = np.array([self._past.known(key, s, timeframe) for s in packed[:, 0]])
        else:
            known_ = known_times(key, packed[:, 0], timeframe)
        same = np.ones(len(packed))
        packed = np.column_stack([packed, known_, same * received.timestamp(), same * 0])
        packed = packed[~np.isin(packed[:, 0], rows[:, 0])]  # A bar stored by itself wins.
        both = np.concatenate([packed, rows])
        both = both[np.argsort(both[:, 0], kind="stable")]
        return both if count is None else both[-count:]


def _from_whole_day(rows: np.ndarray, place: int) -> np.ndarray:
    """Cuts at the start of a day at or before `place`."""
    days = (rows[:, _START] + _IST_SECONDS) // _DAY
    return rows[int(np.searchsorted(days, days[place])) :]


def _single(bars: _Bars, timeframe: Timeframe, row: np.ndarray) -> Candle:
    name = (timeframe, float(row[_START]))
    found = bars.made.get(name)
    if found is None:
        start, o, h, low, close, volume, oi = row[:7].tolist()
        found = bars.made[name] = Candle(
            start=datetime.fromtimestamp(start, IST), timeframe=timeframe, open=o, high=h, low=low,
            close=close, volume=volume, oi=None if oi != oi else oi,
        )  # fmt: skip
    return found


def _join(
    key: str, bars: _Bars, rows: np.ndarray, timeframe: Timeframe, as_of: datetime, count: int
) -> list[Candle]:
    """The newest `count` whole bars that these five-minute bars make, oldest first.

    The same rules as `DbMarketData._resample`.
    """
    if not len(rows):
        return []
    step = timeframe.minutes * 60
    local = rows[:, _START] + _IST_SECONDS
    days = local // _DAY
    part = (local % _DAY - _OPEN) // step
    edges = np.flatnonzero((np.diff(days) != 0) | (np.diff(part) != 0)) + 1
    begins = [0, *edges.tolist()]
    ends = [*edges.tolist(), len(rows)]
    oldest, newest = int(days[0]), _day_of(as_of.timestamp())
    fetched: dict[int, float | None] = {}
    out: list[Candle] = []
    for low, high in zip(reversed(begins), reversed(ends), strict=True):
        day = int(days[low])
        start = day * _DAY - _IST_SECONDS + _OPEN + int(part[low]) * step
        # A day that is cut or still running can look different next time.
        settled = oldest < day < newest
        name = (timeframe, float(start))
        if settled and name in bars.made:
            made = bars.made[name]
        else:
            if day not in fetched:
                mine = rows[(days == day) & (rows[:, _FEED] == 0), _RECEIVED]
                fetched[day] = float(mine.max()) if len(mine) else None
            made = _whole(key, rows[low:high], start, timeframe, as_of, fetched[day])
            if settled:
                bars.made[name] = made
        if made is not None:
            out.append(made)
            if len(out) == count:
                break
    return out[::-1]


def _whole(
    key: str, part: np.ndarray, start: int, timeframe: Timeframe, as_of: datetime,
    fetched: float | None,
) -> Candle | None:  # fmt: skip
    begins = datetime.fromtimestamp(start, IST)
    end = bar_close(begins, timeframe)
    if end > as_of:
        return None
    stop = min(end, last_trade_time(key, begins.date())).timestamp()
    have = set(part[:, _START].tolist())
    slot = float(start)
    while slot < stop:
        if slot not in have and (fetched is None or fetched < slot + _FIVE):
            return None
        slot += _FIVE
    values = part[:, 1:7].tolist()
    oi = values[-1][5]
    return Candle(
        start=begins, timeframe=timeframe, open=values[0][0], high=max(v[1] for v in values),
        low=min(v[2] for v in values), close=values[-1][3], volume=sum(v[4] for v in values),
        oi=None if oi != oi else oi,
    )  # fmt: skip


class StoredList:
    """A universe that remembers its answers, and has each contract in memory only once."""

    def __init__(self, source) -> None:
        self._source = source
        self._contracts = Recent(120)
        self._stocks = Recent(120)
        self._same: dict[tuple[str, date], Contract] = {}

    def forget(self) -> None:
        self._contracts.clear()
        self._same.clear()

    def stocks(self, on: date) -> Sequence[Stock]:
        return self._stocks.get(on, lambda: self._source.stocks(on))

    def contracts(self, symbol: str, on: date) -> Sequence[Contract]:
        return self._contracts.get((symbol, on), lambda: self._read(symbol, on))

    def _read(self, symbol: str, on: date) -> tuple[Contract, ...]:
        out = []
        for contract in self._source.contracts(symbol, on):
            name = (contract.instrument_key, contract.expiry)
            before = self._same.get(name)
            if before != contract:
                before = self._same[name] = contract
            out.append(before)
        return tuple(out)

    def __getattr__(self, name: str):
        """Whatever else the source has, such as `assumed`."""
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._source, name)
