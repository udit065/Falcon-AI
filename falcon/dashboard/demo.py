"""A stored scan of made-up stocks, so that the dashboard can be tried without a token.

This is the one file here that runs the scanner. It keeps the result in its own database,
never in the real one. Every stock's name starts with DEMO.
"""

from __future__ import annotations

import os
import zlib
from collections.abc import Sequence
from datetime import date, datetime, time, timedelta
from pathlib import Path

from sqlalchemy import Engine

from falcon.ai.engine import AiEngine
from falcon.contracts import Timeframe
from falcon.core.clock import IST, bar_close
from falcon.core.db import CandleRow, UniverseMember, create_all, make_engine, session_factory
from falcon.core.registry import engines
from falcon.dashboard import demo_outside as outside
from falcon.dashboard.read import SYNTHETIC
from falcon.data.sessions import at
from falcon.decision import DecisionEngine
from falcon.pipeline.config import load
from falcon.pipeline.demo import DemoMarket
from falcon.pipeline.desk import Desk, _made_up, _store_lists
from falcon.pipeline.scan import Scanner, scan_time
from falcon.pipeline.store import ScanStore
from falcon.strikes import SELECTOR
from falcon.testing import FakeMarket, WithExternal
from falcon.traps import DETECTOR

INDEX = "NSE_INDEX|"
STOCKS = (
    # name, daily trend, volatility, price, seed
    ("DEMOSTEEL", 0.002, 0.20, 400, 59), ("DEMOPHARMA", 0.002, 0.20, 400, 18),
    ("DEMOMOTORS", 0.004, 0.20, 400, 10), ("DEMOPOWER", -0.003, 0.25, 1500, 35),
    ("DEMOCEMENT", -0.004, 0.35, 400, 16), ("DEMOBANK", 0.0, 0.25, 1000, 3),
    ("DEMOTECH", 0.003, 0.30, 2200, 21), ("DEMOFOODS", -0.002, 0.18, 700, 22),
)  # fmt: skip


class Market(DemoMarket):
    """Also has index prices, so that the market regime can be shown."""

    def __init__(self, markets) -> None:
        super().__init__(markets)
        self._indices: dict[str, FakeMarket] = {}
        self._chains: dict = {}

    @classmethod
    def sample(cls) -> Market:
        return cls(
            [
                *(
                    FakeMarket(n, trend=t, volatility=v, price=p, seed=s, oi_growth=0.03, days=90)
                    for n, t, v, p, s in STOCKS
                ),
                FakeMarket("DEMOLATE", trend=0.004, stale_minutes=60, seed=5),
                FakeMarket("DEMONODATA", missing=frozenset({"candles", "quote", "chain"})),
            ]
        )

    def candles(self, instrument_key, timeframe, as_of, limit):
        if not instrument_key.startswith(INDEX):
            return super().candles(instrument_key, timeframe, as_of, limit)
        if instrument_key not in self._indices:
            seed = zlib.crc32(instrument_key.encode())
            vix = "VIX" in instrument_key
            self._indices[instrument_key] = FakeMarket(
                "DEMOINDEX", days=90, seed=seed, trend=0 if vix else (seed % 5 - 1) / 1000,
                volatility=0.6 if vix else 0.12, price=14 if vix else 25_000,
            )  # fmt: skip
        index = self._indices[instrument_key]
        return index.candles(index.stock.instrument_key, timeframe, as_of, limit)

    def chain(self, symbol, expiry, as_of):
        """Remembered, because every check asks for the same closes of the past weeks."""
        key = (symbol, expiry, as_of)
        if key not in self._chains:
            self._chains[key] = super().chain(symbol, expiry, as_of)
        return self._chains[key]


def demo_engines():
    """The real engines, with the made-up stocks put into three sectors."""
    found = engines()
    sector = found["sector"]
    names = [name for name, *_ in STOCKS]
    groups = dict(zip(("metals", "auto", "it"), (names[0:3], names[3:6], names[6:]), strict=True))
    settings = sector.config
    found["sector"] = type(sector)(
        settings.model_copy(
            update={
                "sectors": {
                    name: s.model_copy(update={"stocks": tuple(groups.get(name, ()))})
                    for name, s in settings.sectors.items()
                }
            }
        )
    )
    found["ai"] = AiEngine(store=outside.Models)
    return found


def trade(engine: Engine, market, scanner: Scanner, days: Sequence[date], until: datetime) -> None:
    """Paper trades under the real rules. Only the BUY signals that start them are made up,
    because the decision engine finds almost no BUY in made-up prices."""
    _store_lists(engine, market, days[0])
    desk = Desk(engine, market, market, say=lambda text: None)
    desk.scanner = scanner  # with the made-up AI models and sectors
    for day in days:
        moment = at(day, time(9, 20))
        while moment <= min(until, at(day, time(15, 30))):
            if day == days[0] and moment.time() == time(10, 20):
                for signal in _made_up(market, moment):
                    ScanStore(engine).save(signal)
            desk.check(moment)
            moment += timedelta(minutes=60)


def build(path: Path, market: DemoMarket | None = None) -> None:
    """Writes a new file and puts it in place only when it is complete."""
    market = market or Market.sample()
    part = path.with_suffix(".part")
    part.unlink(missing_ok=True)
    engine = make_engine(f"sqlite:///{part}")
    try:
        create_all(engine)
        close = scan_time(market.end)
        day = close.astimezone(IST).date()
        stocks = market.stocks(day)
        origin = {"source": SYNTHETIC, "received_ts": close, "status": "VALID"}
        with session_factory(engine).begin() as session:
            for stock in stocks:
                key = stock.instrument_key
                session.add(
                    UniverseMember(
                        trade_date=day,
                        symbol=stock.symbol,
                        instrument_key=key,
                        eligible=True,
                        reason=None,
                        data_ts=close,
                        **origin,
                    )  # fmt: skip
                )
                session.add_all(
                    CandleRow(
                        instrument_key=key, timeframe=bar.timeframe.value, start=bar.start,
                        open=bar.open, high=bar.high, low=bar.low, close=bar.close,
                        volume=bar.volume, oi=bar.oi,
                        data_ts=bar_close(bar.start, Timeframe.M5), **origin,
                    )
                    for bar in market.candles(key, Timeframe.M5, close, 375)
                )  # fmt: skip
        known = WithExternal(market, *outside.outside(stocks, close))
        scanner = Scanner(
            known, known, demo_engines(),
            DecisionEngine(SELECTOR, DETECTOR, probability=outside.chance),
            ScanStore(engine), load(),
        )  # fmt: skip
        outside.save_models(engine, close)
        before = [d for n in range(1, 8) if (d := day - timedelta(days=n)).weekday() < 5]
        sides = {
            name: "PE" if trend < 0 else "CE"
            for name, trend, *_ in STOCKS
            if name in market.markets
        }
        outside.past_trades(engine, sides, before[0] - timedelta(days=1))
        trade(engine, known, scanner, (before[0], day), close - timedelta(minutes=70))
        for minutes in (60, 30):
            scanner.run(close - timedelta(minutes=minutes), stocks)
        # One file, without the side files of SQLite's write-ahead log.
        with engine.connect() as connection:
            connection.exec_driver_sql("PRAGMA journal_mode=DELETE")
    finally:
        engine.dispose()
    os.replace(part, path)


def database(folder: Path = Path("var")) -> str:
    """The address of the demonstration database. It is made again when the code changes."""
    package = Path(__file__).parents[1]
    version = int(max(f.stat().st_mtime for f in package.rglob("*.py")))
    path = folder / f"demo-{version}.sqlite"
    if not path.exists():
        folder.mkdir(exist_ok=True)
        build(path)
        for old in folder.glob("demo-*.sqlite"):
            if old != path:
                try:
                    old.unlink()
                except OSError:  # Windows: still open in another dashboard.
                    pass
    return f"sqlite:///{path}"
