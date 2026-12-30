"""A stored scan of made-up stocks, so that the dashboard can be tried without a token.

This is the one file here that runs the scanner. It keeps the result in its own database,
never in the real one. Every stock's name starts with DEMO.
"""

from __future__ import annotations

import os
import zlib
from datetime import timedelta
from pathlib import Path

from falcon.contracts import Timeframe
from falcon.core.clock import IST, bar_close
from falcon.core.db import CandleRow, UniverseMember, create_all, make_engine, session_factory
from falcon.core.registry import engines
from falcon.dashboard.read import SYNTHETIC
from falcon.decision import DecisionEngine
from falcon.pipeline.config import load
from falcon.pipeline.demo import DemoMarket
from falcon.pipeline.scan import Scanner, scan_time
from falcon.pipeline.store import ScanStore
from falcon.strikes import SELECTOR
from falcon.testing import FakeMarket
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
    return found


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
        scanner = Scanner(
            market, market, demo_engines(), DecisionEngine(SELECTOR, DETECTOR), ScanStore(engine),
            load(),
        )  # fmt: skip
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
