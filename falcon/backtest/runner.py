"""Collects setups day by day, in several processes, and keeps finished days on disk.

A long backtest can be stopped and started again: a finished day is read back, unless the
code, the settings or the stored data have changed since.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, datetime, time
from pathlib import Path

from sqlalchemy import Engine, func, select

from falcon.backtest.collect import Collector, Setup
from falcon.backtest.config import BacktestConfig, load
from falcon.backtest.market import AssumedUniverse, GuardedMarket, RebuiltMarket
from falcon.core.config import CONFIG_DIR
from falcon.core.db import CandleRow, ChainSnapshot, UniverseMember, make_engine, session_factory
from falcon.core.registry import engines
from falcon.core.safety import assert_paper_only
from falcon.data.config import load as load_data_config
from falcon.data.market import DbMarketData
from falcon.data.sessions import at
from falcon.strikes import SELECTOR
from falcon.universe import StoredUniverse

PACKAGE = Path(__file__).parents[1]


def trap_detector():
    from falcon import traps

    return getattr(traps, "DETECTOR", None)


def open_market(engine: Engine, cfg: BacktestConfig, assume_universe: bool):
    stored = StoredUniverse(engine)
    universe = AssumedUniverse(stored, engine) if assume_universe else stored
    base = DbMarketData(engine, load_data_config())
    rebuilt = RebuiltMarket(
        base, universe, engine, cfg.assumed_spread_pct, cfg.max_quote_age_minutes
    )
    return GuardedMarket(rebuilt), universe


def fingerprint(engine: Engine, last: date, *parts: object) -> str:
    """Changes whenever the code, the settings or the data up to `last` change."""
    digest = hashlib.sha256(json.dumps([str(p) for p in parts]).encode())
    files = [*sorted(PACKAGE.rglob("*.py")), *sorted(CONFIG_DIR.glob("*.yaml"))]
    for file in files:
        digest.update(file.name.encode() + file.read_bytes())
    end = at(last, time(23, 59))
    with session_factory(engine)() as session:
        for table in (CandleRow, ChainSnapshot, UniverseMember):
            row = session.execute(
                select(func.count(), func.max(table.received_ts)).where(table.data_ts <= end)
            ).one()
            digest.update(repr(tuple(row)).encode())
    return digest.hexdigest()[:16]


def collect(
    url: str, days: Sequence[date], calendar: Sequence[date], cache: Path, *,
    symbols: Sequence[str] | None, assume_universe: bool, workers: int,
    report: Callable[[str], None] = lambda _: None,
) -> list[Setup]:  # fmt: skip
    """`days` are tested; `calendar` also has the later days in which trades may end."""
    engine = make_engine(url)
    key = fingerprint(engine, calendar[-1], symbols, assume_universe, *calendar)
    engine.dispose()
    folder = cache / key
    folder.mkdir(parents=True, exist_ok=True)
    todo = [d for d in days if not _file(folder, d).exists()]
    if len(todo) < len(days):
        report(f"{len(days) - len(todo)} of {len(days)} days were already done.")
    if todo:
        size = max(1, min(workers or (os.cpu_count() or 2) - 1, len(todo), 8))
        pool = ProcessPoolExecutor(
            size, multiprocessing.get_context("spawn"),
            initializer=_start, initargs=(url, assume_universe),
        )  # fmt: skip
        with pool:
            jobs = {pool.submit(_day, d, tuple(calendar), symbols): d for d in todo}
            for count, job in enumerate(as_completed(jobs), 1):
                day = jobs[job]
                _save(_file(folder, day), job.result())
                report(f"{count} of {len(todo)} days done ({day}).")
    return [s for d in days for s in _read(_file(folder, d))]


def _file(folder: Path, day: date) -> Path:
    return folder / f"{day}.jsonl"


def _save(path: Path, setups: Sequence[Setup]) -> None:
    """Written beside the final name first, so that a stop never leaves half a day."""
    part = path.with_suffix(".part")
    part.write_text("".join(s.model_dump_json() + "\n" for s in setups), encoding="utf-8")
    part.replace(path)


def _read(path: Path) -> list[Setup]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Setup.model_validate_json(line) for line in lines]


_collector: Collector | None = None  # one per worker process


def _start(url: str, assume_universe: bool) -> None:
    global _collector
    assert_paper_only()
    cfg = load()
    market, universe = open_market(make_engine(url), cfg, assume_universe)
    _collector = Collector(market, universe, engines(), SELECTOR, cfg, trap_detector())


def _day(day: date, calendar: Sequence[date], symbols: Sequence[str] | None) -> list[Setup]:
    assert _collector is not None
    return _collector.day(day, calendar, symbols)


def run_folder(root: Path, now: datetime) -> Path:
    return root / f"{now:%Y%m%d-%H%M%S}"
