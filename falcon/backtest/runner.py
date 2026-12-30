"""Collects setups day by day, in several processes, and keeps finished days on disk.

A long backtest can be stopped and started again: a finished day is read back, unless the
code, the settings or the stored data have changed since.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import signal
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, datetime, time, timedelta
from pathlib import Path

from sqlalchemy import Engine, func, select

from falcon.backtest.collect import Collector, Setup, trading_days
from falcon.backtest.config import BacktestConfig, load
from falcon.backtest.market import AssumedUniverse, GuardedMarket, RebuiltMarket
from falcon.backtest.past import test_stocks, without_unfinished
from falcon.backtest.stored import StoredList, StoredMarket
from falcon.contracts import Stock
from falcon.core.clock import IST, now
from falcon.core.config import CONFIG_DIR, database_url
from falcon.core.db import (
    CandleRow,
    ChainSnapshot,
    Contract,
    ModelRow,
    PastBarsRow,
    UniverseMember,
    create_all,
    make_engine,
    session_factory,
)
from falcon.core.registry import engines
from falcon.core.safety import assert_paper_only
from falcon.data.config import load as load_data_config
from falcon.data.past import PastBars
from falcon.data.sessions import at
from falcon.strikes import SELECTOR
from falcon.traps import DETECTOR
from falcon.universe import StoredUniverse

# A trade ends at the latest a week after its contract, which is at most 45 days away.
LONGEST_TRADE = timedelta(days=60)
PACKAGE = Path(__file__).parents[1]


def open_market(engine: Engine, cfg: BacktestConfig, assume_universe: bool):
    stored = StoredUniverse(engine)
    universe = AssumedUniverse(stored, engine) if assume_universe else stored
    universe = StoredList(universe)
    past = PastBars(engine)
    base = StoredMarket(engine, load_data_config(), past)
    rebuilt = RebuiltMarket(
        base, universe, engine, cfg.assumed_spread_pct, cfg.max_quote_age_minutes, past
    )
    return GuardedMarket(rebuilt), universe


def fingerprint(
    engine: Engine, last: date, symbols: Sequence[str] | None, *parts: object
) -> str:
    """Changes with the code, the settings, the approved models and the data up to `last`."""
    digest = hashlib.sha256(json.dumps([str(p) for p in (symbols, *parts)]).encode())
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
        # Only the tested stocks: `past` may still be loading others.
        loaded = select(func.count(), func.max(PastBarsRow.received_ts)).join(
            Contract, Contract.instrument_key == PastBarsRow.instrument_key
        )
        if symbols:
            loaded = loaded.where(Contract.symbol.in_(symbols))
        digest.update(repr(tuple(session.execute(loaded).one())).encode())
        # The AI engine answers with the approved models, so another model is another result.
        approved = select(ModelRow.id).where(ModelRow.approved_at.is_not(None))
        digest.update(repr(sorted(session.scalars(approved))).encode())
    return digest.hexdigest()[:16]


def chosen_beforehand() -> tuple[date, list[str]]:
    engine = make_engine(database_url())
    create_all(engine)
    try:
        return test_stocks(engine)
    finally:
        engine.dispose()


def stored_setups(
    first: date, last: date | None, cache: Path, *, symbols: Sequence[str] = (),
    assume_universe: bool = False, workers: int = 0,
    report: Callable[[str], None] = lambda _: None,
) -> tuple[list[Setup], list[date]]:  # fmt: skip
    """The setups of every day that has a stock list and prices, and those days."""
    url, today = database_url(), now().astimezone(IST).date()
    last = min(last or today, today)
    engine = make_engine(url)
    create_all(engine)
    market, universe = open_market(engine, load(), assume_universe)
    probe: dict[str, Stock] = {}
    for back in range(0, (last - first).days + 1, 7):
        for stock in universe.stocks(last - timedelta(days=back)):
            if not symbols or stock.symbol in symbols:
                probe.setdefault(stock.symbol, stock)
    # Trades may end after the last tested day, so the calendar goes on. Not always to today:
    # each new day would have an old test start from the beginning after a stop.
    calendar = trading_days(
        market, list(probe.values()), first, min(today, last + LONGEST_TRADE)
    )
    wanted = [d for d in calendar if d <= last]
    days = [d for d in wanted if universe.stocks(d)]
    listed = len(days)
    days = without_unfinished(engine, days, symbols)
    engine.dispose()
    if listed < len(wanted):
        report(f"{len(wanted) - listed} days left out: no stock list was stored for them.")
    if len(days) < listed:
        report(f"{listed - len(days)} days left out: their option prices are not all loaded yet.")
    if not days:
        return [], []
    setups = collect(
        url, days, calendar, cache, symbols=tuple(symbols) or None,
        assume_universe=assume_universe, workers=workers, report=report,
    )  # fmt: skip
    return setups, days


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
        others = set(multiprocessing.active_children())
        try:
            jobs = {pool.submit(_day, d, tuple(calendar), symbols): d for d in todo}
            for count, job in enumerate(as_completed(jobs), 1):
                day = jobs[job]
                _save(_file(folder, day), job.result())
                report(f"{count} of {len(todo)} days done ({day}).")
        except BaseException:
            # Ctrl+C, or a worker that broke: leave now. Finished days are saved, and the pool
            # would otherwise first work through every day that is left.
            pool.shutdown(wait=False, cancel_futures=True)
            for worker in set(multiprocessing.active_children()) - others:
                worker.terminate()
            raise
        finally:
            pool.shutdown()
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


def _stop_with_parent() -> None:
    parent = multiprocessing.parent_process()
    if parent is not None:
        parent.join()
        os._exit(1)


def _start(url: str, assume_universe: bool) -> None:
    global _collector
    # Ctrl+C reaches every process of the window; `collect` alone decides what it means.
    if multiprocessing.parent_process() is not None:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        # If the test is killed, its workers must not stay behind and use up the memory.
        threading.Thread(target=_stop_with_parent, daemon=True).start()
    assert_paper_only()
    cfg = load()
    market, universe = open_market(make_engine(url), cfg, assume_universe)
    _collector = Collector(market, universe, engines(), SELECTOR, cfg, DETECTOR)


def _day(day: date, calendar: Sequence[date], symbols: Sequence[str] | None) -> list[Setup]:
    assert _collector is not None
    return _collector.day(day, calendar, symbols)


def run_folder(root: Path, now: datetime) -> Path:
    return root / f"{now:%Y%m%d-%H%M%S}"
