"""Scans stocks in several processes, because one stock takes about a second of computing.

Each process has its own database connection and only reads. The caller stores the results.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from typing import Any

from falcon.contracts import Signal, Stock
from falcon.pipeline.config import PipelineConfig
from falcon.start.processes import free_memory

_scanner: Any = None  # one per worker process


def count(config: PipelineConfig, stocks: int) -> int:
    """0 means automatic: all processors but one, no more than 8, and no more than fit into the
    free memory. Once Windows has to swap, more processes make a scan slower, not faster."""
    workers = config.workers
    if not workers:
        workers = min((os.cpu_count() or 1) - 1, 8)
        free = free_memory()
        if free is not None:
            workers = min(workers, (free - config.spare_memory_mb) // config.worker_memory_mb)
    return max(1, min(workers, stocks // 4))


def pool(size: int, database_url: str) -> ProcessPoolExecutor:
    # "spawn" everywhere: a forked process would share the parent's database connection.
    return ProcessPoolExecutor(
        size, multiprocessing.get_context("spawn"), initializer=_start, initargs=(database_url,)
    )


def _start(database_url: str) -> None:
    global _scanner
    from falcon.core.db import make_engine
    from falcon.core.registry import engines
    from falcon.core.safety import assert_paper_only
    from falcon.data.config import load as load_data_config
    from falcon.data.market import DbMarketData
    from falcon.decision import DecisionEngine
    from falcon.pipeline.account import AccountGate
    from falcon.pipeline.config import load
    from falcon.pipeline.scan import Scanner
    from falcon.probability import ProbabilityEngine
    from falcon.strikes import SELECTOR
    from falcon.traps import DETECTOR
    from falcon.universe import StoredUniverse

    assert_paper_only()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    engine = make_engine(database_url)
    data = DbMarketData(engine, load_data_config())
    decider = DecisionEngine(
        SELECTOR, DETECTOR, risk=AccountGate(engine, data), probability=ProbabilityEngine()
    )
    _scanner = Scanner(data, StoredUniverse(engine), engines(), decider, None, load())


def examine(stock: Stock, as_of: datetime, signals: Sequence[Signal]) -> Any:
    return _scanner.examine(stock, as_of, signals)
