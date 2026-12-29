import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from falcon.core.clock import IST
from falcon.core.db import DataQualityLog, create_all, make_engine, session_factory
from falcon.data.config import DataConfig
from falcon.data.market import DbMarketData
from falcon.data.quality import QualityLog
from falcon.data.store import Store

sys.path.insert(0, str(Path(__file__).parent))  # Makes data_helpers importable.
from data_helpers import Clock  # noqa: E402


@pytest.fixture
def box(tmp_path):
    """A database with its store, reader, quality log and a clock that tests can move."""
    engine = make_engine(f"sqlite:///{tmp_path / 'data.sqlite'}")
    create_all(engine)
    config = DataConfig()
    log = QualityLog(session_factory(engine))
    clock = Clock(datetime(2026, 12, 28, 20, 0, tzinfo=IST))
    store = Store(engine, config, log, clock)

    def issues():
        log.flush(clock())
        with session_factory(engine)() as session:
            out = {}
            for row in session.scalars(select(DataQualityLog)):
                out[row.issue] = out.get(row.issue, 0) + row.count
            return out

    yield SimpleNamespace(
        engine=engine, config=config, log=log, clock=clock, store=store,
        market=DbMarketData(engine, config), issues=issues,
    )  # fmt: skip
    engine.dispose()
