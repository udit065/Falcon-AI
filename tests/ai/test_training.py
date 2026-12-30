"""The command line, on a database with made-up prices."""

from datetime import date, datetime

import pytest

from falcon.ai import __main__ as cli
from falcon.ai.store import ModelStore
from falcon.contracts import Timeframe
from falcon.core.clock import IST, bar_close
from falcon.core.db import CandleRow, UniverseMember, create_all, make_engine, session_factory
from falcon.testing import FakeMarket

QUICK = """
threads: 1
validation: {train_days: 20, test_days: 10, simulations: 100}
"""


@pytest.fixture
def database(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.sqlite'}")
    monkeypatch.setenv("FALCON_MODEL_DIR", str(tmp_path / "models"))
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "ai.yaml").write_text(QUICK)
    monkeypatch.setattr("falcon.core.config.CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(cli, "now", lambda: datetime(2026, 12, 25, 9, 0, tzinfo=IST))
    engine = make_engine()
    create_all(engine)
    rows = []
    for number in range(2):
        market = FakeMarket(f"STOCK{number}", days=115, seed=number)
        key = market.stock.instrument_key
        seen = datetime(2026, 12, 24, 18, 0, tzinfo=IST)
        for frame in (Timeframe.M5, Timeframe.D1):
            for c in market.candles(key, frame, market.end, 99_999):
                closed = bar_close(c.start, frame)
                rows.append(
                    dict(
                        instrument_key=key, timeframe=frame.value, start=c.start, open=c.open,
                        high=c.high, low=c.low, close=c.close, volume=c.volume, oi=None,
                        source="synthetic", data_ts=closed, received_ts=seen, status="VALID",
                    )
                )  # fmt: skip
                if frame is Timeframe.D1 and c.start.date() >= date(2026, 12, 1):
                    rows.append(
                        UniverseMember(
                            trade_date=c.start.date(), symbol=market.stock.symbol,
                            instrument_key=key, eligible=True, reason=None, source="test",
                            data_ts=c.start, received_ts=c.start, status="VALID",
                        )
                    )  # fmt: skip
    with session_factory(engine).begin() as session:
        session.bulk_insert_mappings(CandleRow, [r for r in rows if isinstance(r, dict)])
        session.add_all(r for r in rows if not isinstance(r, dict))
    return engine


def test_training_stores_a_model_that_made_up_prices_keep_out_of_use(database, capsys):
    arguments = ["train", "--from", "2026-10-05", "--task", "direction", "--assume-universe"]
    assert cli.main(arguments) == 0
    (row,) = ModelStore(database).rows()
    report = row.metrics["report"]
    assert "made up" in report["against"][0] and "survivorship" in report["against"][1]
    assert row.train_until >= datetime(2026, 12, 24, 23, 0, tzinfo=IST)
    page = next((ModelStore(database).folder).glob("*.md")).read_text()
    assert "NOT VALIDATED" in page and "Walk-forward" in page
    assert cli.main(["approve", row.id]) == 1
    assert cli.main(["list"]) == 0
    assert "Refused" in capsys.readouterr().out


def test_days_without_a_stock_list_are_left_out(database, capsys):
    assert cli.main(["train", "--from", "2026-10-05", "--task", "direction"]) == 0
    assert "on 90 samples" in capsys.readouterr().err  # 2 stocks, 15 days, 3 times a day
    assert ModelStore(database).rows() == []
