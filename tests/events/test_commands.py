"""The commands, on a database in a temporary folder and without a network."""

from datetime import date, timedelta

import httpx
import pytest
from results_helpers import LABELS, Site, quarterly

from falcon.core.clock import IST, now
from falcon.core.db import UniverseMember, create_all, make_engine, session_factory
from falcon.data import upstox as client
from falcon.events.__main__ import main as events
from falcon.fundamentals.__main__ import main as fundamentals


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'x.sqlite'}")
    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", "x")
    engine = make_engine()
    create_all(engine)
    at = now()
    with session_factory(engine).begin() as session:
        for symbol in ("TESTCO", "SAMPLECO"):
            session.add(
                UniverseMember(
                    trade_date=at.astimezone(IST).date(), symbol=symbol, eligible=True,
                    instrument_key=f"NSE_EQ|{symbol}", source="test", data_ts=at, received_ts=at,
                    status="VALID",
                )
            )  # fmt: skip
    engine.dispose()
    found = Site()
    found.quarters["consolidated"] = quarterly([10, 9, 8, 7], [1, 1, 1, 1], LABELS[1:])
    real = httpx.Client
    monkeypatch.setattr(
        client.httpx, "Client",
        lambda **k: real(**{**k, "transport": httpx.MockTransport(found)}),
    )  # fmt: skip
    return found


def test_results(site, capsys):
    assert fundamentals(["refresh"]) == 0
    assert "2 of 2 stocks" in capsys.readouterr().out
    assert fundamentals(["note", "testco", "2026-09", "ebitda", "1,250", "--source", "report"]) == 0
    assert fundamentals(["note", "testco", "2026-09", "ebitda", "much", "--source", "report"]) == 2
    capsys.readouterr()
    assert fundamentals(["show", "TESTCO"]) == 0
    assert '"ebitda": 1250.0' in capsys.readouterr().out
    assert fundamentals(["show", "NOBODY"]) == 2
    site.quarters["consolidated"] = ["a new shape"]
    assert fundamentals(["refresh", "TESTCO"]) == 1


def test_events(site, capsys):
    soon = date.fromordinal(now().astimezone(IST).date().toordinal() + 5)
    assert events(["refresh"]) == 0
    assert events(["add", "results", "TESTCO"]) == 2
    assert events(["add", "results", "NOBODY", "--date", str(soon)]) == 2
    assert events(["add", "results", "testco", "sampleco", "--date", str(soon)]) == 0
    capsys.readouterr()
    assert events(["calendar"]) == 0
    out = capsys.readouterr().out
    assert "SAMPLECO, TESTCO" in out and "2 known events" in out
    assert events(["remove", "TESTCO", f"results|{soon}"]) == 0
    assert events(["remove", "TESTCO", f"results|{soon + timedelta(days=1)}"]) == 2
    capsys.readouterr()
    events(["calendar"])
    assert "1 known events" in capsys.readouterr().out
