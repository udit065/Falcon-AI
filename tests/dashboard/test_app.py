"""Runs every page without a browser. Needs the `web` extra."""

from pathlib import Path

import pytest

from falcon.core.db import create_all, make_engine
from falcon.dashboard import __main__ as launcher
from falcon.dashboard import demo
from falcon.dashboard.read import Reader, made_up
from falcon.testing import FakeMarket

APP = str(Path(launcher.__file__).with_name("app.py"))
PAGES = (
    "overview", "scanner", "best", "stock", "smc", "option_chain", "futures", "sector_page",
    "trades", "risk_page", "later", "health",
)  # fmt: skip


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    path = tmp_path_factory.mktemp("demo") / "demo.sqlite"
    market = demo.Market(
        [
            FakeMarket("DEMOUP", trend=0.004, oi_growth=0.03, seed=1),
            FakeMarket("DEMONODATA", missing=frozenset({"candles", "quote", "chain"})),
        ]
    )
    demo.build(path, market)
    return f"sqlite:///{path}"


def run_page(name):
    from falcon.dashboard import app

    getattr(app, name)(app.scan())


@pytest.fixture
def testing(monkeypatch, tmp_path):
    """Streamlit's own test tools, with nothing remembered from the test before."""
    found = pytest.importorskip("streamlit.testing.v1")
    streamlit = pytest.importorskip("streamlit")
    streamlit.cache_data.clear()
    streamlit.cache_resource.clear()
    monkeypatch.chdir(tmp_path)
    for name in ("DATABASE_URL", "UPSTOX_ANALYTICS_TOKEN", launcher.DATABASE):
        monkeypatch.delenv(name, raising=False)
    return found.AppTest


@pytest.mark.parametrize("page", PAGES)
def test_every_page_opens(testing, stored, monkeypatch, page):
    monkeypatch.setenv(launcher.DATABASE, stored)
    shown = testing.from_function(run_page, args=(page,), default_timeout=30).run()
    assert not shown.exception
    assert shown.title


def test_a_stock_without_data_opens(testing, stored, monkeypatch):
    monkeypatch.setenv(launcher.DATABASE, stored)
    for page in ("stock", "option_chain", "smc"):
        shown = testing.from_function(run_page, args=(page,), default_timeout=30)
        shown.session_state["stock"] = "DEMONODATA"
        assert not shown.run().exception


def test_made_up_prices_carry_the_banner(testing, stored, monkeypatch):
    monkeypatch.setenv(launcher.DATABASE, stored)
    assert "made up" in testing.from_file(APP, default_timeout=30).run().error[0].value


def test_made_up_prices_in_the_real_database_carry_it_too(testing, stored, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", stored)
    assert "made up" in testing.from_file(APP, default_timeout=30).run().error[0].value


def test_without_a_scan_the_app_says_so(testing, tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'empty.sqlite'}"
    engine = make_engine(url)
    create_all(engine)
    engine.dispose()
    monkeypatch.setenv("DATABASE_URL", url)
    shown = testing.from_file(APP, default_timeout=30).run()
    assert not shown.exception and not shown.error
    assert "No scan" in shown.info[0].value


def test_the_demonstration_is_marked_as_made_up_in_its_own_data(stored):
    engine = make_engine(stored)
    scan = Reader(engine).scan()
    assert {s.symbol for s in scan.signals} == {"DEMOUP", "DEMONODATA"}
    assert made_up(scan.signals)
    assert len(Reader(engine).prices("DEMOUP", scan.as_of)) > 300
    engine.dispose()


def test_the_launcher_serves_this_computer_only():
    command = launcher.command(8501)
    assert command[command.index("--server.address") + 1] == "127.0.0.1"
    assert command[command.index("--browser.gatherUsageStats") + 1] == "false"
