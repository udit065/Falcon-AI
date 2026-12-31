"""Runs every page without a browser. Needs the `web` extra."""

import sys
from pathlib import Path

import pytest

from falcon.core.db import create_all, make_engine
from falcon.core.registry import engines
from falcon.dashboard import __main__ as launcher
from falcon.dashboard import demo, look
from falcon.dashboard.read import Reader, made_up
from falcon.decision import DecisionEngine
from falcon.pipeline.config import load
from falcon.pipeline.scan import Scanner
from falcon.pipeline.store import ScanStore
from falcon.strikes import SELECTOR
from falcon.testing import FakeMarket
from falcon.traps import DETECTOR

APP = str(Path(launcher.__file__).with_name("app.py"))
PAGES = (
    "overview", "scanner", "best", "stock", "smc", "option_chain", "futures", "sector_page",
    "investors", "results", "announcements", "world", "ai", "trades", "risk_page", "learning",
    "health",
)  # fmt: skip


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    path = tmp_path_factory.mktemp("demo") / "demo.sqlite"
    market = demo.Market(
        [
            FakeMarket("DEMOSTEEL", trend=0.004, oi_growth=0.03, seed=1),
            FakeMarket("DEMONODATA", missing=frozenset({"candles", "quote", "chain"})),
        ]
    )
    demo.build(path, market)
    return f"sqlite:///{path}"


@pytest.fixture(scope="module")
def bare(tmp_path_factory):
    """A scan without anything from outside, without trades and without models."""
    url = f"sqlite:///{tmp_path_factory.mktemp('bare') / 'bare.sqlite'}"
    engine = make_engine(url)
    create_all(engine)
    market = FakeMarket("DEMOSTEEL", days=30)
    scanner = Scanner(
        market, market, engines(), DecisionEngine(SELECTOR, DETECTOR), ScanStore(engine), load()
    )
    scanner.run(market.end, [market.stock])
    engine.dispose()
    return url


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
    # Streamlit puts each page here as the main program, and new processes would start from it.
    monkeypatch.setitem(sys.modules, "__main__", sys.modules["__main__"])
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


def test_the_new_pages_show_what_was_stored(testing, stored, monkeypatch):
    monkeypatch.setenv(launcher.DATABASE, stored)
    for page, titles in {
        "investors": {"By stock"}, "results": {"Newest results"}, "ai": {"Trained models"},
        "announcements": {"Last days"}, "world": {"Foreign markets", "World events"},
        "trades": {"Open now", "Trade journal"}, "learning": {"Suggestions", "How trades ended"},
    }.items():  # fmt: skip
        shown = testing.from_function(run_page, args=(page,), default_timeout=30).run()
        assert titles <= {x.value for x in shown.subheader}, page
        assert shown.dataframe, page


def test_without_answers_from_outside_the_pages_say_unknown(testing, bare, monkeypatch):
    """As in the real database before the Upstox token is in."""
    monkeypatch.setenv(launcher.DATABASE, bare)
    for page in ("investors", "results", "announcements", "world", "ai"):
        shown = testing.from_function(run_page, args=(page,), default_timeout=30).run()
        assert not shown.exception, page
        assert any("UNKNOWN" in x.value for x in shown.info), page
    for page in ("trades", "learning", "risk_page"):
        shown = testing.from_function(run_page, args=(page,), default_timeout=30).run()
        assert not shown.exception and shown.info, page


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
    assert {s.symbol for s in scan.signals} == {"DEMOSTEEL", "DEMONODATA"}
    assert made_up(scan.signals)
    assert len(Reader(engine).prices("DEMOSTEEL", scan.as_of)) > 300
    engine.dispose()


def test_the_launcher_serves_this_computer_only():
    command = launcher.command(8501)
    assert command[command.index("--server.address") + 1] == "127.0.0.1"
    assert command[command.index("--browser.gatherUsageStats") + 1] == "false"


def test_it_starts_dark_and_the_button_switches_and_is_remembered(testing, stored, monkeypatch):
    monkeypatch.setenv(launcher.DATABASE, stored)

    def started():
        command = launcher.command(8501)
        return command[command.index("--theme.base") + 1]

    assert started() == "dark"
    from streamlit import config

    before = {name: config.get_option(name) for name in look.options(look.DARK)}
    try:
        shown = testing.from_file(APP, default_timeout=60).run()
        for label, theme in (("☀️ Light", "light"), ("🌙 Dark", "dark")):
            assert shown.button(key="theme").label == label
            shown.button(key="theme").click().run()
            assert not shown.exception
            assert started() == theme == config.get_option("theme.base")
    finally:
        for name, value in before.items():
            config.set_option(name, value)


@pytest.mark.parametrize("text", ["", "{broken", "[]", '{"theme": "pink"}', '{"theme": []}'])
def test_a_damaged_choice_means_dark(tmp_path, monkeypatch, text):
    monkeypatch.chdir(tmp_path)
    look.CHOICE.parent.mkdir()
    look.CHOICE.write_text(text)
    assert look.chosen() == look.DARK


def old_news_page(blocked):
    from datetime import timedelta

    from falcon.contracts import Decision
    from falcon.core.clock import now
    from falcon.dashboard import app
    from falcon.dashboard.read import Scan

    found = app.scan()
    why = "Blocked by stale_data (TRAP): World news was last looked up on 31 Dec at 15:39."
    signals = tuple(
        s.model_copy(
            update={"decision": Decision.NO_TRADE, "reasons": (why if blocked else "Low score.",)}
        )
        for s in found.signals
    )
    found = Scan(now() - timedelta(minutes=1), signals, 0)
    app.banner(found)
    app.overview(found)


@pytest.mark.parametrize("blocked", [True, False])
def test_a_scan_with_old_news_is_not_shown_as_a_normal_result(
    testing, stored, monkeypatch, blocked
):
    monkeypatch.setenv(launcher.DATABASE, stored)
    shown = testing.from_function(old_news_page, args=(blocked,), default_timeout=30).run()
    assert not shown.exception
    assert any("news was too old" in x.value for x in shown.warning) is blocked
    assert any("normal result" in x.value for x in shown.info) is not blocked
