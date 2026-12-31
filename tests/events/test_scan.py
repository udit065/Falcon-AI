"""Both engines inside a whole scan, over the real database and the real Upstox client."""

from datetime import date, timedelta

import httpx
import pytest
from results_helpers import LABELS, STOCK, Jump, Site, ist, quarterly

from falcon.contracts import DataStatus, TrapKind, TrapState
from falcon.core.db import create_all, make_engine, session_factory
from falcon.core.registry import engines
from falcon.data.config import DataConfig
from falcon.data.external import ExternalStore
from falcon.data.market import DbMarketData
from falcon.data.quality import QualityLog
from falcon.data.upstox import UpstoxClient
from falcon.decision import DecisionEngine
from falcon.events import upstox as actions
from falcon.fundamentals import upstox as results
from falcon.pipeline import scan as scan_module
from falcon.pipeline.config import load
from falcon.pipeline.scan import Scanner
from falcon.pipeline.store import ScanStore
from falcon.strikes import SELECTOR
from falcon.testing import FakeMarket
from falcon.traps import DETECTOR

FIRST = ist(date(2027, 1, 12), 8)
NOW = ist(date(2027, 1, 14), 11)


class Mixed(Jump):
    """Made-up prices, with the external items from the database."""

    def use(self, stored):
        self.external, self.external_checked = stored.external, stored.external_checked
        return self


@pytest.fixture
def box():
    engine = make_engine("sqlite://")
    create_all(engine)
    config, clock, site = DataConfig(), [FIRST], Site()
    log = QualityLog(session_factory(engine))
    store = ExternalStore(engine, config, log, lambda: clock[0])
    stored = DbMarketData(engine, config)
    client = UpstoxClient(config, log, token="x", transport=httpx.MockTransport(site))
    days = timedelta(days=30)

    def refresh(at):
        clock[0] = at
        results.refresh(STOCK, client, store, stored, at, days, lambda end: False, pytest.fail)
        actions.refresh(STOCK, client, store, stored, at, pytest.fail)

    def scan(market):
        traps = []

        class Watch:
            def check(self, *a, **k):
                traps.append(DETECTOR.check(*a, **k))
                return traps[-1]

        decider = DecisionEngine(SELECTOR, Watch())
        scanner = Scanner(market, market, engines(), decider, ScanStore(engine), load())
        found = scanner.run(NOW)
        assert not found.failed_stocks
        return found, traps, decider

    return site, refresh, scan, stored


def test_results_and_events_reach_the_signal(box):
    site, refresh, scan, stored = box
    site.quarters["consolidated"] = quarterly([1000, 990, 980, 900], [100, 99, 98, 90], LABELS[1:])
    site.actions = [
        {"name": "Split", "expiry_date": "15 Jan 2027", "amount": None, "ratio": "1:5",
         "event_details": [{"name": "Announcement date", "value": "05 Jan 2027"}]}
    ]  # fmt: skip
    refresh(FIRST)
    site.quarters["consolidated"] = quarterly([1200, 1000, 990, 980], [130, 100, 99, 98])
    refresh(FIRST + timedelta(days=1))
    market = Mixed(date(2027, 1, 13), 0.05).use(stored)
    found, _, _ = scan(market)
    assert not found.failed_engines
    evidence = {e.engine: e for e in found.rows[0].signal.evidence}
    assert evidence["fundamentals"].bias == "BULLISH"
    assert evidence["events"].status is DataStatus.UNKNOWN  # Nobody looked for news.
    assert evidence["events"].metrics["upcoming"][0]["type"] == "split"
    report = DETECTOR.check(
        STOCK, "CE", NOW, market, events=scan_module.calendar(STOCK, NOW, market)
    )
    (risk,) = (f for f in report.findings if f.kind is TrapKind.EVENT_RISK)
    assert risk.state is TrapState.TRAP and risk.blocks


def test_the_scan_hands_the_calendar_to_the_decision(box, monkeypatch):
    *_, scan, _ = box
    seen = []
    real = DecisionEngine.decide
    monkeypatch.setattr(
        DecisionEngine, "decide",
        lambda self, *a, **k: (seen.append(k["events"]), real(self, *a, **k))[1],
    )  # fmt: skip
    fake = FakeMarket(end=date(2027, 1, 14))
    assert not scan(fake)[0].failed_engines
    monkeypatch.setattr(scan_module, "calendar", lambda *a: ["an event"])
    scan(fake)

    def broken(*a):
        raise RuntimeError("broken")

    monkeypatch.setattr(scan_module, "calendar", broken)
    assert scan(fake)[0].failed_engines == {"calendar": 1}
    assert seen == [None, ["an event"], None]
