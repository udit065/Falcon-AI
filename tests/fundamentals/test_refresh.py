from datetime import date, timedelta

import httpx
import pytest
from results_helpers import LABELS, STOCK, Site, ist, quarterly

from falcon.core.db import create_all, make_engine, session_factory
from falcon.data.config import DataConfig
from falcon.data.external import ExternalStore
from falcon.data.market import DbMarketData
from falcon.data.quality import QualityLog
from falcon.data.upstox import UpstoxClient
from falcon.fundamentals import reports, upstox
from falcon.fundamentals.config import load

CFG = load()
DAY = timedelta(days=1)
START = ist(date(2027, 1, 12), 8)


def earlier(profit):
    """What Upstox shows before the results of December 2026."""
    return quarterly([1000, 990, 980, 900], [profit, 99, 98, 90], LABELS[1:])


class Box:
    def __init__(self):
        self.now, self.site, self.bad = START, Site(), []
        engine = make_engine("sqlite://")
        create_all(engine)
        config, log = DataConfig(), QualityLog(session_factory(engine))
        self.store = ExternalStore(engine, config, log, lambda: self.now)
        self.data = DbMarketData(engine, config)
        self.client = UpstoxClient(
            config, log, token="x", transport=httpx.MockTransport(self.site),
            clock=lambda: self.now,
        )  # fmt: skip

    def refresh(self):
        self.site.paths.clear()
        return upstox.refresh(
            STOCK, self.client, self.store, self.data, self.now, 30 * DAY,
            lambda end: reports.late(end, None, self.now.date(), CFG), self.bad.append,
        )  # fmt: skip

    def books(self, at=None):
        return reports.read(self.data, "TESTCO", at or self.now)


@pytest.fixture
def box():
    b = Box()
    b.site.quarters["consolidated"] = earlier(100)
    return b


def test_a_new_quarter_is_found_and_the_old_one_kept(box):
    assert box.refresh() == []  # Nothing is "new" the first time.
    assert len(box.site.paths) == 5
    books = box.books()
    assert books.latest.end == date(2026, 9, 30) and books.year_ago is None
    assert books.years[-1].figures["eps_basic"] == 42
    assert books.years[-1].figures["cash_from_operations"] == 500
    assert books.ratios == {"P/E": {"company": 20.15, "sector": None}}

    box.now += DAY
    assert box.refresh() == [] and box.site.paths == ["income-statement"]

    # Upstox shows four quarters only, so December 2025 is gone there but still stored here.
    box.now += DAY
    box.site.quarters["consolidated"] = quarterly([1200, 1000, 990, 980], [130, 100, 99, 98])
    assert box.refresh() == [date(2026, 12, 31)]
    books = box.books()
    assert books.latest.not_before == START + DAY and books.latest.first_seen == START + 2 * DAY
    assert books.year_ago.figures["net_profit"] == 90
    assert box.books(START + DAY).latest.end == date(2026, 9, 30)


def test_a_correction_is_not_a_new_result(box):
    box.refresh()
    box.now += DAY
    box.site.quarters["consolidated"] = earlier(105)
    assert box.refresh() == []
    latest = box.books().latest
    assert latest.figures["net_profit"] == 105
    assert latest.first_seen == START and latest.not_before is None


def test_a_company_without_subsidiaries(box):
    box.site.quarters = {"standalone": box.site.quarters["consolidated"]}
    box.refresh()
    assert box.books().latest.basis == "standalone"
    box.now += DAY
    box.refresh()
    assert box.site.paths == ["income-statement"]


OLD = ("Mar 2015", "Dec 2014", "Sep 2014", "Jun 2014")


def test_the_newer_basis_wins_when_the_other_one_ended_years_ago(box):
    # Stored before this was handled: only the consolidated quarters that end in 2015.
    box.site.quarters = {"consolidated": quarterly([50, 49, 48, 47], [5, 5, 5, 5], OLD)}
    box.refresh()
    assert box.books().latest.end == date(2015, 3, 31)

    box.now += DAY
    box.site.quarters["standalone"] = earlier(100)
    box.refresh()
    books = box.books()
    assert (books.latest.end, books.latest.basis) == (date(2026, 9, 30), "standalone")
    assert books.years and {r.basis for r in books.years} == {"standalone"}
    # They were out long before, so nobody may take them for results of today.
    assert books.latest.not_before is None

    box.now += DAY
    assert box.refresh() == [] and box.site.paths == ["income-statement"]

    box.now += DAY
    box.site.quarters["standalone"] = quarterly([1200, 1000, 990, 980], [130, 100, 99, 98])
    assert box.refresh() == [date(2026, 12, 31)]
    assert box.books().latest.not_before == box.now - DAY
    assert box.books().year_ago.figures["net_profit"] == 90


def test_consolidated_is_used_again_when_it_catches_up(box):
    box.site.quarters = {
        "consolidated": quarterly([50, 49, 48, 47], [5, 5, 5, 5], OLD), "standalone": earlier(100),
    }  # fmt: skip
    box.refresh()
    assert box.books().latest.basis == "standalone"
    box.now += 31 * DAY
    box.site.quarters["consolidated"] = earlier(110)
    assert box.refresh() == []  # The same quarters on another basis are not news.
    books = box.books()
    assert books.latest.basis == books.years[-1].basis == "consolidated"
    assert books.latest.first_seen == START


def test_results_that_upstox_shows_late_are_not_fresh(box):
    late = quarterly([900, 890, 880, 870], [90, 89, 88, 87], OLD)
    box.site.quarters = {"consolidated": late, "standalone": late}
    box.refresh()
    box.now += DAY
    box.refresh()
    assert box.site.paths == ["income-statement"] * 2
    box.now += DAY
    box.site.quarters["consolidated"] = earlier(100)
    box.refresh()
    assert box.books().latest.end == date(2026, 9, 30)
    assert box.books().latest.not_before is None


def test_gaps_are_never_zero(box):
    answer = box.site.quarters["consolidated"]
    answer["income_statement"][2]["history"][0]["value"] = None
    answer["income_statement"][0]["history"][1]["period"] = "soon"
    box.refresh()
    assert "net_profit" not in box.books().latest.figures and box.books().latest.margin is None
    assert box.bad == ["revenue soon", "net_profit Sep 2026"]


def test_no_results_is_an_answer(box):
    box.site.quarters = {}
    box.refresh()
    assert box.books().latest is None and box.books().checked == START
    assert box.data.external_checked("financials", "TESTCO", box.now) is None


def test_numbers_and_periods():
    assert upstox.number("1,234.5") == 1234.5 and upstox.number("8.94%") == 8.94
    assert [upstox.number(x) for x in ("-", "", None, True, "nan", "inf")] == [None] * 6
    assert upstox.period_end("Feb 2028") == date(2028, 2, 29)
    assert upstox.period_end("FY26") is None
