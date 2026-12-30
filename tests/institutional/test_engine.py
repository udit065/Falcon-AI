import json
from datetime import date, timedelta

import pytest
from institutional_helpers import (
    CASH,
    EVENING,
    FAKE,
    STOCK,
    STOCK_FUTURES,
    TODAY,
    Desk,
    dii,
    fii,
    holdings,
    row,
)
from sqlalchemy import select

from falcon.contracts import Bias, DataStatus, EvidenceEngine
from falcon.core.db import ExternalEvent, session_factory
from falcon.core.registry import engines
from falcon.data.upstox import UpstoxAuthError
from falcon.institutional import ENGINE, sources
from falcon.institutional.config import InstitutionalConfig
from falcon.institutional.engine import InstitutionalEngine
from falcon.institutional.sources import DEAL, INSIDER, PLEDGE

HEAD = "date,symbol,deal,party,party_type,side,quantity,price,source\n"
FIRST = date(2026, 11, 20)


@pytest.fixture
def desk(tmp_path):
    made = Desk(tmp_path)
    yield made
    made.client.close()
    made.engine.dispose()


def ask(desk, as_of=None, config=None):
    engine = InstitutionalEngine(config or InstitutionalConfig())
    (found,) = engine.evaluate(STOCK, as_of or desk.now, desk.data, FAKE)
    json.dumps(found.model_dump(mode="json"), allow_nan=False)
    return found


def bring(desk, tmp_path, text, kind=DEAL, first=FIRST, through=TODAY):
    path = tmp_path / "file.csv"
    path.write_text(text, encoding="utf-8")
    return desk.collector.import_file(path, kind, first, through, {"TESTCO"})


def deal(day, side="BUY", quantity=5_000_000, who="fii", party="A FUND", symbol="TESTCO"):
    return f"2026-12-{day},{symbol},block,{party},{who},{side},{quantity},1000,vendor\n"


def test_it_is_registered_with_the_config_file():
    assert engines()["institutional"] is ENGINE and isinstance(ENGINE, EvidenceEngine)
    assert ENGINE.config == InstitutionalConfig()  # The file and the defaults agree.


def test_nobody_looked_is_unknown(desk):
    found = ask(desk)
    assert found.status is DataStatus.UNKNOWN and found.strength is None
    # A made-up market cannot answer at all.
    assert ENGINE.evaluate(STOCK, FAKE.end, FAKE, FAKE)[0].status is DataStatus.UNKNOWN


def test_buying_everywhere_is_bullish_and_selling_is_bearish(desk):
    assert not desk.refresh().failed
    found = ask(desk)
    assert found.bias is Bias.BULLISH and found.strength > 0.5
    assert {p.source for p in found.provenance} == {
        "upstox-fii", "upstox-dii", "upstox-shareholding"
    }  # fmt: skip
    facts = found.metrics["disclosed"]
    assert facts["fii_cash"]["net_crore"] == 20_000 == facts["dii_cash"]["net_crore"]
    assert facts["fii_futures"]["change_points"] == 5
    assert facts["ownership"]["change_points"] == 1 and facts["radar"] == ["improving ownership"]
    assert any("Bulk and block deals: UNKNOWN" in w for w in found.warnings)

    desk.now += timedelta(days=8)  # A new week, so shareholding is asked for again.
    end = desk.now.date()
    desk.answers = {
        "fii": fii(10_000, 12_000, -1, end=end), "dii": dii(10_000, 12_000, end=end),
        "share-holdings": holdings((2.0, 1.0, 0.0)),
    }  # fmt: skip
    desk.refresh()
    found = ask(desk)
    assert found.bias is Bias.BEARISH and found.metrics["disclosed"]["radar"] == [
        "falling ownership"
    ]


def test_opposite_flows_cancel_out(desk):
    desk.answers |= {
        "fii": fii(10_000, 10_600, 0), "dii": dii(14_000, 10_000),
        "share-holdings": holdings((0, 0, 0)),
    }  # fmt: skip
    desk.refresh()
    assert ask(desk).bias is Bias.NEUTRAL


def test_a_missing_part_lowers_the_strength_and_is_named(desk):
    desk.refresh()
    whole = ask(desk).strength
    desk.answers = {"fii": {CASH: fii()[CASH]}, "dii": 500, "share-holdings": 500}
    with session_factory(desk.engine).begin() as session:
        for event in session.scalars(select(ExternalEvent)):
            session.delete(event)
    done = desk.refresh()
    assert set(done.failed) == {"dii_flow", "shareholding TESTCO"}
    found = ask(desk)
    assert found.status is DataStatus.VALID and 0 < found.strength < whole
    text = " ".join(found.warnings)
    assert "DII share trading: UNKNOWN" in text and "Shareholding: UNKNOWN" in text
    assert "only the whole market" in text


def test_old_flows_are_stale_but_a_holiday_is_allowed(desk):
    desk.refresh()  # Thursday evening.
    monday = EVENING + timedelta(days=4)
    assert ask(desk, monday).status is DataStatus.VALID
    assert ask(desk, monday + timedelta(days=1)).status is DataStatus.VALID
    late = ask(desk, monday + timedelta(days=2))
    assert late.status is DataStatus.STALE and "24 Dec 2026" in late.warnings[0]


def test_too_few_days_or_a_hole_is_unknown(desk):
    desk.answers["fii"] = fii(days=5)
    desk.refresh()
    assert "only 5 sessions" in ask(desk).warnings[0]


def test_a_hole_in_the_days_is_unknown(desk):
    answer = fii()
    del answer[CASH][2:6]
    desk.answers["fii"] = answer
    desk.refresh()
    assert "missing between" in ask(desk).warnings[0]


def test_nothing_from_after_as_of_is_used(desk):
    desk.refresh()
    before = ask(desk)
    assert ask(desk, EVENING - timedelta(minutes=5)).status is DataStatus.UNKNOWN
    desk.now += timedelta(days=1)
    desk.answers["fii"] = fii(1_000, 50_000, -1, end=desk.now.date())
    desk.refresh()
    assert ask(desk, EVENING) == before and ask(desk) != before


def test_refreshing_twice_adds_nothing_and_a_revision_is_a_new_version(desk):
    desk.refresh()
    assert desk.refresh().flow_days == 0
    assert sum("share-holdings" in str(r.url) for r in desk.asked) == 1
    desk.answers["fii"][CASH][0] = row(TODAY, 9_000, 10_000)
    assert desk.refresh().flow_days == 1
    assert ask(desk).metrics["disclosed"]["fii_cash"]["latest_net_crore"] == -1_000


def test_the_request_is_the_documented_one(desk):
    desk.refresh()
    asked = desk.asked[0].url
    assert asked.path == "/v2/market/fii" and asked.params["interval"] == "1D"
    assert set(asked.params["data_type"].split(",")) == set(sources.FII_SEGMENTS)
    assert desk.asked[2].url.path == "/v2/fundamentals/TESTCO/share-holdings"


def test_a_refused_token_stops_the_refresh(desk):
    desk.answers["fii"] = 401
    with pytest.raises(UpstoxAuthError):
        desk.refresh()


# Shareholding


@pytest.mark.parametrize(
    ("answer", "status", "why"),
    [
        (holdings((0, 1, 2), ("Dec 2025", "Mar 2026", "Jun 2026")), "STALE", "Jun 2026"),
        (holdings((0,), ("Sep 2026",)), "UNKNOWN", "only one quarter"),
        (holdings((0, 1), ("Mar 2026", "Sep 2026")), "UNKNOWN", "no quarter before"),
        (holdings()[:-1], "UNKNOWN", "lacks retail_and_other"),
        (holdings((0, 0, 11)), "CONFLICTING", "merger"),
        ([*holdings()[1:], {"category": "promoters", "history": [
            {"period": p, "value": 60} for p in ("Sep 2026", "Jun 2026")]}],
         "CONFLICTING", "adds up"),
    ],
)  # fmt: skip
def test_a_shareholding_that_cannot_be_compared_is_not_used(desk, answer, status, why):
    desk.answers["share-holdings"] = answer
    desk.refresh()
    part = ask(desk).metrics["disclosed"]["ownership"]
    assert part["status"] == status and why in part["why"]


# Deals, insider trades and pledges from the owner's files


def test_repeated_buying_by_institutions_counts(desk, tmp_path):
    desk.refresh()
    bare = ask(desk).strength
    assert bring(desk, tmp_path, HEAD + deal(21) + deal(22) + deal(23)) == (3, [])
    found = ask(desk)
    assert found.strength > bare and "vendor" in {p.source for p in found.provenance}
    facts = found.metrics["disclosed"]
    assert facts["deals"]["deals"] == 3 and facts["deals"]["net_crore"] == 1500
    assert "repeated disclosed buying" in facts["radar"]


def test_selling_counts_against_and_quick_trades_cancel(desk, tmp_path):
    desk.refresh()
    bare = ask(desk).strength
    bring(desk, tmp_path, HEAD + "".join(deal(d) + deal(d, "SELL") for d in (21, 22, 23)))
    found = ask(desk)
    assert found.strength == bare
    assert not any("repeated" in label for label in found.metrics["disclosed"]["radar"])
    # A corrected file: the buying is gone from it, so it no longer counts.
    bring(desk, tmp_path, HEAD + deal(21, "SELL") + deal(22, "SELL") + deal(23, "SELL"))
    found = ask(desk)
    assert found.strength < bare
    assert "repeated disclosed selling" in found.metrics["disclosed"]["radar"]


def test_unnamed_or_other_parties_are_shown_but_never_counted(desk, tmp_path):
    desk.refresh()
    bare = ask(desk).strength
    bring(desk, tmp_path, HEAD + deal(22, who="unknown") + deal(23, who="promoter"))
    found = ask(desk)
    assert found.strength == bare and any("2 deal(s)" in w for w in found.warnings)


def test_no_deals_differs_from_not_knowing(desk, tmp_path):
    desk.refresh()
    stored, unknown = bring(desk, tmp_path, HEAD + deal(22, symbol="OTHER"))
    assert (stored, unknown) == (0, ["OTHER"])
    found = ask(desk)
    assert any("No bulk or block deal" in r for r in found.reasons)
    assert not any("Bulk and block" in w for w in found.warnings)


def test_periods_join_up_and_a_short_one_is_said(desk, tmp_path):
    desk.refresh()
    bring(desk, tmp_path, HEAD, first=date(2026, 12, 14))
    assert any("known only since 14 Dec 2026" in w for w in ask(desk).warnings)
    bring(desk, tmp_path, HEAD, first=FIRST, through=date(2026, 12, 13))
    assert not any("known only since" in w for w in ask(desk).warnings)


def test_an_old_file_is_stale(desk, tmp_path):
    desk.refresh()
    bring(desk, tmp_path, HEAD, through=date(2026, 12, 10))
    assert ask(desk).metrics["disclosed"]["deals"]["status"] == "STALE"


def test_insider_trades_and_pledges_are_shown_without_changing_the_score(desk, tmp_path):
    desk.refresh()
    bare = ask(desk)
    head = HEAD.replace("deal,", "")
    bring(desk, tmp_path, head + "2026-12-22,TESTCO,BOSS,promoter,SELL,100000,1000,v\n", INSIDER)
    pledged = "date,symbol,pledged_pct,source\n2026-12-01,TESTCO,5,v\n2026-12-22,TESTCO,9,v\n"
    bring(desk, tmp_path, pledged, PLEDGE)
    found = ask(desk)
    assert (found.bias, found.strength) == (bare.bias, bare.strength)
    assert found.metrics["disclosed"]["insider_trades"]["net_crore"] == -10
    assert found.metrics["disclosed"]["pledge"]["change_points"] == 4
    assert any("pledged more" in w for w in found.warnings)


# Disclosed and inferred stay apart


def test_inferred_activity_is_stored_and_shown_apart(desk):
    desk.refresh()
    with session_factory(desk.engine)() as session:
        kinds = {
            (e.kind, e.disclosed) for e in session.scalars(select(ExternalEvent))
            if not e.kind.startswith("lookup:")
        }  # fmt: skip
    assert kinds == {
        ("fii_flow", True), ("dii_flow", True), ("shareholding", True),
        ("inferred_activity", False),
    }  # fmt: skip
    found = ask(desk)
    assert found.metrics["inferred"]["label"] in ("accumulation", "distribution", "no clear sign")
    assert "inferred" not in found.metrics["disclosed"]
    assert not any("money flow" in r for r in found.reasons)
    assert "falcon-inferred" not in {p.source for p in found.provenance}


@pytest.mark.parametrize("label", ["accumulation", "distribution"])
def test_an_inference_never_moves_the_score(desk, label):
    desk.refresh()
    bare = ask(desk)
    payload = {"label": label, "money_flow": 0.9, "sessions": 20, "through": "2026-12-24"}
    desk.now += timedelta(minutes=5)
    desk.store.save(sources.INFERRED, "TESTCO", [sources.inferred("TESTCO", payload, desk.now)])
    found = ask(desk)
    assert found.metrics["inferred"]["label"] == label
    assert (found.bias, found.strength, found.reasons) == (bare.bias, bare.strength, bare.reasons)


def test_an_item_marked_as_not_disclosed_is_ignored_as_a_fact(desk):
    desk.refresh()
    bare = ask(desk)
    fake = desk.db.external("shareholding", "TESTCO", desk.now)[-1]
    payload = fake.payload | {"fii": 28.0, "retail_and_other": 2.0}
    desk.store.save(
        "shareholding", "TESTCO",
        [fake.model_copy(update={"disclosed": False, "payload": payload})],
    )  # fmt: skip
    found = ask(desk)
    assert found.metrics["disclosed"]["ownership"] != bare.metrics["disclosed"]["ownership"]
    assert found.metrics["disclosed"]["ownership"]["status"] == "STALE"  # Only June is left.


def test_inferred_activity_goes_stale(desk):
    desk.refresh()
    desk.now += timedelta(days=6)
    desk.answers["fii"] = fii(end=desk.now.date())
    desk.data.candles = lambda *a: ()
    desk.refresh()
    assert ask(desk).metrics["inferred"]["status"] == "STALE"


def test_futures_positions_need_the_whole_period(desk):
    answer = fii()
    answer[STOCK_FUTURES] = answer[STOCK_FUTURES][:4]
    desk.answers["fii"] = answer
    desk.refresh()
    assert ask(desk).metrics["disclosed"]["fii_futures"]["status"] == "UNKNOWN"
