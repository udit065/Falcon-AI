from datetime import date, datetime, timedelta

import pytest
from institutional_helpers import CASH, EVENING, STOCK_FUTURES, TODAY, holdings, row

from falcon.core.clock import IST
from falcon.institutional import sources
from falcon.institutional.sources import DEAL, DII, FII, INSIDER, PLEDGE, FileProblem

HEAD = "date,symbol,deal,party,party_type,side,quantity,price,source\n"
FIRST, LAST = date(2026, 12, 1), date(2026, 12, 23)


@pytest.fixture
def bad():
    seen = []
    return seen, lambda subject, row: seen.append(subject)


def test_amounts_in_rupees_and_in_crore_come_out_the_same(bad):
    rupees = sources.flows(FII, {CASH: [row(TODAY, 12e10, 10e10)]}, EVENING, bad[1])
    crore = sources.flows(FII, {CASH: [row(TODAY, 12_000.0, 10_000.0)]}, EVENING, bad[1])
    assert rupees[0].payload == crore[0].payload
    assert crore[0].payload["buy_crore"] == 12_000 and crore[0].payload["date"] == "2026-12-24"
    assert not bad[0]


def test_the_documented_samples_are_read(bad):
    """The two examples on Upstox's pages, which use different units."""
    futures = row(TODAY, 23109.75, 24642.52, total_long_contracts=4021980,
                  total_short_contracts=3223174) | {"time_stamp": 1777487400000}  # fmt: skip
    found = sources.flows(FII, {STOCK_FUTURES: [futures]}, EVENING, bad[1])[0]
    assert found.payload == {
        "segment": STOCK_FUTURES, "date": "2026-04-30", "buy_crore": 23109.75,
        "sell_crore": 24642.52, "long": 4021980, "short": 3223174,
    }  # fmt: skip
    cash = row(TODAY, 8523456789.0, 7234567890.5) | {"time_stamp": 1746633600000}
    found = sources.flows(DII, {CASH: [cash]}, EVENING, bad[1])[0]
    assert found.payload["date"] == "2025-05-07" and found.payload["buy_crore"] == 852.35
    assert found.disclosed and found.symbol is None


@pytest.mark.parametrize(
    "broken",
    [
        row(TODAY, 0, 0),
        row(TODAY, -5, 10),
        row(TODAY, float("nan"), 10),
        row(TODAY + timedelta(days=1)),
        {"time_stamp": None},
        {},
        "text",
    ],
)
def test_a_broken_day_is_dropped_and_logged(bad, broken):
    found = sources.flows(FII, {CASH: [broken, row(TODAY)]}, EVENING, bad[1])
    assert len(found) == 1 and len(bad[0]) == 1


def test_futures_without_positions_and_unknown_segments_are_dropped(bad):
    data = {STOCK_FUTURES: [row(TODAY)], "NSE_FO|OTHER": [row(TODAY)]}
    assert sources.flows(FII, data, EVENING, bad[1]) == [] and len(bad[0]) == 2
    assert sources.flows(FII, None, EVENING, bad[1]) == []


def test_shareholding_gives_one_item_a_quarter(bad):
    answer = [
        *holdings(), {"category": "aliens", "history": []},
        {"category": "fii", "history": [{"period": "Q1", "value": 3}]},
        {"category": "fii", "history": [{"period": "Dec 2025", "value": 120}]},
    ]  # fmt: skip
    found = sources.shareholding("TESTCO", answer, EVENING, bad[1])
    assert [i.key for i in found] == ["2026-03", "2026-06", "2026-09"]
    assert found[-1].payload["fii"] == 20 and len(bad[0]) == 3


def read(tmp_path, text, kind=DEAL, last=LAST):
    path = tmp_path / "file.csv"
    path.write_text(text, encoding="utf-8")
    return sources.read_file(path, kind, FIRST, last, EVENING)


def test_lines_of_one_party_are_added_up_and_repeated_lines_are_not(tmp_path):
    line = "2026-12-22,testco,block,Big  Fund,mutual_fund,buy,{},{},licensed vendor\n"
    text = HEAD + line.format(100, 10) + line.format(100, 10) + line.format(300, 20)
    (item,) = read(tmp_path, text)["TESTCO"]
    assert item.payload["quantity"] == 400 and item.payload["price"] == 17.5
    assert item.payload["party"] == "BIG FUND" and item.provenance.source == "licensed vendor"
    assert item.disclosed and item.provenance.data_ts == EVENING


@pytest.mark.parametrize(
    "line",
    [
        "2026-12-24,TESTCO,bulk,A,fii,BUY,1,1,v",  # after the period
        "2026-12-22,TESTCO,bulk,A,fii,HOLD,1,1,v",
        "2026-12-22,TESTCO,swap,A,fii,BUY,1,1,v",
        "2026-12-22,TESTCO,bulk,A,whale,BUY,1,1,v",
        "2026-12-22,TESTCO,bulk,A,fii,BUY,0,1,v",
        "2026-12-22,TESTCO,bulk,A,fii,BUY,1,1,",  # no source
        "2026-12-22,,bulk,A,fii,BUY,1,1,v",
        "22/12/2026,TESTCO,bulk,A,fii,BUY,1,1,v",
        "2026-12-22,TESTCO,bulk",
    ],
)
def test_one_bad_line_refuses_the_whole_file(tmp_path, line):
    with pytest.raises(FileProblem, match="line 3"):
        read(tmp_path, HEAD + "2026-12-22,TESTCO,bulk,A,fii,BUY,1,1,v\n" + line + "\n")


def test_files_with_other_columns_or_a_future_period_are_refused(tmp_path):
    with pytest.raises(FileProblem, match="party_type"):
        read(tmp_path, HEAD.replace("party_type,", ""))
    with pytest.raises(FileProblem, match="future"):
        read(tmp_path, HEAD, last=TODAY + timedelta(days=1))


def test_the_publication_time_is_kept_when_the_file_has_it(tmp_path):
    head = "date,symbol,pledged_pct,source,published\n"
    line = "2026-12-22,TESTCO,12.5,v,{}\n"
    (item,) = read(tmp_path, head + line.format("2026-12-22T19:30"), PLEDGE)["TESTCO"]
    assert item.provenance.data_ts == datetime(2026, 12, 22, 19, 30, tzinfo=IST)
    for wrong in ("2026-12-21T19:30", "2026-12-25T10:00"):
        with pytest.raises(FileProblem, match="published"):
            read(tmp_path, head + line.format(wrong), PLEDGE)
    with pytest.raises(FileProblem, match="two different"):
        read(tmp_path, head + line.format("") + "2026-12-22,TESTCO,13,v,\n", PLEDGE)


def test_insider_trades_need_no_deal_type(tmp_path):
    text = HEAD.replace("deal,", "") + "2026-12-22,TESTCO,A Promoter,promoter,SELL,10,5,v\n"
    assert read(tmp_path, text, INSIDER)["TESTCO"][0].kind == INSIDER
