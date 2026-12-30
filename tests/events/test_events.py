from datetime import date, timedelta

import pytest
import yaml
from results_helpers import STOCK, ist, item, market, quarter

from falcon.contracts import Bias, DataStatus
from falcon.core.config import CONFIG_DIR
from falcon.events import ENGINE, calendar
from falcon.events.config import load
from falcon.events.kinds import EventType, classify
from falcon.events.upstox import parse, refresh

NOW = ist(date(2027, 1, 14), 11)
TODAY = ist(date(2027, 1, 14), 8)
TOLD = ist(date(2027, 1, 12), 18)
LOOKED = {(k, "TESTCO"): TODAY for k in ("news", "corporate_action", "results")}
REPORTED = quarter(date(2026, 12, 31), 1000, 100, TOLD, TOLD)
WAITING = quarter(date(2026, 9, 30), 1000, 100, TOLD)


def news(heading, at=TOLD, shared=1, key=None):
    payload = {"heading": heading, "summary": "", "shared_with": shared}
    return item("news", key or heading, payload, at)


def told(kind, on=None, sign=0, verified=True, at=TOLD):
    payload = {"type": kind, "date": on, "text": f"a {kind}", "sign": sign, "verified": verified}
    return item("announcement", f"{kind}|{on}", payload, at)


def action(name="Dividend", on="14 Jan 2027", amount=50.0, announced="02 Jan 2027", **details):
    rows = [{"name": "Announcement date", "value": announced}] if announced else []
    rows += [{"name": k.replace("_", " "), "value": v} for k, v in details.items()]
    return {
        "name": name, "expiry_date": on, "amount": amount, "ratio": None, "event_details": rows,
    }  # fmt: skip


def judge(*items, jump=0.05, now=NOW, checked=LOOKED, **more):
    data = market(jump, items=[REPORTED, *items], checked=checked, **more)
    (found,) = ENGINE.evaluate(STOCK, now, data, data)
    return found


@pytest.mark.parametrize(
    ("heading", "expected"),
    [
        ("Testco bags Rs 5,000 crore order from NTPC", (EventType.ORDER_WIN, 1)),
        ("Testco wins contract worth Rs 200 crore", (EventType.ORDER_WIN, 1)),
        ("Testco's Rs 900 crore order cancelled by railways", (EventType.ORDER_CANCELLATION, -1)),
        ("Testco loses Rs 900 crore contract", (EventType.ORDER_CANCELLATION, -1)),
        ("SEBI bars Testco executives", (EventType.REGULATORY, -1)),
        ("Testco gets USFDA warning letter", (EventType.REGULATORY, -1)),
        ("Testco receives USFDA approval for a generic", (EventType.REGULATORY, 1)),
        ("Testco promoters sell 2% stake", (EventType.PROMOTER_CHANGE, -1)),
        ("Testco promoter raises stake to 52%", (EventType.PROMOTER_CHANGE, 1)),
        ("Testco board clears demerger of its retail arm", (EventType.DEMERGER, 0)),
        ("Testco completes acquisition of Sampleco", (EventType.ACQUISITION, 0)),
        ("NCLT admits plea on Testco", (EventType.LEGAL, 0)),
        ("Testco may bag Rs 5,000 crore order", None),
        ("Testco denies SEBI penalty", None),
        ("Will Testco win the order?", None),
        ("USFDA inspection of Testco ends with zero observations", None),
        ("Testco shares rise 3% in a firm market", None),
    ],
)
def test_headlines(heading, expected):
    assert classify(heading) == expected


def test_an_order_that_the_price_confirms():
    headline = judge(news("Testco bags big order"))
    typed = judge(told("order_win", sign=1))
    assert headline.bias is typed.bias is Bias.BULLISH
    assert 0 < headline.strength < typed.strength
    assert "unverified" in headline.reasons[0] and "disclosed" in typed.reasons[0]
    assert judge(news("SEBI bars Testco executives"), jump=-0.05).bias is Bias.BEARISH


def test_no_direction_without_the_price():
    for jump in (0.0, -0.05):
        found = judge(news("Testco bags big order"), jump=jump)
        assert (found.status, found.bias) == (DataStatus.VALID, Bias.NEUTRAL)


def test_many_articles_count_once_and_round_ups_not():
    one = judge(news("Testco bags big order"))
    many = judge(*(news("Testco bags big order", key=str(n)) for n in range(5)))
    assert one.strength == many.strength
    found = judge(news("Testco bags big order", shared=8))
    assert found.bias is Bias.NEUTRAL and "No company event" in found.reasons[0]


def test_contradicting_events_and_age():
    # A sale by the promoters that the price did not punish does not count against the order.
    both = judge(news("Testco bags big order"), news("Testco promoters sell 2% stake"))
    assert both.bias is Bias.BULLISH
    old = judge(news("Testco bags big order", at=TOLD - timedelta(days=9)))
    assert old.bias is Bias.NEUTRAL


def test_nothing_found_differs_from_nobody_looked():
    assert judge().bias is Bias.NEUTRAL
    unseen = judge(checked={})
    assert unseen.status is DataStatus.UNKNOWN and unseen.strength is None
    stale = judge(checked=LOOKED | {("news", "TESTCO"): NOW - timedelta(days=2)})
    assert stale.status is DataStatus.STALE
    blind = judge(news("Testco bags big order"), missing=frozenset({"candles"}))
    assert blind.status is DataStatus.UNKNOWN
    late = judge(news("Testco bags big order", at=NOW - timedelta(minutes=1)))
    assert late.status is DataStatus.UNKNOWN and "not traded since" in late.warnings[-1]


def test_a_coming_event_only_lowers_the_strength():
    alone = judge(news("Testco bags big order"))
    split = judge(news("Testco bags big order"), told("split", "2027-01-20"))
    assert split.strength == pytest.approx(alone.strength / 2)
    assert "Coming up" in split.warnings[0]
    only = judge(told("results", "2027-01-20"))
    assert only.bias is Bias.NEUTRAL


def plan(*items, checked=LOOKED, now=NOW):
    return calendar(STOCK, now, market(items=items, checked=checked))


def test_the_calendar_is_empty_only_when_nothing_can_be_missing():
    assert plan(REPORTED) == ()
    assert plan(WAITING) is None  # December results can come any day.
    assert plan(REPORTED, checked={}) is None
    assert plan() is None
    old = {k: TODAY - timedelta(days=9) for k in LOOKED}
    assert plan(REPORTED, checked=old) is None


def test_a_known_event_counts_even_when_others_may_be_missing():
    (found,) = plan(WAITING, told("results", "2027-01-15"))
    assert (found.name, found.on, found.symbol) == ("results", date(2027, 1, 15), "TESTCO")
    (found,) = plan(told("board_meeting", "2027-01-14"), checked={})
    assert found.name == "board meeting"
    # The date of the results is known and further away, so the next days are free.
    assert plan(WAITING, told("results", "2027-01-28")) == ()
    assert plan(REPORTED, told("order_win", "2027-01-14", 1)) == ()


def test_small_dividends_are_no_event_risk():
    small, big = (parse("TESTCO", [action(amount=a)], TOLD, print) for a in (2.0, 60.0))
    assert plan(REPORTED, *small) == () and len(plan(REPORTED, *big)) == 1
    assert len(plan(REPORTED, *parse("TESTCO", [action(amount=None)], TOLD, print))) == 1


def test_corporate_actions_from_upstox():
    bad = []
    rows = [
        action(Dividend_type="Final", Details="Rs 50 final"),
        action(Dividend_type="Special", amount=10.0),
        action("Bonus", "20 Feb 2027", None, None),
        action("Buyback", "21 Feb 2027", None),
        action("Split", None, None),
    ]
    found = parse("TESTCO", rows, TOLD, bad.append)
    assert [i.payload["type"] for i in found] == ["dividend", "dividend", "bonus", "other"]
    assert bad == ["Split None"] and len({i.key for i in found}) == 4
    assert found[0].provenance.data_ts == ist(date(2027, 1, 2), 23, 59)
    assert found[2].provenance.data_ts == TOLD
    today = parse("TESTCO", [action(announced="12 Jan 2027")], TOLD, bad.append)
    assert today[0].provenance.data_ts == TOLD


class Recorder:
    def __init__(self, answer):
        self.answer, self.saved, self.gone = answer, None, []

    def get(self, path, params=None):
        assert path == "/v2/fundamentals/TESTCO/corporate-actions"
        return self.answer

    def save(self, kind, symbol, items):
        self.saved = items

    def withdraw(self, kind, symbol, keys):
        self.gone = keys
        return len(keys)


def test_an_event_that_is_called_off():
    rows = [
        action(on="20 Jan 2027"), action("Bonus", "22 Jan 2027"), action("Split", "04 Jan 2027"),
    ]  # fmt: skip
    data = market(items=parse("TESTCO", rows, TOLD, print))
    fake = Recorder(rows[:1])
    assert refresh(STOCK, fake, fake, data, NOW, print) == 1 and "Bonus" in fake.gone[0]
    # The same event on another day is moved, not cancelled.
    moved = Recorder([action(on="21 Jan 2027"), rows[1]])
    assert refresh(STOCK, moved, moved, data, NOW, print) == 0
    empty = Recorder([])
    assert refresh(STOCK, empty, empty, data, NOW, print) == 0 and empty.saved == []


def test_the_settings_agree_with_the_trap_check():
    traps = yaml.safe_load((CONFIG_DIR / "traps.yaml").read_text())
    assert load().risk_days == traps["event_days"]
    assert all(load().weights.get(kind) for kind in ("order_win", "regulatory", "legal"))
