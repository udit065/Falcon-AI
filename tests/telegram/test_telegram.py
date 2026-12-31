import json
import logging
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

from falcon.contracts import (
    Bias,
    Component,
    Contract,
    DataStatus,
    Decision,
    Evidence,
    Probability,
    Provenance,
    Signal,
    TradePlan,
)
from falcon.core.clock import IST
from falcon.core.db import create_all, make_engine
from falcon.dashboard.read import Reader
from falcon.pipeline.store import ScanStore, signal_id
from falcon.telegram.__main__ import main
from falcon.telegram.alerts import Alerts, Sent, follow
from falcon.telegram.client import Telegram, TelegramError
from falcon.telegram.config import TelegramConfig, load
from falcon.telegram.message import MAX_LENGTH, fitted, watch_list

TOKEN = "123456:SECRET-token"
NOON = datetime(2026, 12, 28, 12, 0, tzinfo=IST)


def signal(symbol="AAA", decision=Decision.BUY_CE, at=NOON, source="upstox", **changes):
    contract = Contract(
        instrument_key=f"NSE_FO|{symbol}", symbol=symbol, kind="CE", expiry=date(2027, 1, 25),
        strike=1200, lot_size=500, tick_size=0.05, trading_symbol=f"{symbol} 1200 CE",
    )  # fmt: skip
    values = dict(
        id=signal_id(symbol, at), symbol=symbol, decision=decision, as_of=at,
        expires_at=at + timedelta(minutes=15), score=72, coverage=85, data_quality=1,
        plan=TradePlan(
            contract=contract, entry=10, entry_low=9.9, entry_high=10.1, stop_loss=7, target1=13,
            target2=16, target3=20, risk_reward=2, expected_holding="up to 3 days",
        ),
        evidence=(
            Evidence(
                component=Component.SMC, engine="smc", symbol=symbol, as_of=at,
                status=DataStatus.VALID, bias=Bias.BULLISH, strength=0.5, reasons=("x",),
                provenance=(Provenance(source=source, data_ts=at, received_ts=at),),
            ),
        ),
        reasons=("BULLISH evidence", "price_momentum: RSI <60 & rising"),
        risk_warnings=("Little room",), invalidation=("The stock falls below 1100.",),
    )  # fmt: skip
    return Signal(**{**values, **changes})


class Chat:
    """Stands in for Telegram and keeps what it was asked."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        answer = self.answers.pop(0) if self.answers else (200, {"ok": True, "result": {}})
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer[0], json=answer[1])

    @property
    def texts(self):
        return [json.loads(r.content)["text"] for r in self.requests]


@pytest.fixture
def db(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'x.sqlite'}")
    create_all(engine)
    yield engine
    engine.dispose()


def alerts(db, tmp_path, chat, at=NOON, **config):
    return Alerts(
        Reader(db), Telegram(TOKEN, "42", httpx.MockTransport(chat)),
        Sent(tmp_path / "sent.json"), TelegramConfig(**config), lambda: at,
    )  # fmt: skip


def test_an_alert_has_everything_the_document_lists():
    chance = Probability(
        target1=0.6, target2=0.4, stop_loss=0.3, expected_pnl_per_lot=100,
        expected_holding_days=2, calibrated=True, sample_size=300,
    )  # fmt: skip
    found = fitted(signal(probability=chance))
    for part in (
        "BUY CE: AAA", "1200 CE", "25 Jan 2027", "9.90 to 10.10", "Stop loss: <b>7.00",
        "13.00 / 16.00 / 20.00", "72 of 100", "target 1 60%", "stop 30%", "Little room",
        "falls below 1100", "Paper trade only", "12:15",
    ):  # fmt: skip
        assert part in found
    assert "RSI &lt;60 &amp; rising" in found  # Telegram refuses unescaped signs.


def test_an_untested_probability_is_never_shown_as_a_number():
    chance = Probability(
        target1=0.61, target2=0.4, stop_loss=0.3, expected_pnl_per_lot=100,
        expected_holding_days=2, calibrated=False, sample_size=0,
    )  # fmt: skip
    found = fitted(signal(probability=chance))
    assert "Probability: UNKNOWN" in found and "61%" not in found


def test_a_watch_says_that_it_is_not_a_buy():
    found = fitted(signal(decision=Decision.WATCH, reasons=("Good", "Not a BUY: no risk check.")))
    assert "not a buy signal" in found and "no risk check." in found


def test_a_long_alert_is_shortened_but_keeps_its_prices():
    lines = tuple("<&>" * 200 + str(i) for i in range(50))
    found = fitted(signal(reasons=lines, risk_warnings=lines, invalidation=lines), 15)
    assert len(found) <= MAX_LENGTH
    assert "Stop loss: <b>7.00" in found and "Paper trade only" in found


def test_an_alert_is_sent_once_also_after_a_restart(db, tmp_path):
    ScanStore(db).save(signal())
    chat = Chat()
    assert alerts(db, tmp_path, chat).send() == 1
    assert alerts(db, tmp_path, chat).send() == 0
    assert len(chat.requests) == 1
    assert json.loads(chat.requests[0].content)["chat_id"] == "42"


@pytest.mark.parametrize("minutes, sent", [(-1, 0), (0, 1), (14, 1), (15, 0)])
def test_only_valid_signals_are_sent(db, tmp_path, minutes, sent):
    ScanStore(db).save(signal())
    assert alerts(db, tmp_path, Chat(), NOON + timedelta(minutes=minutes)).send() == sent


def test_made_up_prices_are_never_sent(db, tmp_path):
    ScanStore(db).save(signal(source="synthetic"))
    chat = Chat()
    assert alerts(db, tmp_path, chat).send() == 0
    assert chat.requests == []


def test_watch_is_off_and_then_once_a_day(db, tmp_path):
    later = NOON + timedelta(minutes=5)
    for at in (NOON, later):
        ScanStore(db).save(signal(decision=Decision.WATCH, at=at))
    off = alerts(db, tmp_path, Chat(), later)
    assert [off.send(), off.send()] == [0, 0]
    on = alerts(db, tmp_path, Chat(), later, include_watch=True)
    assert [on.send(), on.send(), on.send()] == [0, 1, 0]
    again = alerts(db, tmp_path, Chat(), later, include_watch=True)
    assert [again.send(), again.send()] == [0, 0]


def test_the_setups_of_one_scan_are_one_message_after_the_scan(db, tmp_path):
    chat = Chat()
    run = alerts(db, tmp_path, chat, include_watch=True)
    ScanStore(db).save(signal("BUYME"))
    for symbol, score in (("LOW", 30), ("HIGH", 45)):
        assert run.send() == (symbol == "LOW")  # The BUY goes at once, the scan is still running.
        ScanStore(db).save(signal(symbol, Decision.WATCH, score=score))
    assert [run.send(), run.send(), run.send()] == [0, 1, 0]
    text = chat.texts[1]
    assert "BUY CE: BUYME" in chat.texts[0] and len(chat.texts) == 2
    assert text.index("HIGH") < text.index("LOW")
    for part in (
        "2 new setups (not buy signals)", "1200 CE, 25 Jan", "9.90 to 10.10", "stop 7.00",
        "13.00 / 16.00 / 20.00", "score 45", "UNKNOWN", "12:15", "Paper trade only",
    ):  # fmt: skip
        assert part in text


def test_a_long_watch_list_is_split_and_loses_nothing():
    signals = [signal(f"S{i:03}", Decision.WATCH, score=i % 50) for i in range(120)]
    parts = watch_list(signals)
    assert 1 < len(parts) < 6 and all(len(text) <= MAX_LENGTH for text, _ in parts)
    assert sorted(s.symbol for _, held in parts for s in held) == [s.symbol for s in signals]
    assert len(watch_list(signals[:25])) == 1


def test_after_the_close_an_alert_says_so_and_names_no_end():
    late = signal(decision=Decision.WATCH, at=NOON.replace(hour=16))
    for found in (fitted(late), watch_list([late, late])[0][0]):
        assert "The market is closed: these are closing prices" in found
        assert "valid until" not in found
    assert "closing prices" not in fitted(signal())


def test_a_scan_with_old_news_says_so_instead_of_staying_silent(db, tmp_path):
    old = "Blocked by stale_data (TRAP): News about AAA was last looked up on 31 Dec at 15:39."
    late = NOON.replace(hour=17, minute=50)
    for symbol, why in (("AAA", old), ("BBB", old), ("CCC", "The score is too low.")):
        ScanStore(db).save(signal(symbol, Decision.NO_TRADE, late, plan=None, reasons=(why,)))
    chat = Chat(httpx.ConnectError("no network"))
    run = alerts(db, tmp_path, chat, late, include_watch=True)
    assert run.send() == 0  # The scan may still be running.
    with pytest.raises(TelegramError):
        run.send()
    assert [run.send(), run.send()] == [1, 0]
    assert "news was too old" in chat.texts[-1] and "2 stocks were blocked" in chat.texts[-1]
    again = alerts(db, tmp_path, Chat(), late, include_watch=True)
    assert [again.send(), again.send()] == [0, 0]
    (tmp_path / "sent.json").unlink()
    tomorrow = alerts(db, tmp_path, Chat(), late + timedelta(hours=14))
    assert [tomorrow.send(), tomorrow.send()] == [0, 0]


def test_a_scan_blocked_for_other_reasons_sends_no_warning(db, tmp_path):
    results = "Blocked by stale_data (TRAP): Company results are old (newest: Jun 2025)."
    ScanStore(db).save(signal(decision=Decision.NO_TRADE, plan=None, reasons=(results,)))
    run = alerts(db, tmp_path, Chat(), include_watch=True)
    assert [run.send(), run.send(), run.send()] == [0, 0, 0]


def test_real_risks_come_before_gaps_in_the_data():
    gaps = (
        "price_momentum: 1h candles: 69 bars missing inside sessions",
        "The probability of reaching the targets is UNKNOWN.",
    )
    found = fitted(signal(risk_warnings=(*gaps, "Little room: resistance at 105")), 1)
    assert "Little room" in found and "69 bars" not in found


def test_a_failed_alert_stays_due(db, tmp_path):
    ScanStore(db).save(signal("AAA"))
    ScanStore(db).save(signal("BBB"))
    chat = Chat((200, {"ok": True}), httpx.ConnectError("no network"))
    with pytest.raises(TelegramError):
        alerts(db, tmp_path, chat).send()
    assert [s.symbol for s in alerts(db, tmp_path, Chat()).due()] == ["BBB"]


def test_a_damaged_record_stops_instead_of_repeating_everything(tmp_path):
    (tmp_path / "sent.json").write_text("{broken")
    with pytest.raises(ValueError):
        Sent(tmp_path / "sent.json")


def test_following_waits_as_asked_and_stops_on_a_wrong_token():
    outcomes = [
        1, TelegramError("busy", retry_after=7), TelegramError("offline"), 0,
        TelegramError("wrong token", final=True),
    ]  # fmt: skip

    def send():
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    waits = []
    with pytest.raises(TelegramError, match="wrong token"):
        follow(SimpleNamespace(send=send), TelegramConfig(poll_seconds=10), waits.append)
    assert waits == [10, 7, 40, 10]


@pytest.mark.parametrize(
    "answer",
    [
        (401, {"ok": False}), (429, {"ok": False, "parameters": {"retry_after": 9}}),
        (500, {"ok": False}), (200, ["odd"]), httpx.ConnectError(f"https://x/bot{TOKEN}/"),
    ],
)  # fmt: skip
def test_the_token_never_appears_in_errors_or_logs(answer, caplog):
    caplog.set_level(logging.DEBUG)
    telegram = Telegram(TOKEN, "42", httpx.MockTransport(Chat(answer)))
    with pytest.raises(TelegramError) as caught:
        telegram.send("hello")
    error = caught.value
    assert TOKEN not in f"{error!r} {error.__context__!r} {error.__cause__!r} {telegram!r}"
    assert TOKEN not in caplog.text


def test_chat_ids_are_found():
    updates = [
        {"update_id": 1, "message": {"chat": {"id": 42, "first_name": "Asha"}}},
        {"update_id": 2, "my_chat_member": {"chat": {"id": -7, "title": "Traders"}}},
    ]
    chat = Chat((200, {"ok": True, "result": updates}))
    found = Telegram(TOKEN, transport=httpx.MockTransport(chat)).chats()
    assert found == {"42": "Asha", "-7": "Traders"}


@pytest.mark.parametrize("command", ["test", "run", "chat-id"])
def test_without_a_token_nothing_is_sent(command, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    for name in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        monkeypatch.delenv(name, raising=False)
    assert main([command]) == 2
    assert "Alerts are off" in capsys.readouterr().err


def test_the_settings_file_is_valid_and_no_trade_cannot_be_sent():
    assert load().include_watch is True
    with pytest.raises(ValidationError):
        TelegramConfig(send=("NO TRADE",))
