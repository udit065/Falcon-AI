"""What the owner sees on the screen and the phone when the past download stops."""

import base64
import json
from datetime import timedelta

import httpx
import pytest

from falcon.backtest import __main__ as command
from falcon.core.clock import now
from falcon.core.db import UniverseMember, create_all, make_engine, session_factory
from falcon.data import __main__ as data
from falcon.data.upstox import UpstoxClient
from falcon.telegram.client import Telegram
from falcon.universe import instruments


def token(hours):
    end = {"exp": int((now() + timedelta(hours=hours)).timestamp())}
    return f"head.{base64.urlsafe_b64encode(json.dumps(end).encode()).decode()}.signature"


class Phone:
    def __init__(self):
        self.got, self.answers = [], []

    def __call__(self, request):
        self.got.append(json.loads(request.content)["text"])
        if self.answers:
            answer = self.answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer
        return httpx.Response(200, json={"ok": True, "result": {}})


@pytest.fixture
def phone(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", token(500))
    phone = Phone()
    monkeypatch.setattr(
        command, "own_chat", lambda: Telegram("bot", "1", httpx.MockTransport(phone))
    )
    monkeypatch.setattr(command.time, "sleep", lambda _: None)
    return phone


def stops_with(monkeypatch, error):
    def download(options):
        raise error

    monkeypatch.setattr(command, "_download", download)


def test_an_ended_token_stops_it_with_one_message(phone, monkeypatch, tmp_path, capsys):
    """The whole way: Upstox answers 401, as on 31 December 2026."""
    ended = token(-1)
    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", ended)
    url = f"sqlite:///{tmp_path / 'one.sqlite'}"
    monkeypatch.setenv("DATABASE_URL", url)
    engine = make_engine(url)
    create_all(engine)
    with session_factory(engine).begin() as session:
        session.add(
            UniverseMember(
                trade_date=now().date(), symbol="A", instrument_key="NSE_EQ|A", eligible=True,
                reason=None, source=instruments.SOURCE, data_ts=now(), received_ts=now(),
                status="VALID",
            )
        )  # fmt: skip
    engine.dispose()

    def refuse(request):
        return httpx.Response(401, json={"errors": [{"errorCode": "UDAPI100050"}]})

    monkeypatch.setattr(
        data, "UpstoxClient",
        lambda *a, **k: UpstoxClient(*a, **k, transport=httpx.MockTransport(refuse)),
    )  # fmt: skip
    monkeypatch.setattr("falcon.backtest.past.shares", lambda content: {})
    monkeypatch.setattr(
        instruments, "download", lambda config: type("File", (), {"content": b""})
    )
    assert command.main(["past"]) == 2
    screen = capsys.readouterr().out
    assert "PROBLEM: the Upstox token ended at" in screen
    assert len(phone.got) == 1
    for text in (screen, phone.got[0]):
        assert "UDAPI100050" in text and "Analytics tab" in text
        assert ended not in text and ended.split(".")[1] not in text


def test_a_token_that_ends_soon_is_said_once_a_day(phone, monkeypatch, capsys):
    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", token(5))
    monkeypatch.setattr(command, "_download", lambda options: 0)
    assert command.main(["past"]) == command.main(["past"]) == 0
    assert capsys.readouterr().out.count("the Upstox token ends at") == 2
    assert len(phone.got) == 1 and "the Upstox token ends at" in phone.got[0]


def test_a_good_token_says_nothing(phone, monkeypatch, capsys):
    monkeypatch.setattr(command, "_download", lambda options: 0)
    assert command.main(["past"]) == 0
    assert not phone.got and not capsys.readouterr().out


def test_a_fault_is_told_without_its_text_and_still_raised(phone, monkeypatch):
    stops_with(monkeypatch, RuntimeError("something private"))
    with pytest.raises(RuntimeError, match="something private"):
        command.main(["past"])
    assert len(phone.got) == 1
    assert "RuntimeError" in phone.got[0] and "private" not in phone.got[0]


def test_a_message_that_fails_does_not_hide_the_error(phone, monkeypatch, capsys):
    from falcon.backtest.past import Stopped

    stops_with(monkeypatch, Stopped("The battery is at 20%."))
    phone.answers = [httpx.ConnectError("down")] * 3
    assert command.main(["past"]) == 2
    screen = capsys.readouterr().out
    assert "The battery is at 20%." in screen and "not sent to your phone" in screen
    phone.answers = [httpx.ConnectError("down")]
    assert command.main(["past"]) == 2
    assert "The battery is at 20%." in phone.got[-1] and len(phone.got) == 5

    stops_with(monkeypatch, RuntimeError("the reason"))
    monkeypatch.setattr(command, "own_chat", lambda: 1 / 0)
    with pytest.raises(RuntimeError, match="the reason"):
        command.main(["past"])


def test_stopping_it_oneself_sends_nothing(phone, monkeypatch):
    stops_with(monkeypatch, KeyboardInterrupt())
    assert command.main(["past"]) == 130 and not phone.got
