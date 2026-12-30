from datetime import timedelta

import pytest

from falcon.contracts import TradePlan
from falcon.core.db import create_all, make_engine
from falcon.pipeline.__main__ import main
from falcon.pipeline.account import AccountGate, report
from falcon.risk import PortfolioRiskManager, RiskStore
from falcon.testing import FakeMarket

MARKET = FakeMarket(days=5)
NOW = MARKET.end


@pytest.fixture
def engine(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'account.sqlite'}")
    create_all(engine)
    yield engine
    engine.dispose()


def plan():
    call = next(c for c in MARKET.contracts("TESTCO", NOW.date()) if c.kind == "CE")
    return TradePlan(
        contract=call, entry=50, entry_low=50, entry_high=50, stop_loss=40, target1=60,
        target2=70, target3=80, risk_reward=2, expected_holding="2-3 days",
    )  # fmt: skip


def test_the_decision_engine_hears_every_reason(engine, monkeypatch):
    gate = AccountGate(engine, MARKET)
    assert gate(MARKET.stock, plan(), NOW) == []
    RiskStore(engine).halt("feed is wrong", NOW + timedelta(minutes=3))
    (reason,) = gate(MARKET.stock, plan(), NOW)
    assert "feed is wrong" in reason
    monkeypatch.setattr(RiskStore, "account", lambda *_: None)
    assert gate(MARKET.stock, plan(), NOW) == ["the paper account could not be read."]


def test_account_commands(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'cli.sqlite'}")
    assert main(["account"]) == 0
    shown = capsys.readouterr().out
    assert "Rs 50,00,000" in shown and "Emergency stop:      off" in shown
    assert main(["halt", "testing"]) == 0 and main(["account"]) == 0
    assert "ON, no new trades" in capsys.readouterr().out
    assert main(["resume", "done", "--accept-drawdown"]) == 0 and main(["account"]) == 0
    assert "Emergency stop:      off" in capsys.readouterr().out


def test_the_report_says_unknown(engine):
    account = RiskStore(engine).account(NOW)
    risk = PortfolioRiskManager().review(NOW, MARKET, account)
    text = report(risk.model_copy(update={"equity": None, "drawdown_pct": None}))
    assert text.count("UNKNOWN") == 2
