from datetime import timedelta

import pytest

from falcon.core.clock import IST, now
from falcon.core.db import UniverseMember, create_all, make_engine, session_factory
from falcon.data.upstox import UpstoxAuthError, UpstoxClient
from falcon.institutional.__main__ import main


@pytest.fixture
def stored(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'cli.sqlite'}"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", url)
    engine = make_engine(url)
    create_all(engine)
    moment = now()
    with session_factory(engine).begin() as session:
        session.add(
            UniverseMember(
                trade_date=moment.astimezone(IST).date(), symbol="TESTCO", eligible=True,
                instrument_key="NSE_EQ|INE000A01001", source="test", data_ts=moment,
                received_ts=moment, status="VALID",
            )
        )  # fmt: skip
    engine.dispose()
    return tmp_path


def test_show_without_data_says_unknown(stored, capsys):
    assert main(["show", "testco"]) == 0
    assert "TESTCO: UNKNOWN" in capsys.readouterr().out
    assert main(["show", "NIFTY"]) == 2


def test_import_reads_a_file_and_refuses_a_bad_one(stored, capsys):
    day = now().astimezone(IST).date() - timedelta(days=1)
    path = stored / "pledge.csv"
    period = ["--from", str(day), "--through", str(day)]
    path.write_text(f"date,symbol,pledged_pct,source\n{day},TESTCO,5,v\n{day},NIFTY,5,v\n")
    assert main(["import", "pledge", str(path), *period]) == 0
    out = capsys.readouterr().out
    assert "1 disclosures stored" in out and "NIFTY" in out
    path.write_text("date,symbol\n")
    assert main(["import", "pledge", str(path), *period]) == 2


def test_a_refused_token_is_explained(stored, capsys, monkeypatch):
    def refuse(*_):
        raise UpstoxAuthError("Check or renew the Analytics Token.")

    monkeypatch.setattr(UpstoxClient, "get", refuse)
    assert main(["refresh"]) == 2
    assert "Analytics Token" in capsys.readouterr().err
