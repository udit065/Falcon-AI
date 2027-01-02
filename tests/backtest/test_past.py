"""The past download against a made-up Upstox, and its backup against a local repository."""

import csv
import gzip
import io
import json
import re
import sqlite3
import subprocess
from datetime import date, datetime, timedelta
from fractions import Fraction
from pathlib import Path

import httpx
import pytest
from sqlalchemy import delete, func, select
from sqlalchemy.exc import OperationalError

from falcon.backtest import backup as backups
from falcon.backtest.backup import Backup, BackupError, check_private, restore
from falcon.backtest.config import EarlyLook, SpreadConfig
from falcon.backtest.config import load as load_config
from falcon.backtest.market import RebuiltMarket
from falcon.backtest.past import (
    PastLoader,
    Stopped,
    basis,
    members,
    monthly,
    without_unfinished,
)
from falcon.backtest.past import test_stocks as select_stocks
from falcon.backtest.trades import _grid
from falcon.contracts import Candle, Timeframe
from falcon.core.clock import IST
from falcon.core.db import (
    CandleRow,
    PastBarsRow,
    PastExpiryRow,
    UniverseMember,
    create_all,
    make_engine,
    session_factory,
)
from falcon.core.db import Contract as ContractRow
from falcon.data.config import DataConfig
from falcon.data.history import History
from falcon.data.market import DbMarketData
from falcon.data.past import PastBars, pack, unpack
from falcon.data.quality import QualityLog, candle_problem
from falcon.data.sessions import known_at
from falcon.data.store import Store
from falcon.data.upstox import UpstoxAuthError, UpstoxClient
from falcon.universe import StoredUniverse
from falcon.universe.instruments import SOURCE as LISTED

NOW = datetime(2026, 11, 25, 20, 0, tzinfo=IST)
LISTED_ON = date(2026, 11, 25)
FIRST = date(2026, 9, 1)
EXPIRIES = [date(2026, 9, 29), date(2026, 10, 27), date(2026, 11, 23)]
KEYS = {
    "STAYS": "NSE_EQ|INE001A01001",
    "LEFT": "NSE_EQ|INE002A01001",
    "NEVER": "NSE_EQ|INE003A01001",
}


def weekdays(first, last):
    days = (first + timedelta(days=n) for n in range((last - first).days + 1))
    return [d for d in days if d.weekday() < 5]


class Upstox:
    """STAYS is still in F&O, LEFT was removed after October, NEVER was never in it."""

    times = ("09:15", "09:20", "15:25")

    def __init__(self):
        self.asked = []
        self.fail = None
        self.split = {}  # stock key: factor by which its past prices are now lower

    def __call__(self, request):
        path = request.url.path
        self.asked.append(path)
        if self.fail:
            answer = self.fail(path)
            if answer is not None:
                return answer
        params = dict(request.url.params)
        return httpx.Response(200, json={"status": "success", "data": self.answer(path, params)})

    def answer(self, path, params):
        key = params.get("instrument_key")
        if path.endswith("/expiries"):
            own = {KEYS["STAYS"]: EXPIRIES, KEYS["LEFT"]: EXPIRIES[:2]}.get(key, [])
            return [str(e) for e in own]
        if path.endswith("/contract"):
            symbol = next(s for s, k in KEYS.items() if k == key)
            expiry = date.fromisoformat(params["expiry_date"])
            strikes = [("FUT", 0)] if "future" in path else [("CE", 100), ("PE", 100), ("CE", 200)]
            return [
                {
                    "instrument_key": f"NSE_FO|{symbol[0]}{kind}{strike}|{expiry:%d-%m-%Y}",
                    "underlying_key": key, "expiry": str(expiry), "instrument_type": kind,
                    "strike_price": strike, "lot_size": 500, "tick_size": 5.0,
                    "trading_symbol": f"{symbol} {strike} {kind}",
                }
                for kind, strike in strikes
            ]  # fmt: skip
        if "/intraday/" in path:
            return {"candles": []}
        key, unit, last, first = re.search(
            r"historical-candle/(.+?)/(minutes/5|days/1|5minute|day)/([\d-]+)/([\d-]+)$", path
        ).groups()
        last, first = date.fromisoformat(last), date.fromisoformat(first)
        expired = re.search(r"\|(\d\d)-(\d\d)-(\d{4})$", key)
        if expired:
            day, month, year = map(int, expired.groups())
            last = min(last, date(year, month, day))
        price = 100 / self.split.get(key, 1) if "NSE_FO" not in key or "FUT" in key else 7
        volume = 20 if key == KEYS["STAYS"] else 10
        times = ["09:15"] if unit in ("days/1", "day") else self.times
        rows = [
            # Nothing traded at 09:20, and the first open interest is unknown.
            [f"{d}T{t}:00+05:30", price, price, price, price, 0 if t == "09:20" else volume,
             0 if t == "09:15" else 900]
            for d in weekdays(first, last) for t in times
        ]  # fmt: skip
        return {"candles": rows[::-1]}


INSTRUMENTS = gzip.compress(
    json.dumps(
        [
            {"segment": "NSE_EQ", "instrument_type": "EQ", "instrument_key": k,
             "trading_symbol": s}
            for s, k in KEYS.items()
        ]
        + [{"segment": "NSE_EQ", "instrument_type": "EQ", "instrument_key": "NSE_EQ|INF1",
            "trading_symbol": "FUND"}]
    ).encode()
)  # fmt: skip


class Desk:
    def __init__(self, path):
        self.engine = make_engine(f"sqlite:///{path}")
        create_all(self.engine)
        self.sessions = session_factory(self.engine)
        self.upstox = Upstox()
        self.log = QualityLog(self.sessions)
        self.config = DataConfig(five_minute_history_days=20, daily_history_days=200)
        self.client = UpstoxClient(
            self.config, self.log, token="secret", transport=httpx.MockTransport(self.upstox),
            sleep=lambda _: None, clock=lambda: NOW,
        )  # fmt: skip
        self.store = Store(self.engine, self.config, self.log, lambda: NOW)
        self.battery = None
        self.said = []
        stamp = {"source": LISTED, "data_ts": NOW, "received_ts": NOW, "status": "VALID"}
        with self.sessions.begin() as session:
            session.add(
                UniverseMember(
                    trade_date=LISTED_ON, symbol="STAYS", instrument_key=KEYS["STAYS"],
                    eligible=True, reason=None, **stamp,
                )
            )  # fmt: skip
            session.add(
                ContractRow(
                    instrument_key="NSE_FO|9", expiry=date(2026, 12, 29), symbol="STAYS", kind="CE",
                    strike=100, lot_size=500, tick_size=0.05, trading_symbol="STAYS DEC",
                    first_seen=LISTED_ON, last_seen=LISTED_ON, **stamp,
                )
            )  # fmt: skip

    def load(self, **changes):
        config = self.config.model_copy(update={"five_minute_history_days": 60})
        PastLoader(
            self.engine, self.client, lambda days: History(
                self.client, self.store, config, self.log, lambda: NOW
            ),
            ("NSE_INDEX|Nifty 50",), say=self.said.append, clock=lambda: NOW,
            sleep=lambda _: None, battery=lambda: self.battery, **changes,
        ).run(FIRST, lambda: INSTRUMENTS)  # fmt: skip

    def rows(self, query):
        with self.sessions() as session:
            return session.execute(query).all()


@pytest.fixture
def desk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    made = Desk(tmp_path / "one.sqlite")
    yield made
    made.client.close()
    made.engine.dispose()


def candle(day, price, volume=10, oi=None):
    return Candle(
        start=datetime(day.year, day.month, day.day, 9, 15, tzinfo=IST), timeframe=Timeframe.D1,
        open=price, high=price, low=price, close=price, volume=volume, oi=oi,
    )  # fmt: skip


def test_packed_bars_come_back_unchanged():
    days = weekdays(date(2026, 1, 1), date(2026, 1, 9))
    bars = [candle(d, 10.05 + i, oi=None if i else 500) for i, d in enumerate(days)]
    table = unpack(pack(bars[::-1]))
    assert [r[4] for r in table.tolist()] == [b.close for b in bars]
    assert table[0][6] == 500 and table[1][6] != table[1][6]
    assert pack([]) is None and len(unpack(None)) == 0


def test_members_of_a_day_come_from_the_next_expiry():
    stray = date(2026, 10, 1)
    own = {f"S{i}": EXPIRIES for i in range(9)} | {"LEFT": EXPIRIES[:2], "ODD": [stray]}
    calendar = monthly(own.values())
    assert calendar == EXPIRIES
    days = [date(2026, 8, 3), EXPIRIES[1], EXPIRIES[1] + timedelta(days=1), date(2026, 11, 24)]
    found = members(own, calendar, days)
    assert set(found) == set(days[1:3])  # The first is too early to know, the last is too late.
    assert "LEFT" in found[days[1]] and "LEFT" not in found[days[2]]


def test_a_split_shows_in_the_ratio_of_future_and_stock():
    days = weekdays(date(2026, 1, 1), date(2026, 1, 30))
    stock = [candle(d, 100) for d in days]
    assert basis([candle(d, 101) for d in days], stock) == 1
    assert basis([candle(d, 201) for d in days], stock) == 2
    assert basis([candle(d, 150.5) for d in days], stock) == Fraction(3, 2)
    halfway = [candle(d, 200 if i < 9 else 100) for i, d in enumerate(days)]
    assert basis(halfway, stock) is None
    assert basis([], stock) == 1


def test_loads_lists_contracts_and_prices(desk):
    desk.load()
    lists = desk.rows(
        select(UniverseMember.trade_date, UniverseMember.symbol).where(
            UniverseMember.source != LISTED
        )
    )
    assert (date(2026, 10, 27), "LEFT") in lists and (date(2026, 10, 28), "LEFT") not in lists
    assert (date(2026, 11, 23), "STAYS") in lists
    assert not any(symbol in ("NEVER", "FUND") for _, symbol in lists)
    done = desk.rows(select(PastExpiryRow.symbol, PastExpiryRow.expiry, PastExpiryRow.detail))
    assert len(done) == 6  # STAYS four times, LEFT twice
    detail = {(s, e): d for s, e, d in done}["LEFT", EXPIRIES[1]]
    assert (detail["options"], detail["traded"], detail["refused"]) == (2, 2, 0)  # not strike 200

    # The most traded and newest first is told by the order in which contracts were asked for.
    key = "NSE_FO|SCE100|27-10-2026"
    market = DbMarketData(desk.engine, desk.config, PastBars(desk.engine))
    moment = datetime(2026, 10, 20, 9, 20, tzinfo=IST)
    bars = market.candles(key, Timeframe.M5, moment, 3)
    assert [b.start.strftime("%d %H:%M") for b in bars] == ["19 09:15", "19 15:25", "20 09:15"]
    assert [b.oi for b in bars] == [None, 900, None]
    # The bar of 09:15 is not known before 09:20.
    early = market.candles(key, Timeframe.M5, moment - timedelta(minutes=1), 1)
    assert early[-1].start.day == 19
    assert DbMarketData(desk.engine, desk.config).candles(key, Timeframe.M5, moment, 3) == ()

    universe = StoredUniverse(desk.engine)
    spread = SpreadConfig(by_lots={0: 20, 5: 10})
    rebuilt = RebuiltMarket(market, universe, desk.engine, spread, 30, PastBars(desk.engine))
    chain = rebuilt.chain("STAYS", EXPIRIES[1], moment)
    assert [leg.contract.strike for leg in chain.legs] == [100, 100, 200][: len(chain.legs)]
    assert chain.legs[0].prev_oi == 900
    quote = rebuilt.quote(key, moment)
    assert quote.bid < 7 < quote.ask and "rebuilt" in quote.provenance.source
    # 5 minutes after 9:15, so twice the 20% of an option that traded under 5 lots.
    assert (quote.bid, quote.ask) == pytest.approx((5.6, 8.4))
    # The bars loaded by `past` count as well: two of 10 on the 19th.
    assert rebuilt._day("STAYS", EXPIRIES[1], moment.date())[key].volume_before == 20


def test_the_first_test_uses_stocks_chosen_before_it(desk):
    first, stocks = select_stocks(desk.engine, 1)
    assert stocks == []
    desk.load()
    first, stocks = select_stocks(desk.engine, 1)
    assert first == FIRST + timedelta(days=1) and stocks == ["STAYS"]  # It trades twice as much.
    assert select_stocks(desk.engine, 50)[1] == ["STAYS", "LEFT"]


def test_stocks_of_the_first_test_are_loaded_before_the_others(desk, monkeypatch):
    monkeypatch.setattr("falcon.backtest.past.test_stocks", lambda engine: (FIRST, ["LEFT"]))
    desk.load()
    asked = [p for p in desk.upstox.asked if "5minute" in p]
    left = [i for i, p in enumerate(asked) if "|L" in p]
    assert left == list(range(len(left)))


def test_the_early_look_is_loaded_before_everything_else(desk):
    early = EarlyLook(stocks=("LEFT", "GONE"), first_expiry=EXPIRIES[1], last_expiry=EXPIRIES[1])
    desk.load(early=early)
    asked = desk.upstox.asked
    options = [i for i, p in enumerate(asked) if "5minute" in p]
    mine = [i for i, p in enumerate(asked) if "5minute" in p and "|L" in p and "27-10-2026" in p]
    assert mine and mine == options[: len(mine)]
    others = [i for i, p in enumerate(asked) if f"/v3/historical-candle/{KEYS['STAYS']}" in p]
    assert mine[-1] < min(others)  # It doesn't wait for the prices of other stocks.
    assert without_unfinished(desk.engine, [date(2026, 10, 20)]) == [date(2026, 10, 20)]
    desk.said.clear()
    desk.load(early=early)
    assert not any("early look" in line for line in desk.said)


def test_the_early_look_leaves_the_last_days_of_the_real_test_unseen():
    assert load_config().early_look.last_expiry < date(2026, 7, 1)


def test_options_are_followed_until_they_stop_trading():
    key, received = "NSE_FO|1", datetime(2026, 12, 25, tzinfo=IST)

    def kept(day, hour, minute):
        start = datetime(2026, *day, hour, minute, tzinfo=IST)
        bar = candle(start.date(), 5).model_copy(update={"start": start, "timeframe": Timeframe.M5})
        return candle_problem(key, bar, known_at(key, start, Timeframe.M5), received) is None

    assert kept((7, 30), 15, 25) and not kept((7, 30), 15, 30)
    assert kept((9, 15), 15, 35) and not kept((9, 15), 15, 40)
    assert kept((12, 8), 15, 40) and not kept((12, 8), 15, 45)
    for day, last in (((7, 30), "15:30"), ((9, 15), "15:40"), ((12, 8), "15:45")):
        moments = list(_grid([date(2026, *day)], datetime(2026, *day, 12, tzinfo=IST)))
        assert moments[-1].strftime("%H:%M") == last


def test_a_second_run_asks_for_no_contract_again(desk):
    desk.load()
    count = desk.rows(select(func.count()).select_from(PastBarsRow))
    desk.upstox.asked.clear()
    desk.load()
    assert not [p for p in desk.upstox.asked if "expired" in p]
    assert desk.rows(select(func.count()).select_from(PastBarsRow)) == count


def test_a_restart_does_not_ask_for_the_same_prices_again(desk):
    desk.load()
    prices = [p for p in desk.upstox.asked if "/v3/historical-candle/NSE_EQ" in p]
    futures = [p for p in desk.upstox.asked if "FUT" in p and "/day/" in p]
    assert prices and len(futures) == len(set(futures))
    desk.upstox.asked.clear()
    desk.load()
    assert not [p for p in desk.upstox.asked if "/v3/historical-candle/NSE_EQ" in p]
    # The marks say nothing about another database.
    with desk.sessions.begin() as session:
        session.execute(delete(CandleRow).where(CandleRow.timeframe == "5m"))
    desk.load()
    assert [p for p in desk.upstox.asked if "/v3/historical-candle/NSE_EQ" in p]


def test_goes_on_where_it_was_stopped(desk):
    def full_battery_until_october(path):
        if "27-10-2026" in path and "5minute" in path:
            desk.battery = 20

    desk.upstox.fail = full_battery_until_october
    with pytest.raises(Stopped, match="battery is at 20%"):
        desk.load()
    days = [date(2026, 9, 15), date(2026, 10, 20), date(2026, 11, 20)]
    assert without_unfinished(desk.engine, days) == days[2:]  # October is open.
    five = PastBarsRow.timeframe == "5m"
    before = desk.rows(select(PastBarsRow.instrument_key).where(five))
    assert before
    desk.battery, desk.upstox.fail = None, None
    desk.upstox.asked.clear()
    desk.load()
    asked = [p for p in desk.upstox.asked if "5minute" in p]
    assert not [k for (k,) in before if any(k in p for p in asked)]
    assert without_unfinished(desk.engine, days) == days


def test_a_refused_option_is_noted_and_a_refused_token_stops_everything(desk):
    def refuse(path):
        if "SPE100|27-10-2026" in path:
            return httpx.Response(400, json={"errors": [{"errorCode": "X", "message": "no"}]})

    desk.upstox.fail = refuse
    desk.load()
    found = dict(desk.rows(select(PastBarsRow.instrument_key, PastBarsRow.problem)))
    assert found["NSE_FO|SPE100|27-10-2026"] and not found["NSE_FO|SCE100|27-10-2026"]

    desk.upstox.fail = lambda path: httpx.Response(
        401, json={"errors": [{"errorCode": "UDAPI1149", "message": "Plus"}]}
    )
    with pytest.raises(UpstoxAuthError, match="UDAPI1149"):
        desk.client.past_expiries(KEYS["STAYS"])


def test_contracts_from_before_a_split_are_rescaled(desk):
    desk.upstox.split = {KEYS["STAYS"]: 2}
    desk.load()
    ((strike, lot),) = desk.rows(
        select(ContractRow.strike, ContractRow.lot_size).where(
            ContractRow.instrument_key == "NSE_FO|SCE100|27-10-2026"
        )
    )
    assert (strike, lot) == (50, 1000)
    bars = PastBars(desk.engine).before("NSE_FO|SCE100|27-10-2026", Timeframe.M5, NOW, 1)
    assert (bars[0].close, bars[0].volume, bars[0].oi) == (3.5, 20, 1800)


def test_contracts_are_loaded_again_after_a_later_split(desk):
    desk.load()
    desk.upstox.split = {KEYS["STAYS"]: 2}
    Path("var/past_prices.json").unlink()  # As a week later.
    desk.load()
    assert any("STAYS was split" in line for line in desk.said)
    strikes = desk.rows(
        select(ContractRow.strike).where(
            ContractRow.instrument_key == "NSE_FO|SCE100|27-10-2026"
        )
    )
    assert strikes == [(50,)]


# Backup


@pytest.fixture
def remote(tmp_path, monkeypatch):
    # Git fetches single files from a folder only when told that this is all right.
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    folder = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--quiet", "--bare", "-b", "main", str(folder)], check=True)
    for name in ("allowFilter", "allowAnySHA1InWant"):  # GitHub allows both.
        command = ["git", "-C", str(folder), "config", f"uploadpack.{name}", "true"]
        subprocess.run(command, check=True)
    return folder


def show(remote, path):
    done = subprocess.run(
        ["git", "-C", str(remote), "show", f"main:{path}"], capture_output=True, check=True
    )
    return done.stdout


def private(repo):
    pass


def test_backup_lists_the_dates_and_can_be_loaded_back(desk, remote, tmp_path):
    desk.load()
    (tmp_path / ".env").write_text("UPSTOX_ANALYTICS_TOKEN=secret")
    copy = Backup(
        desk.engine, "me/data", url=remote.as_uri(), check=private, say=desk.said.append, part=1
    )
    assert copy.run() == 5  # The month that is still traded has to wait. One file a push.
    assert copy.run() == 0
    files = subprocess.run(
        ["git", "-C", str(remote), "ls-tree", "-r", "--name-only", "main"],
        capture_output=True, text=True, check=True,
    ).stdout.split()  # fmt: skip
    assert len([f for f in files if f.startswith("options/")]) == 5
    assert {f for f in files if "/" not in f} == {"DATES.md", "dates.csv", "stocks.json"}
    lines = list(csv.DictReader(io.StringIO(show(remote, "dates.csv").decode())))
    line = next(x for x in lines if (x["stock"], x["expiry"]) == ("LEFT", "2026-10-27"))
    assert (line["first_day"], line["last_day"]) == ("2026-09-07", "2026-10-27")
    assert (line["days_without_prices"], line["options_loaded"]) == ("0", "2")
    page = show(remote, "DATES.md").decode()
    assert "| 27 Oct 2026 | 2 of 2 | 07 Sep 2026 | 27 Oct 2026 |" in page
    assert "| 29 Dec 2026 | 0 of 1 | none | none | not yet |" in page

    other = Desk(tmp_path / "two.sqlite")
    assert restore(other.engine, "me/data", url=remote.as_uri(), say=other.said.append) == 5
    query = select(PastBarsRow.instrument_key, PastBarsRow.timeframe, PastBarsRow.data).order_by(
        PastBarsRow.instrument_key, PastBarsRow.timeframe
    )
    expired = PastBarsRow.instrument_key.like("%-2026")
    assert other.rows(query.where(expired)) == desk.rows(query.where(expired))
    # The next download needs no expired contract, and does not send the same files again.
    other.load()
    assert not [p for p in other.upstox.asked if "expired" in p]
    assert Backup(
        other.engine, "me/data", url=remote.as_uri(), check=private, say=print
    ).run() == 0  # fmt: skip
    other.client.close()
    other.engine.dispose()


def test_gaps_are_named(desk, remote):
    def nothing_that_week(path):
        if "SPE100|27-10-2026" in path:
            return httpx.Response(400, json={"errors": [{"errorCode": "X", "message": "no"}]})
        if "SCE100|27-10-2026" in path:
            return httpx.Response(200, json={"status": "success", "data": {"candles": []}})

    desk.upstox.fail = nothing_that_week
    desk.load()
    Backup(desk.engine, "me/data", url=remote.as_uri(), check=private, say=print).run()
    page = show(remote, "DATES.md").decode()
    assert re.search(
        r"\| STAYS \| 27 Oct 2026 \| \d+ trading days without any price; "
        r"1 options refused by Upstox \|", page
    )  # fmt: skip


def answers(code):
    return httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(code)))


def test_only_a_repository_that_strangers_cannot_see_is_private():
    check_private("me/data", answers(404))
    with pytest.raises(BackupError, match="PUBLIC"):
        check_private("me/data", answers(200))
    for code in (301, 403, 429, 500):
        with pytest.raises(BackupError, match="did not say"):
            check_private("me/data", answers(code))
    with pytest.raises(BackupError, match="should look like"):
        check_private("https://example.com/me/data", answers(404))


def test_nothing_is_sent_when_the_repository_becomes_public(desk, remote):
    desk.load()
    asked = []

    def check(repo):
        asked.append(repo)
        if len(asked) > 1:
            raise BackupError("PUBLIC")

    with pytest.raises(BackupError, match="PUBLIC"):
        Backup(desk.engine, "me/data", url=remote.as_uri(), check=check, say=print).run()
    done = subprocess.run(["git", "-C", str(remote), "rev-parse", "main"], capture_output=True)
    assert done.returncode != 0
    assert not list(backups.Path("var").glob("backup-*"))


def busy():
    return OperationalError("INSERT", {}, sqlite3.OperationalError("database is locked"))


def test_a_busy_database_does_not_end_the_download(desk, monkeypatch):
    real, failures = PastLoader._save_contracts, [busy(), busy()]

    def save(self, *arguments):
        if failures:
            raise failures.pop()
        return real(self, *arguments)

    monkeypatch.setattr(PastLoader, "_save_contracts", save)
    desk.load()
    assert not failures
    open_months = select(PastExpiryRow.symbol).where(PastExpiryRow.done_at.is_(None))
    assert desk.rows(select(PastExpiryRow.symbol)) and not desk.rows(open_months)


def test_a_database_that_stays_busy_or_is_broken_stops_it(desk, monkeypatch):
    def fail(self, *_):
        raise errors[0]

    monkeypatch.setattr(PastLoader, "find_stocks", fail)
    errors = [busy()]
    with pytest.raises(Stopped, match="busy"):
        desk.load()
    errors = [OperationalError("INSERT", {}, sqlite3.OperationalError("disk I/O error"))]
    with pytest.raises(OperationalError):
        desk.load()


def test_a_writer_waits_for_its_turn(desk):
    """Longer than SQLite's own 5 seconds."""
    with desk.engine.connect() as connection:
        assert connection.exec_driver_sql("PRAGMA busy_timeout").scalar() == 60_000
