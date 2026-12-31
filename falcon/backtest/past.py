"""Loads the past: old F&O stock lists, and the prices of options and futures that expired.

    python -m falcon.backtest past                  everything since October 2024
    python -m falcon.backtest past --from 2026-06-01

Needs Upstox Plus; the read-only Analytics Token is enough. It takes many hours, can be
stopped at any moment, and goes on where it stopped. In this order:

1. Every NSE share is asked for its past expiries. That gives the F&O stocks of every past
   day, also those that NSE has removed since, so that results are not biased to survivors.
2. Prices of those stocks. The AI models can then be trained.
3. Prices of futures and options. First the whole time for the stocks of the first test
   (`test_stocks`), because a test needs many days more than many stocks. Then the others, the
   newest half year first. A day can be tested once the options of all tested stocks for that
   day are loaded.

`early_look` in config/backtest.yaml names a few stocks and months whose prices and options are
loaded before steps 2 and 3, so that a first look at results need not wait for days.
"""

from __future__ import annotations

import gzip
import json
import shutil
import time
from bisect import bisect_left
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from datetime import date, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from statistics import median
from typing import Any

from pydantic import ValidationError
from sqlalchemy import Engine, delete, func, insert, select, update
from sqlalchemy.exc import OperationalError

from falcon.backtest.config import EarlyLook
from falcon.backtest.options import DAYS_BEFORE_EXPIRY, near_strikes
from falcon.contracts import Candle, Contract, Timeframe
from falcon.core.clock import IST, SESSION_OPEN, now
from falcon.core.db import (
    CandleRow,
    PastBarsRow,
    PastExpiryRow,
    PastStockRow,
    UniverseMember,
    session_factory,
)
from falcon.core.db import Contract as ContractRow
from falcon.core.safety import SafetyViolation
from falcon.data.history import History
from falcon.data.past import SOURCE, pack, unpack
from falcon.data.quality import candle_problem
from falcon.data.sessions import at, known_at
from falcon.data.upstox import UpstoxAuthError, UpstoxClient, UpstoxError, UpstoxUnavailable
from falcon.start.day import Done
from falcon.universe.instruments import SOURCE as LISTED

BENCHMARK = "NSE_INDEX|Nifty 50"
EARLIEST = date(2024, 10, 1)  # Upstox's oldest expiry was 31 October 2024 when checked.
FUTURES_DAYS = 95  # A stock future is listed for three months.
BLOCK = 6  # expiries loaded for every stock before older ones are begun
WARM_UP_DAYS = 90  # stock prices that the engines need before the first tested day
CHUNK = timedelta(days=27)
TEST_STOCKS = 50  # provisional: fills the open positions, loaded in a quarter of the time
# A split or bonus moves the stock's past prices, but not those of contracts that had expired.
SAME_BASIS = 0.04  # A future is this close to its stock when neither was rescaled.
STEADY = 0.06
LOW_BATTERY = 25
LOW_DISK = 3 * 2**30
WAIT_SECONDS, WAITS = 60, 30
PRICES_DAYS = 7  # A stock's loaded prices are looked at again after this, to notice a split.


class Stopped(RuntimeError):
    """The download cannot go on now. Everything loaded so far is kept."""


# Which stocks were in F&O


def shares(content: bytes) -> dict[str, str]:
    """Key and symbol of every company share in Upstox's instrument file."""
    return {
        r["instrument_key"]: r["trading_symbol"]
        for r in json.loads(gzip.decompress(content))
        if r.get("segment") == "NSE_EQ"
        and r.get("instrument_type") in ("EQ", "BE", "BZ")
        and str(r.get("instrument_key")).startswith("NSE_EQ|INE")  # INF are funds.
    }


def monthly(expiries: Iterable[Sequence[date]]) -> list[date]:
    """The dates on which stock options expired, by majority: a stray date is ignored."""
    count = Counter(day for own in expiries for day in own)
    most = max(count.values(), default=0)
    return sorted(day for day, times in count.items() if times >= most * 0.2)


def members(
    stocks: dict[str, Sequence[date]], calendar: Sequence[date], days: Sequence[date]
) -> dict[date, list[str]]:
    """The F&O stocks of each day: those with contracts for the first expiry from then on.

    NSE adds a stock at the start of a monthly cycle and stops new contracts before it
    removes one, so the nearest expiry says who was in. Days more than 27 days before the
    first known expiry are left out, because an unknown one may have been nearer.
    """
    out = {}
    own = {symbol: set(expiries) for symbol, expiries in stocks.items()}
    for day in days:
        place = bisect_left(calendar, day)
        if place == len(calendar) or day < calendar[0] - timedelta(days=27):
            continue
        out[day] = sorted(s for s, expiries in own.items() if calendar[place] in expiries)
    return out


# Prices before and after a split


def basis(future: Sequence[Candle], stock: Sequence[Candle]) -> Fraction | None:
    """How many times higher the contract's prices are than the stock's history shows them.

    1 for nearly every contract. 2 when the stock split into two after the contract expired.
    None when it changed while the contract was trading, or is no simple ratio: such prices
    cannot be compared with the stock's.
    """
    closes = {c.start: c.close for c in stock}
    ratios = [c.close / closes[c.start] for c in future if c.volume and c.start in closes]
    if not ratios:
        return Fraction(1)
    middle = median(ratios)
    if any(abs(r / middle - 1) > STEADY for r in ratios):
        return None
    if abs(middle - 1) <= SAME_BASIS:
        return Fraction(1)
    simple = Fraction(middle).limit_denominator(10)
    if simple <= 0 or abs(float(simple) / middle - 1) > 0.02:
        return None
    return simple


def rescale(contract: Contract, by: Fraction) -> Contract:
    """The same contract in today's shares: a 1,000 strike and lot of 100 is 500 and 200."""
    strike = contract.strike / float(by) if contract.strike is not None else None
    return contract.model_copy(
        update={"strike": strike and round(strike, 2), "lot_size": round(contract.lot_size * by)}
    )


def _rescale_bar(c: Candle, by: float) -> Candle:
    return c.model_copy(
        update={
            "open": c.open / by, "high": c.high / by, "low": c.low / by, "close": c.close / by,
            "volume": c.volume * by, "oi": None if c.oi is None else c.oi * by,
        }
    )  # fmt: skip


def parse(record: dict[str, Any], symbol: str, share: str, expiry: date) -> Contract:
    """`tick_size` is in paise, as in the instrument file."""
    if record["underlying_key"] != share or record["expiry"] != str(expiry):
        raise ValueError("a contract of something else")
    kind = record["instrument_type"]
    return Contract(
        instrument_key=record["instrument_key"], symbol=symbol, kind=kind, expiry=expiry,
        strike=None if kind == "FUT" else record["strike_price"], lot_size=record["lot_size"],
        tick_size=record["tick_size"] / 100, trading_symbol=record["trading_symbol"],
    )  # fmt: skip


def test_stocks(engine: Engine, count: int = TEST_STOCKS) -> tuple[date, list[str]]:
    """The stocks most traded in the 20 days before the first past stock list, and its day.

    Choosing by what was known before the first tested day favours nobody. Today's most traded
    stocks, or names picked by hand, would include those that did well since.
    """
    with session_factory(engine)() as session:
        first = session.scalar(
            select(func.min(UniverseMember.trade_date)).where(UniverseMember.source == SOURCE)
        )
        if first is None:
            return date.max, []
        members_ = session.execute(
            select(UniverseMember.symbol, UniverseMember.instrument_key).where(
                UniverseMember.trade_date == first
            )
        ).all()
        turnover = {}
        for symbol, key in members_:
            query = (
                select(CandleRow.close, CandleRow.volume)
                .where(
                    CandleRow.instrument_key == key, CandleRow.timeframe == Timeframe.D1.value,
                    CandleRow.start < at(first, SESSION_OPEN),
                )
                .order_by(CandleRow.start.desc())
                .limit(20)
            )  # fmt: skip
            traded = [close * volume for close, volume in session.execute(query)]
            turnover[symbol] = median(traded) if traded else 0
    return first, sorted(turnover, key=lambda s: (-turnover[s], s))[:count]


def without_unfinished(
    engine: Engine, days: Sequence[date], symbols: Sequence[str] = ()
) -> list[date]:
    """Leaves out days whose option prices are still being loaded.

    Testing only the stocks that are there would favour those that are much traded today.
    """
    query = select(PastExpiryRow.expiry).where(PastExpiryRow.done_at.is_(None)).distinct()
    if symbols:
        query = query.where(PastExpiryRow.symbol.in_(symbols))
    with session_factory(engine)() as session:
        open_ = list(session.scalars(query))
    before = timedelta(days=DAYS_BEFORE_EXPIRY)
    return [d for d in days if not any(e - before <= d <= e for e in open_)]


class PastLoader:
    def __init__(
        self,
        engine: Engine,
        client: UpstoxClient,
        history: Callable[[int], History],
        context: Sequence[str],
        *,
        say: Callable[[str], None] = print,
        clock: Callable[[], datetime] = now,
        sleep: Callable[[float], None] = time.sleep,
        battery: Callable[[], int | None] = lambda: None,
        save: Callable[[], None] = lambda: None,
        early: EarlyLook | None = None,
    ) -> None:
        """`history` makes a history loader that goes back the given number of days. `save` is
        called now and then to copy what is loaded to the backup."""
        self._save = save
        self._early = early
        self._engine = engine
        self._sessions = session_factory(engine)
        self._client = client
        self._history = history
        self._context = context
        self._say = say
        self._clock = clock
        self._sleep = sleep
        self._battery = battery
        self._whole: bool | None = None  # Whether one request may cover a contract's life.

    @property
    def today(self) -> date:
        return self._clock().astimezone(IST).date()

    def run(self, first: date, instrument_file: Callable[[], bytes]) -> None:
        """A database that stays busy doesn't end a run of days: it goes on from what is stored,
        as after a stop."""
        tries, last = 0, 0.0
        while True:
            try:
                return self._run(first, instrument_file)
            except OperationalError as error:
                if "locked" not in str(error.orig):
                    raise
            if time.monotonic() - last > 3600:  # An earlier one that passed doesn't count.
                tries = 0
            tries, last = tries + 1, time.monotonic()
            if tries >= WAITS:
                raise Stopped("Another program kept the database busy. Start this again later.")
            print("  The database is busy. Waiting, then going on.", flush=True)
            self._sleep(WAIT_SECONDS)

    def _run(self, first: date, instrument_file: Callable[[], bytes]) -> None:
        with self._sessions() as session:
            query = select(func.min(UniverseMember.trade_date)).where(
                UniverseMember.source == LISTED
            )
            listed = session.scalar(query)
        if listed is None:
            raise Stopped("No stock list is stored yet; start Falcon once first.")
        self.find_stocks(instrument_file)
        stocks = self.save_lists(first, listed)
        self.load_early(stocks, first, listed)
        self.load_stock_prices(stocks, first)
        self.forget_split(stocks)
        self._save()
        self.load_contracts(stocks, first, listed)

    # Step 1

    def find_stocks(self, instrument_file: Callable[[], bytes]) -> None:
        with self._sessions() as session:
            known = set(session.scalars(select(PastStockRow.instrument_key)))
            newest = select(func.max(UniverseMember.trade_date)).scalar_subquery()
            listed = dict(
                session.execute(
                    select(UniverseMember.instrument_key, UniverseMember.symbol).where(
                        UniverseMember.trade_date == newest
                    )
                ).all()
            )
        # The symbols of the stored list win, so that a stock has one name throughout.
        everything = {**shares(instrument_file()), **listed}
        todo = [k for k in [*listed, *(k for k in everything if k not in listed)] if k not in known]
        if todo:
            self._say(f"Step 1 of 3: asking which of {len(everything)} shares had options.")
        for count, key in enumerate(todo, 1):
            expiries = self._ask(lambda key=key: self._client.past_expiries(key))
            with self._sessions.begin() as session:
                session.add(
                    PastStockRow(
                        instrument_key=key, symbol=everything[key],
                        expiries=[str(d) for d in expiries], received_ts=self._clock(),
                    )  # fmt: skip
                )
            if count % 100 == 0 or count == len(todo):
                self._say(f"  {count} of {len(todo)} shares asked")

    def save_lists(self, first: date, listed: date) -> dict[str, tuple[str, list[date]]]:
        """Stores the stock list of every past trading day. Returns symbol: key, expiries."""
        with self._sessions() as session:
            rows = list(session.scalars(select(PastStockRow)))
        stocks: dict[str, tuple[str, list[date]]] = {}
        for row in rows:
            expiries = [date.fromisoformat(d) for d in row.expiries]
            if expiries:
                stocks[row.symbol] = (row.instrument_key, expiries)
        if not stocks:
            raise Stopped("Upstox gave no past expiries. Is the account still on Plus?")
        self._ask(lambda: self._history(self._back(first)).update(BENCHMARK, Timeframe.D1))
        with self._sessions() as session:
            starts = session.scalars(
                select(CandleRow.start).where(
                    CandleRow.instrument_key == BENCHMARK,
                    CandleRow.timeframe == Timeframe.D1.value,
                    CandleRow.start >= at(first, SESSION_OPEN),
                    CandleRow.start < at(listed, SESSION_OPEN),
                )
            )
            days = sorted({s.astimezone(IST).date() for s in starts})
        self._calendar = monthly(e for _, e in stocks.values())
        found = members({s: e for s, (_, e) in stocks.items()}, self._calendar, days)
        received = self._clock()
        with self._sessions.begin() as session:
            have = set(
                session.scalars(
                    select(UniverseMember.trade_date)
                    .where(UniverseMember.source == SOURCE)
                    .distinct()
                )
            )
            new = [
                {
                    "trade_date": day, "symbol": symbol, "instrument_key": stocks[symbol][0],
                    "eligible": True, "reason": None, "source": SOURCE,
                    "data_ts": at(day, SESSION_OPEN), "received_ts": received, "status": "VALID",
                }
                for day, symbols in found.items() if day not in have
                for symbol in symbols
            ]  # fmt: skip
            if new:
                session.execute(insert(UniverseMember), new)
            planned = {
                (r.symbol, r.expiry)
                for r in session.execute(select(PastExpiryRow.symbol, PastExpiryRow.expiry))
            }
            # Contracts still listed on the first stored day are needed for the days before it.
            current = session.execute(
                select(ContractRow.symbol, ContractRow.expiry)
                .where(
                    ContractRow.first_seen <= listed,
                    ContractRow.last_seen >= listed,
                    ContractRow.expiry > listed,
                    ContractRow.expiry <= listed + timedelta(days=DAYS_BEFORE_EXPIRY),
                )
                .distinct()
            )
            wanted = {(s, e) for s, e in current if s in stocks}
            wanted |= {(s, e) for s, (_, own) in stocks.items() for e in own if e <= listed}
            session.add_all(
                PastExpiryRow(symbol=s, expiry=e, done_at=None, detail={})
                for s, e in sorted(wanted - planned)
                if e >= first
            )
            unfit = [
                r
                for r in session.scalars(
                    select(PastExpiryRow).where(PastExpiryRow.done_at.is_not(None))
                )
                if "left_out" in r.detail
            ]
        for r in unfit if new else ():  # Also after a restored backup, which has no stock lists.
            self._leave_out(
                r.symbol, r.expiry - timedelta(days=DAYS_BEFORE_EXPIRY), r.expiry,
                r.detail["left_out"],
            )  # fmt: skip
        gone = len(stocks.keys() - set(found[max(found)])) if found else 0
        self._say(
            f"Stock lists of {len(found)} past days are stored: {len(stocks)} stocks, "
            f"{gone} of which had left F&O by the end."
        )
        return stocks

    # Step 2

    def _back(self, first: date) -> int:
        return (self.today - first).days + WARM_UP_DAYS

    def load_stock_prices(self, stocks: dict[str, tuple[str, list[date]]], first: date) -> None:
        history = self._history(self._back(first))
        wanted = [k for s, (k, own) in stocks.items() if own[-1] >= first]
        keys = [k for k in dict.fromkeys([*self._context, *wanted])]
        self._say(f"Step 2 of 3: prices of {len(keys)} stocks and indices.")
        # Some days never come, and asking for them again took an hour after each restart.
        done = Done(Path("var") / "past_prices.json")
        for count, key in enumerate(keys, 1):
            mark = f"{key} from {first}"
            asked = done[mark]
            if asked and self.today - asked < timedelta(days=PRICES_DAYS) and self._priced(key):
                continue
            failed = False
            for timeframe in (Timeframe.D1, Timeframe.M5):
                if timeframe is Timeframe.M5 and not history.missing_days(key):
                    continue
                try:
                    self._ask(lambda key=key, tf=timeframe: history.update(key, tf))
                except UpstoxAuthError:
                    raise
                except UpstoxError as error:
                    failed = True
                    self._say(f"  {key}: failed ({error})")
            if not failed:
                done[mark] = self.today
            if count % 10 == 0 or count == len(keys):
                self._say(f"  {count} of {len(keys)} done")

    def _priced(self, key: str) -> bool:
        """The marks are in a file, which may be older than an emptied or restored database."""
        with self._sessions() as session:
            five = select(CandleRow.start).where(
                CandleRow.instrument_key == key, CandleRow.timeframe == Timeframe.M5.value
            )
            return session.scalar(five.limit(1)) is not None

    def forget_split(self, stocks: dict[str, tuple[str, list[date]]]) -> None:
        """A split since the last run moved the stock's past prices, so its contracts, which were
        loaded before it, no longer fit them. Marks those to be loaded again."""
        with self._sessions() as session:
            futures = session.execute(
                select(ContractRow.symbol, ContractRow.expiry, PastBarsRow.data)
                .join(PastBarsRow, PastBarsRow.instrument_key == ContractRow.instrument_key)
                .where(
                    ContractRow.source == SOURCE, ContractRow.kind == "FUT",
                    PastBarsRow.timeframe == Timeframe.D1.value, PastBarsRow.bars > 0,
                )
                .order_by(ContractRow.symbol)
            ).all()  # fmt: skip
        symbol, stock = None, []
        for name, expiry, data in futures:
            if name not in stocks:
                continue
            if name != symbol:
                symbol, stock = name, self._stored_days(stocks[name][0], date.min)
            begins = expiry - timedelta(days=DAYS_BEFORE_EXPIRY)
            future = [
                Candle(
                    start=datetime.fromtimestamp(t, IST), timeframe=Timeframe.D1, open=o, high=h,
                    low=low, close=c, volume=v,
                )
                for t, o, h, low, c, v, _ in unpack(data).tolist()
            ]  # fmt: skip
            if basis(future, [b for b in stock if b.start.date() >= begins]) == 1:
                continue
            self._say(f"  {name} was split since {expiry:%b %Y} was loaded; loading that again.")
            keys = select(ContractRow.instrument_key).where(
                ContractRow.source == SOURCE, ContractRow.symbol == name,
                ContractRow.expiry == expiry,
            )  # fmt: skip
            with self._sessions.begin() as session:
                session.execute(delete(PastBarsRow).where(PastBarsRow.instrument_key.in_(keys)))
                session.execute(
                    update(PastExpiryRow)
                    .where(PastExpiryRow.symbol == name, PastExpiryRow.expiry == expiry)
                    .values(done_at=None, detail={})
                )

    # The early look

    def load_early(
        self, stocks: dict[str, tuple[str, list[date]]], first: date, listed: date
    ) -> None:
        if self._early is None:
            return
        own = {s: stocks[s] for s in self._early.stocks if s in stocks}
        with self._sessions() as session:
            query = select(PastExpiryRow.symbol, PastExpiryRow.expiry).where(
                PastExpiryRow.done_at.is_(None), PastExpiryRow.symbol.in_(own),
                PastExpiryRow.expiry >= max(first, self._early.first_expiry),
                PastExpiryRow.expiry <= self._early.last_expiry,
            )  # fmt: skip
            todo = {(s, e) for s, e in session.execute(query)}
        if not todo:
            return
        self._say(f"First, for an early look: {len(todo)} stock months of {', '.join(own)}.")
        self.load_stock_prices(own, first)
        self.forget_split(own)
        # By month, not by stock: after a stop, the finished months can be tested on every stock.
        began = time.monotonic()
        for count, (symbol, expiry) in enumerate(sorted(todo, key=lambda t: t[1], reverse=True), 1):
            self.load_expiry(symbol, stocks[symbol][0], expiry, listed)
            left = (time.monotonic() - began) / count * (len(todo) - count) / 60
            self._say(
                f"  {count} of {len(todo)}: {symbol} {expiry:%b %Y}. About {left:.0f} minutes left."
            )
        self._say("The early look's options are loaded. Its test can start now.")
        self._save()

    # Step 3

    def load_contracts(
        self, stocks: dict[str, tuple[str, list[date]]], first: date, listed: date
    ) -> None:
        with self._sessions() as session:
            query = select(PastExpiryRow.symbol, PastExpiryRow.expiry).where(
                PastExpiryRow.done_at.is_(None), PastExpiryRow.expiry >= first
            )
            todo = {(s, e) for s, e in session.execute(query) if s in stocks}
        _, chosen = test_stocks(self._engine)
        tested = [s for s in chosen if s in stocks]
        others = [s for s in self._busiest(stocks) if s not in tested]
        self._say(f"Step 3 of 3: options of {len(todo)} stock months.")
        began, done = time.monotonic(), 0
        for group, name in ((tested, f"the {len(tested)} stocks of the first test"),
                            (others, "all other stocks")):  # fmt: skip
            expiries = sorted({e for s, e in todo if s in group}, reverse=True)
            for i in range(0, len(expiries), BLOCK):
                block = expiries[i : i + BLOCK]
                for symbol in group:
                    own = [e for e in block if (symbol, e) in todo]
                    for expiry in own:
                        self.load_expiry(symbol, stocks[symbol][0], expiry, listed)
                        done += 1
                    if own:
                        left = (time.monotonic() - began) / done * (len(todo) - done) / 3600
                        self._say(
                            f"  {done} of {len(todo)}: {symbol} {own[-1]:%b %Y} to "
                            f"{own[0]:%b %Y}. About {left:.0f} hours left at this speed."
                        )
                self._say(f"Loaded for {name}: expiries from {block[-1]:%d %b %Y} on.")
                self._save()

    def _busiest(self, stocks: dict[str, tuple[str, list[date]]]) -> list[str]:
        """Most rupees traded a day first, over each stock's last 20 stored days."""
        turnover = {}
        for symbol, (key, _) in stocks.items():
            bars = self._stored_days(key, date.min)[-20:]
            turnover[symbol] = median(b.close * b.volume for b in bars) if bars else 0
        return sorted(stocks, key=lambda s: (-turnover[s], s))

    def _stored_days(self, key: str, first: date, last: date | None = None) -> list[Candle]:
        query = select(CandleRow).where(
            CandleRow.instrument_key == key, CandleRow.timeframe == Timeframe.D1.value
        )
        if first > date.min:
            query = query.where(CandleRow.start >= at(first, SESSION_OPEN))
        if last is not None:
            query = query.where(CandleRow.start <= at(last, SESSION_OPEN))
        with self._sessions() as session:
            return [
                Candle(
                    start=r.start.astimezone(IST), timeframe=Timeframe.D1, open=r.open,
                    high=r.high, low=r.low, close=r.close, volume=r.volume,
                )
                for r in session.scalars(query.order_by(CandleRow.start))
            ]  # fmt: skip

    def load_expiry(self, symbol: str, share: str, expiry: date, listed: date) -> None:
        begins = expiry - timedelta(days=DAYS_BEFORE_EXPIRY)
        still_listed = expiry > listed
        if still_listed:
            contracts = self._stored_contracts(symbol, expiry, listed)
        else:
            contracts = self._past_contracts(symbol, share, expiry)
        stock = self._stored_days(share, expiry - timedelta(days=FUTURES_DAYS), expiry)
        detail: dict[str, Any] = {"contracts": len(contracts)}
        if still_listed:
            detail["still_listed"] = True
        by: Fraction | None = Fraction(1)
        futures = [c for c in contracts if c.kind == "FUT"]
        daily = None
        if futures and not still_listed:
            daily = self._fetch(
                futures[0], Timeframe.D1, expiry - timedelta(days=FUTURES_DAYS), expiry
            )
            by = basis(daily, [b for b in stock if b.start.date() >= begins])
        if by is None:
            detail["left_out"] = "The stock was split or changed while these contracts traded."
            self._leave_out(symbol, begins, expiry, detail["left_out"])
        else:
            if by != 1:
                detail["rescaled"] = str(by)
            contracts = [rescale(c, by) for c in contracts]
            if any(c.lot_size < 1 for c in contracts):
                contracts = []
            self._save_contracts(contracts, listed, still_listed)
            span = [b for b in stock if b.start.date() >= begins]
            wanted = near_strikes(contracts, span)
            loaded = traded = refused = 0
            for number, contract in enumerate(c for c in contracts if c.kind == "FUT"):
                back = expiry - timedelta(days=FUTURES_DAYS)
                self._load(contract, Timeframe.D1, back, by, daily if number == 0 else None)
                self._load(contract, Timeframe.M5, back, by)
            for contract in wanted:
                bars, problem = self._load(contract, Timeframe.M5, begins, by)
                loaded, traded = loaded + 1, traded + (bars > 0)
                refused += problem is not None
            detail |= {"options": loaded, "traded": traded, "refused": refused}
        with self._sessions.begin() as session:
            session.execute(
                update(PastExpiryRow)
                .where(PastExpiryRow.symbol == symbol, PastExpiryRow.expiry == expiry)
                .values(done_at=self._clock(), detail=detail)
            )

    def _past_contracts(self, symbol: str, share: str, expiry: date) -> list[Contract]:
        out = {}
        for kind in ("future", "option"):
            records = self._ask(
                lambda kind=kind: self._client.past_contracts(share, expiry, kind)
            )
            for record in records:
                try:
                    contract = parse(record, symbol, share, expiry)
                except (KeyError, TypeError, ValueError, ValidationError, SafetyViolation):
                    continue
                out[contract.instrument_key] = contract
        return list(out.values())

    def _stored_contracts(self, symbol: str, expiry: date, listed: date) -> list[Contract]:
        with self._sessions() as session:
            rows = session.scalars(
                select(ContractRow).where(
                    ContractRow.symbol == symbol, ContractRow.expiry == expiry,
                    ContractRow.first_seen <= listed, ContractRow.last_seen >= listed,
                )
            )  # fmt: skip
            return [
                Contract(
                    instrument_key=r.instrument_key, symbol=symbol, kind=r.kind, expiry=expiry,
                    strike=r.strike, lot_size=r.lot_size, tick_size=r.tick_size,
                    trading_symbol=r.trading_symbol,
                )
                for r in rows
            ]  # fmt: skip

    def _save_contracts(
        self, contracts: Sequence[Contract], listed: date, still_listed: bool
    ) -> None:
        if not contracts:
            return
        expiry = contracts[0].expiry
        # A month is listed on the day after the expiry three months before it.
        place = bisect_left(self._calendar, expiry)
        since = (
            self._calendar[place - 3] + timedelta(days=1)
            if place >= 3
            else expiry - timedelta(days=FUTURES_DAYS)
        )
        with self._sessions.begin() as session:
            if still_listed:
                session.execute(
                    update(ContractRow)
                    .where(
                        ContractRow.symbol == contracts[0].symbol, ContractRow.expiry == expiry,
                        ContractRow.first_seen == listed,
                    )
                    .values(first_seen=since)
                )  # fmt: skip
                return
            session.execute(
                delete(ContractRow).where(
                    ContractRow.symbol == contracts[0].symbol, ContractRow.expiry == expiry,
                    ContractRow.source == SOURCE,
                )
            )  # fmt: skip
            last = min(expiry, listed - timedelta(days=1))
            session.execute(
                insert(ContractRow),
                [
                    {
                        **c.model_dump(), "first_seen": since, "last_seen": last,
                        "source": SOURCE, "data_ts": at(last, SESSION_OPEN),
                        "received_ts": self._clock(), "status": "VALID",
                    }
                    for c in contracts
                ],
            )  # fmt: skip

    def _leave_out(self, symbol: str, first: date, last: date, reason: str) -> None:
        with self._sessions.begin() as session:
            session.execute(
                update(UniverseMember)
                .where(
                    UniverseMember.symbol == symbol, UniverseMember.source == SOURCE,
                    UniverseMember.trade_date.between(first, last),
                )
                .values(eligible=False, reason=reason)
            )  # fmt: skip

    def _load(
        self, contract: Contract, timeframe: Timeframe, first: date, by: Fraction,
        fetched: list[Candle] | None = None,
    ) -> tuple[int, str | None]:  # fmt: skip
        """Loads one contract unless that was done before. Returns its bars and any problem."""
        key = contract.instrument_key
        with self._sessions() as session:
            query = select(PastBarsRow.bars, PastBarsRow.problem).where(
                PastBarsRow.instrument_key == key, PastBarsRow.timeframe == timeframe.value
            )
            known = session.execute(query).one_or_none()
        if known is not None:
            return known.bars, known.problem
        candles, problem = fetched or [], None
        try:
            if fetched is None:
                candles = self._fetch(contract, timeframe, first, contract.expiry)
        except UpstoxAuthError:
            raise
        except UpstoxError as error:
            problem = str(error)[-200:]
        received = self._clock()
        good = {}
        for c in candles:
            # Upstox repeats the last price where nothing traded. Kept, it would look fresh.
            if not c.volume:
                continue
            if candle_problem(key, c, known_at(key, c.start, timeframe), received) is None:
                good[c.start] = c if by == 1 else _rescale_bar(c, float(by))
        with self._sessions.begin() as session:
            session.add(
                PastBarsRow(
                    instrument_key=key, timeframe=timeframe.value, bars=len(good),
                    data=pack(list(good.values())), problem=problem, received_ts=received,
                )  # fmt: skip
            )
        return len(good), problem

    # Requests

    def _fetch(
        self, contract: Contract, timeframe: Timeframe, first: date, last: date
    ) -> list[Candle]:
        """An open interest of 0 becomes unknown: old answers have it where it cannot be true."""
        last = min(last, self.today - timedelta(days=1))
        if timeframe is Timeframe.D1:
            bars = self._range(contract, timeframe, first, last)
        elif self._whole:
            bars = self._range(contract, timeframe, first, last)
        else:
            bars, start = [], first
            while start <= last:
                bars += self._range(contract, timeframe, start, min(start + CHUNK, last))
                start += CHUNK + timedelta(days=1)
            if self._whole is None and len({b.start.date() for b in bars}) > 25:
                self._whole = self._same_in_one(contract, first, last, bars)
        return [b if b.oi else b.model_copy(update={"oi": None}) for b in bars]

    def _same_in_one(
        self, contract: Contract, first: date, last: date, bars: Sequence[Candle]
    ) -> bool:
        """Upstox does not say how long a range may be, so compare once with a long one."""
        try:
            return self._range(contract, Timeframe.M5, first, last) == list(bars)
        except (UpstoxAuthError, UpstoxUnavailable):
            raise
        except UpstoxError:
            return False

    def _range(
        self, contract: Contract, timeframe: Timeframe, first: date, last: date
    ) -> list[Candle]:
        key = contract.instrument_key
        if contract.expiry >= self.today:
            return self._ask(lambda: self._client.history(key, timeframe, first, last))
        if key.count("|") == 1:  # Listed when it was stored, and expired since.
            key = f"{key}|{contract.expiry:%d-%m-%Y}"
        return self._ask(lambda: self._client.past_candles(key, timeframe, first, last))

    def _ask[T](self, request: Callable[[], T]) -> T:
        """Waits for the connection to come back, as after the laptop was closed."""
        left = self._battery()
        if left is not None and left <= LOW_BATTERY:
            raise Stopped(f"The battery is at {left}%. Plug the laptop in and start this again.")
        if shutil.disk_usage(Path(".")).free < LOW_DISK:
            raise Stopped("Less than 3 GB is free on this disk. Free some space, then go on.")
        for attempt in range(WAITS):
            try:
                return request()
            except UpstoxUnavailable as error:
                if attempt == 0:
                    self._say(f"  Upstox does not answer ({error}). Waiting for it.")
                self._sleep(WAIT_SECONDS)
        raise Stopped("Upstox did not answer for half an hour. Start this again later.")
