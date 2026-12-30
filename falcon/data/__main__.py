"""Market data from the command line. Reads only; there is nothing here that can trade.

    python -m falcon.data check                    one stock from Upstox, to test the token
    python -m falcon.data history [KEY ...]        load or update candle history
    python -m falcon.data live [KEY ...]           live feed and option chains until 15:46

Without instrument keys, `history` and `live` use the stocks and futures that the
universe engine has stored, and the context indices in config/data.yaml.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import date, time, timedelta

from sqlalchemy import func, select

from falcon.contracts import Contract, Decision, Timeframe
from falcon.core.clock import IST, now
from falcon.core.config import load_env
from falcon.core.db import Contract as ContractRow
from falcon.core.db import (
    PositionRow,
    SignalRow,
    UniverseMember,
    create_all,
    make_engine,
    session_factory,
)
from falcon.core.safety import assert_paper_only
from falcon.data.config import load
from falcon.data.feed import LiveFeed
from falcon.data.history import History
from falcon.data.market import DbMarketData
from falcon.data.quality import Issue, QualityLog
from falcon.data.sessions import at, market_open
from falcon.data.store import Store
from falcon.data.upstox import CHAIN, UpstoxAuthError, UpstoxClient, UpstoxError

CHECK_KEY = "NSE_EQ|INE002A01018"  # Reliance Industries
STOP_AT = time(15, 46)


class App:
    def __init__(self, live: bool = False) -> None:
        self.config = load()
        self.engine = make_engine()
        create_all(self.engine)
        self.log = QualityLog(session_factory(self.engine))
        self.store = Store(self.engine, self.config, self.log)
        self.client = UpstoxClient(self.config, self.log, live=live)
        self.history = History(self.client, self.store, self.config, self.log)

    def close(self) -> None:
        self.log.flush()
        self.client.close()
        self.engine.dispose()

    def stocks(self) -> dict[str, str]:
        """Symbol to instrument key, from the newest stored universe."""
        with self.store.sessions() as session:
            newest = select(func.max(UniverseMember.trade_date)).scalar_subquery()
            return dict(
                session.execute(
                    select(UniverseMember.symbol, UniverseMember.instrument_key).where(
                        UniverseMember.trade_date == newest, UniverseMember.eligible
                    )
                ).all()
            )

    def contracts(self) -> list[ContractRow]:
        with self.store.sessions() as session:
            return list(
                session.scalars(
                    select(ContractRow)
                    .where(ContractRow.expiry >= now().date())
                    .order_by(ContractRow.expiry)
                )
            )

    def default_keys(self) -> list[str]:
        """Every stock, with its two nearest futures, and the indices used as context."""
        stocks = self.stocks()
        if not stocks:
            return []
        futures: dict[str, list[str]] = {}
        for row in self.contracts():
            if row.kind == "FUT" and row.symbol in stocks:
                futures.setdefault(row.symbol, []).append(row.instrument_key)
        contracts = (k for keys in futures.values() for k in keys[:2])
        return [*self.config.context_indices, *stocks.values(), *contracts]

    def paper_options(self) -> list[tuple[str, str, date]]:
        """Key, stock and expiry of each option held on paper or named by a valid BUY signal.

        Their stops and entries need a live price; the option chains are minutes old.
        """
        moment = now()
        buys = (Decision.BUY_CE.value, Decision.BUY_PE.value)
        with self.store.sessions() as session:
            held = session.execute(
                select(PositionRow.instrument_key, PositionRow.symbol, PositionRow.expiry).where(
                    PositionRow.quantity_open > 0, PositionRow.expiry >= moment.date()
                )
            ).all()
            signals = session.scalars(
                select(SignalRow.payload).where(
                    SignalRow.decision.in_(buys), SignalRow.expires_at > moment
                )
            ).all()
        wanted = [p["plan"]["contract"] for p in signals if p.get("plan")]
        return [
            *((r.instrument_key, r.symbol, r.expiry) for r in held),
            *((c["instrument_key"], c["symbol"], date.fromisoformat(c["expiry"])) for c in wanted),
        ]

    def refresh_chains(self) -> int:
        """The nearest expiry of every stock, the next one when that is close, and those of the
        options held. One failure does not stop the others."""
        stocks = self.stocks()
        held = {(symbol, expiry) for _, symbol, expiry in self.paper_options()}
        soon = now().date() + timedelta(days=self.config.next_chain_days)
        expiries: dict[str, list[date]] = {}
        chains: dict[tuple[str, date], dict[str, Contract]] = {}
        for row in self.contracts():  # In order of expiry.
            if row.kind == "FUT" or row.symbol not in stocks:
                continue
            known = expiries.setdefault(row.symbol, [])
            if row.expiry not in known:
                wanted = not known or (len(known) == 1 and known[0] <= soon)
                if not wanted and (row.symbol, row.expiry) not in held:
                    continue
                known.append(row.expiry)
            found = chains.setdefault((row.symbol, row.expiry), {})
            found[row.instrument_key] = Contract(
                instrument_key=row.instrument_key, symbol=row.symbol, kind=row.kind,
                expiry=row.expiry, strike=row.strike, lot_size=row.lot_size,
                tick_size=row.tick_size, trading_symbol=row.trading_symbol,
            )  # fmt: skip
        saved = 0
        for (symbol, expiry), contracts in chains.items():
            try:
                chain = self.client.chain(symbol, stocks[symbol], expiry, contracts)
            except UpstoxAuthError:
                raise
            except UpstoxError:
                continue
            if chain is None:
                self.log.add(Issue.INVALID, CHAIN, f"{symbol} {expiry}", why="empty")
            else:
                saved += self.store.save_chain(chain).new
        return saved


def check(app: App) -> int:
    today = now().date()
    good = True
    for timeframe, days in ((Timeframe.D1, 30), (Timeframe.M5, 7)):
        bars = app.client.history(
            CHECK_KEY, timeframe, today - timedelta(days=days), today - timedelta(days=1)
        )
        saved = app.store.save_candles(CHECK_KEY, bars, "upstox-history")
        good = good and bool(bars) and not saved.rejected
        print(f"{timeframe} history: {len(bars)} bars, {saved.rejected} with errors")
        if bars:
            print(f"  newest: {bars[-1].start:%d %b %Y %H:%M}, close {bars[-1].close}")
    quote = app.client.quotes([CHECK_KEY]).get(CHECK_KEY)
    good = good and quote is not None
    print(f"quote: {quote.ltp if quote else 'none'}")
    hours = DbMarketData(app.engine, app.config).candles(CHECK_KEY, Timeframe.H1, now(), 7)
    good = good and len(hours) == 7
    print(f"1-hour bars built from 5-minute bars: {len(hours)} of 7")
    app.client.feed_url()
    print("live feed: allowed")
    print("All good." if good else "Something is missing; see the lines above.")
    return 0 if good else 1


async def live(app: App, keys: list[str]) -> None:
    stop = asyncio.Event()
    feed = LiveFeed(app.client, app.store, app.history, app.config, app.log, keys)

    async def chains() -> None:
        while not stop.is_set():
            if market_open(now()):
                count = await asyncio.to_thread(app.refresh_chains)
                print(f"{now():%H:%M} option chains saved: {count}")
            try:
                await asyncio.wait_for(stop.wait(), app.config.chain_refresh_seconds)
            except TimeoutError:
                pass

    async def paper() -> None:
        """Follow an option from its BUY signal on, so that its stop is checked in time."""
        while not stop.is_set():
            try:
                options = await asyncio.to_thread(app.paper_options)
                feed.follow(key for key, _, _ in options)
            except Exception as error:  # The next round tries again.
                print(f"{now():%H:%M} paper options not read: {error!r}", file=sys.stderr)
            try:
                await asyncio.wait_for(stop.wait(), 10)
            except TimeoutError:
                pass

    async def closing_time() -> None:
        end = at(now().astimezone(IST).date(), STOP_AT)
        while not stop.is_set() and now() < end:
            try:
                await asyncio.wait_for(stop.wait(), 5)
            except TimeoutError:
                pass
        stop.set()

    try:
        async with asyncio.TaskGroup() as group:
            for job in (feed.run(stop), chains(), paper(), closing_time()):
                group.create_task(job)
    except* UpstoxAuthError as group_error:
        raise group_error.exceptions[0] from None


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m falcon.data")
    parser.add_argument("command", choices=("check", "history", "live"))
    parser.add_argument("keys", nargs="*", metavar="KEY", help="such as NSE_EQ|INE002A01018")
    options = parser.parse_args(arguments)
    load_env()
    assert_paper_only()
    app = App(live=options.command == "live")
    try:
        if options.command == "check":
            return check(app)
        keys = options.keys or app.default_keys()
        if not keys:
            print("No instruments: give a key, or run the universe engine first.", file=sys.stderr)
            return 2
        if options.command == "live":
            asyncio.run(live(app, keys))
            return 0
        failed = app.history.update_all(keys, print)
        print(f"{len(keys) - len(failed)} of {len(keys)} instruments updated without an error.")
        if app.history.incomplete:
            print(f"{len(app.history.incomplete)} still lack 5-minute prices for some days.")
        return 1 if failed else 0
    except UpstoxError as error:
        print(error, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
