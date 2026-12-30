"""Backtests from the command line. Nothing here can trade.

    python -m falcon.backtest run --from 2026-07-01 --to 2026-12-24
    python -m falcon.backtest run --from 2026-12-01 RELIANCE TCS   only these stocks
    python -m falcon.backtest run --demo                           made-up stocks, no data needed
    python -m falcon.backtest options --from 2026-11-15 RELIANCE   load listed options' history

A run writes report.md and report.json to var/backtests. It can be stopped and started
again. Keep the reports private: Upstox does not allow its data to be shown to others.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, timedelta
from pathlib import Path

from falcon.backtest import report as reports
from falcon.backtest import runner
from falcon.backtest.collect import Collector, trading_days
from falcon.backtest.config import load
from falcon.backtest.demo import demo_market
from falcon.backtest.market import GuardedMarket
from falcon.backtest.validate import validate
from falcon.contracts import Stock
from falcon.core.clock import IST, now
from falcon.core.config import database_url, load_env
from falcon.core.db import create_all, make_engine
from falcon.core.registry import engines
from falcon.core.safety import assert_paper_only
from falcon.strikes import SELECTOR
from falcon.traps import DETECTOR


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m falcon.backtest")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "options"):
        command = commands.add_parser(name)
        command.add_argument("symbols", nargs="*", type=str.upper, metavar="SYMBOL")
        command.add_argument("--from", dest="first", type=date.fromisoformat)
        if name == "run":
            command.add_argument("--to", dest="last", type=date.fromisoformat)
            command.add_argument("--demo", action="store_true", help="made-up stocks")
            command.add_argument("--workers", type=int, default=0, help="0 is automatic")
            command.add_argument("--out", type=Path, default=Path("var/backtests"))
            command.add_argument(
                "--assume-universe", action="store_true",
                help="use the oldest stored stock list for earlier days; the result is biased",
            )  # fmt: skip
    options = parser.parse_args(arguments)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    load_env()
    assert_paper_only()
    if not getattr(options, "demo", False) and options.first is None:
        parser.error("--from is needed")
    try:
        if options.command == "options":
            return _options(options)
        return _demo(options) if options.demo else _run(options)
    except KeyboardInterrupt:
        print("Stopped. Finished days are kept.", file=sys.stderr)
        return 130


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def _finish(setups, days, cfg, out: Path) -> int:
    if not setups:
        print("Nothing to test: no stock had both a stock list and prices on these days.")
        return 1
    _say(f"Validating {len(setups)} setups.")
    found = reports.build(setups, days, cfg, validate(setups, days, cfg))
    page = reports.write(found, runner.run_folder(out, now()))
    print(reports.markdown(found).split("## Does each")[0])
    print(f"Full report: {page}")
    return 0


def _demo(options) -> int:
    cfg = load()
    market, universe = demo_market()
    guarded = GuardedMarket(market)
    stocks = universe.stocks(market.end.date())
    calendar = trading_days(guarded, stocks, date(2026, 1, 1), market.end.date())
    days = [d for d in calendar if options.first is None or d >= options.first][-8:]
    collector = Collector(guarded, universe, engines(), SELECTOR, cfg, DETECTOR)
    setups = []
    for day in days:
        setups += collector.day(day, calendar)
        _say(f"{day}: {len(setups)} setups so far")
    return _finish(setups, days, cfg, options.out)


def _run(options) -> int:
    cfg = load()
    url = database_url()
    engine = make_engine(url)
    create_all(engine)
    today = now().astimezone(IST).date()
    last = min(options.last or today, today)
    market, universe = runner.open_market(engine, cfg, options.assume_universe)
    probe: dict[str, Stock] = {}
    for back in range(0, (last - options.first).days + 1, 7):
        for stock in universe.stocks(last - timedelta(days=back)):
            if not options.symbols or stock.symbol in options.symbols:
                probe.setdefault(stock.symbol, stock)
    # Trades may end after the last tested day, so the calendar goes on to today.
    calendar = trading_days(market, list(probe.values()), options.first, today)
    wanted = [d for d in calendar if d <= last]
    days = [d for d in wanted if universe.stocks(d)]
    engine.dispose()
    if len(days) < len(wanted):
        _say(f"{len(wanted) - len(days)} days left out: no stock list was stored for them.")
    if not days:
        print("No stored stock list or prices for these days. See the README.")
        return 1
    setups = runner.collect(
        url, days, calendar, options.out / "cache", symbols=tuple(options.symbols) or None,
        assume_universe=options.assume_universe, workers=options.workers, report=_say,
    )  # fmt: skip
    return _finish(setups, days, cfg, options.out)


def _options(options) -> int:
    from falcon.backtest.options import load_options
    from falcon.data.__main__ import App
    from falcon.data.market import DbMarketData
    from falcon.data.upstox import UpstoxError
    from falcon.universe import StoredUniverse

    app = App()
    try:
        universe = StoredUniverse(app.engine)
        stocks = [
            s
            for s in universe.stocks(now().astimezone(IST).date())
            if not options.symbols or s.symbol in options.symbols
        ]
        if not stocks:
            print("No such stock in the stored list; run `python -m falcon.universe refresh`.")
            return 2
        data = DbMarketData(app.engine, app.config)
        failed = load_options(stocks, options.first, data, universe, app.history)
        if failed:
            print(f"{len(failed)} failed: {', '.join(failed[:10])}")
        return 1 if failed else 0
    except UpstoxError as error:
        print(error, file=sys.stderr)
        return 2
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
