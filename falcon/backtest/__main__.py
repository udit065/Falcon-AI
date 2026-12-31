"""Backtests from the command line. Nothing here can trade.

    python -m falcon.backtest run --from 2026-07-01 --to 2026-12-24
    python -m falcon.backtest run --from 2026-12-01 RELIANCE TCS   only these stocks
    python -m falcon.backtest run --from 2024-10-04 --test-stocks  the 50 stocks chosen beforehand
    python -m falcon.backtest run --demo                           made-up stocks, no data needed
    python -m falcon.backtest options --from 2026-11-15 RELIANCE   load listed options' history
    python -m falcon.backtest past                                 stock lists, options since 2024
    python -m falcon.backtest backup                               copy those to private GitHub
    python -m falcon.backtest restore                              and load them back from it

A run writes report.md and report.json to var/backtests. It can be stopped and started
again. Keep the reports private: Upstox does not allow its data to be shown to others.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import date
from html import escape
from pathlib import Path

from falcon.backtest import report as reports
from falcon.backtest import runner
from falcon.backtest.collect import Collector, trading_days
from falcon.backtest.config import load
from falcon.backtest.demo import demo_market
from falcon.backtest.market import GuardedMarket
from falcon.backtest.validate import validate
from falcon.core.clock import IST, now
from falcon.core.config import load_env, secret
from falcon.core.registry import engines
from falcon.core.safety import assert_paper_only
from falcon.data.token import FIX, token_warning
from falcon.strikes import SELECTOR
from falcon.telegram.client import TelegramError, own_chat
from falcon.traps import DETECTOR

STOPPED = "PROBLEM: loading past prices has stopped. What is loaded is kept."


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m falcon.backtest")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "options", "past", "backup", "restore"):
        command = commands.add_parser(name)
        if name in ("backup", "restore"):
            continue
        if name != "past":
            command.add_argument("symbols", nargs="*", type=str.upper, metavar="SYMBOL")
        command.add_argument("--from", dest="first", type=date.fromisoformat)
        if name == "run":
            command.add_argument("--to", dest="last", type=date.fromisoformat)
            command.add_argument("--demo", action="store_true", help="made-up stocks")
            command.add_argument(
                "--test-stocks", action="store_true",
                help="the stocks most traded before the first past day, which `past` loads first",
            )  # fmt: skip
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
    if options.command == "past":
        return _past(options)
    if options.command in ("backup", "restore"):
        return _copy(options.command)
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


def _finish(setups, days, cfg, out: Path, picked: bool = False, scope: str | None = None) -> int:
    if not setups:
        print("Nothing to test: no stock had both a stock list and prices on these days.")
        return 1
    _say(f"Validating {len(setups)} setups.")
    found = reports.build(setups, days, cfg, validate(setups, days, cfg, picked), scope)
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
    symbols, scope = options.symbols, None
    if options.test_stocks:
        if symbols:
            print("Give either --test-stocks or names, not both.")
            return 2
        chosen_on, symbols = runner.chosen_beforehand()
        if not symbols or options.first < chosen_on:
            print(f"--test-stocks needs `past` first, and a --from of {chosen_on} or later.")
            return 2
        scope = (
            f"Tested on the {len(symbols)} stocks that were traded most before {chosen_on:%d %b %Y}"
            ". It says nothing about other stocks."
        )
    setups, days = runner.stored_setups(
        options.first, options.last, options.out / "cache", symbols=symbols,
        assume_universe=options.assume_universe, workers=options.workers, report=_say,
    )  # fmt: skip
    if not days:
        print("No stored stock list or prices for these days. See the README.")
        return 1
    return _finish(setups, days, load(), options.out, bool(options.symbols), scope)


def _past(options) -> int:
    """Runs the download. If an error stops it, that is said here and on the owner's phone."""
    from falcon.backtest.past import Stopped
    from falcon.data.upstox import UpstoxAuthError, UpstoxError
    from falcon.start.processes import only_one
    from falcon.universe.instruments import UniverseError

    lock = only_one(Path("var") / "past.lock")
    if lock is None:
        print("This download is already running in another window.")
        return 2
    try:
        _warn_of_token()
        return _download(options)
    except KeyboardInterrupt:
        print("Stopped. What is loaded is kept.")
        return 130
    except (Stopped, UpstoxError, UniverseError) as error:
        why = f"{error} {FIX}" if isinstance(error, UpstoxAuthError) else str(error)
        print(f"\n{why}", flush=True)
        _tell_owner(f"{STOPPED} {why}")
        return 2
    except Exception as error:  # Its text could hold anything, so only its kind is sent.
        print(f"\nPROBLEM: {type(error).__name__}", flush=True)
        _tell_owner(f"{STOPPED} The reason is a fault in Falcon ({type(error).__name__}); its "
                    "window shows more.")  # fmt: skip
        raise
    finally:
        lock.close()


def _warn_of_token() -> None:
    """If the token has ended, the message about the stop follows at once, so none is sent here."""
    from falcon.start.day import Done

    moment = now().astimezone(IST)
    found = token_warning(secret("UPSTOX_ANALYTICS_TOKEN"), moment)
    if found is None:
        return
    ended, text = found
    print(f"{text}\n", flush=True)
    # A file of its own: the main window keeps its own in memory and would overwrite this.
    done = Done(Path("var") / "past.json")
    if not ended and done["token"] != moment.date() and _tell_owner(text):
        done["token"] = moment.date()


def _tell_owner(text: str) -> bool:
    """Sends one Telegram message. Never raises, so that the error it tells of is not hidden."""
    try:
        phone = own_chat()
        if phone is None:
            return False
        try:
            for wait in (5, 15, None):
                try:
                    phone.send(f"<b>Falcon AI</b>\n{escape(text)}")
                    return True
                except TelegramError as error:
                    if error.final or wait is None:
                        print(f"This was not sent to your phone: {error}", flush=True)
                        return False
                time.sleep(wait)
        finally:
            phone.close()
    except Exception as error:
        print(f"This was not sent to your phone: {type(error).__name__}", flush=True)
    return False


def _download(options) -> int:
    from falcon.backtest.backup import SETTING, Backup, BackupError
    from falcon.backtest.past import EARLIEST, PastLoader
    from falcon.data.__main__ import App
    from falcon.data.history import History
    from falcon.start.processes import battery, stay_awake
    from falcon.universe.config import load as load_universe
    from falcon.universe.instruments import download

    app = App()

    def history(days: int) -> History:
        longer = app.config.model_copy(
            update={
                "five_minute_history_days": max(days, app.config.five_minute_history_days),
                "daily_history_days": max(days + 365, app.config.daily_history_days),
            }
        )
        return History(app.client, app.store, longer, app.log)

    def say(text: str) -> None:
        print(f"{now().astimezone(IST):%H:%M}  {text}", flush=True)
        app.log.flush()

    def save() -> None:
        """A backup that fails must not stop the download."""
        repo = secret(SETTING)
        if repo is None:
            return
        try:
            Backup(app.engine, repo, say=say).run()
        except (BackupError, OSError) as error:
            say(f"The backup did not work, the download goes on: {error}")

    print("Loading past prices. Close this window or press Ctrl+C to stop; what is loaded is kept,")
    print("and it goes on from there next time. Live prices and scans come first.\n")
    stay_awake(True)
    try:
        loader = PastLoader(
            app.engine, app.client, history, app.config.context_indices, say=say, battery=battery,
            save=save, early=load().early_look,
        )  # fmt: skip
        loader.run(options.first or EARLIEST, lambda: download(load_universe()).content)
        print("\nEverything is loaded.")
        return 0
    finally:
        stay_awake(False)
        app.close()


def _copy(command: str) -> int:
    from falcon.backtest.backup import SETTING, Backup, BackupError, restore
    from falcon.data.__main__ import App
    from falcon.start.processes import only_one

    repo = secret(SETTING)
    if repo is None:
        print(f"Add a line such as {SETTING}=name/falcon-data to .env first.")
        return 2
    lock = only_one(Path("var") / "past.lock")
    if lock is None:
        print("The download is running in another window. It makes the backup by itself.")
        return 2
    app = App()
    try:
        if command == "backup":
            Backup(app.engine, repo).run()
        else:
            restore(app.engine, repo)
        return 0
    except KeyboardInterrupt:
        print("Stopped. What was copied is kept.")
        return 130
    except (BackupError, OSError) as error:
        print(error)
        return 2
    finally:
        app.close()
        lock.close()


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
