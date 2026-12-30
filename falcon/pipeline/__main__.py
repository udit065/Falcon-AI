"""The scanner from the command line. It ranks stocks; there is nothing here that can trade.

    python -m falcon.pipeline scan                 every stock in the stored list
    python -m falcon.pipeline scan RELIANCE TCS    only these
    python -m falcon.pipeline scan --demo          made-up stocks, no token or data needed
    python -m falcon.pipeline account              the paper account and its risk
    python -m falcon.pipeline halt "why"           emergency stop: no new trades
    python -m falcon.pipeline resume "why"         end the emergency stop
    python -m falcon.pipeline trade                paper trading; leave it running
    python -m falcon.pipeline trade --demo         one made-up week, no token or data needed
    python -m falcon.pipeline trades               open and closed paper trades

It reads what `falcon.universe refresh` and `falcon.data` have stored. Scanning again within
the same five minutes replaces that scan.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import datetime

from falcon.contracts import Decision, OptionType
from falcon.core.clock import IST, now
from falcon.core.config import load_env
from falcon.core.db import create_all, make_engine
from falcon.core.registry import engines
from falcon.core.safety import assert_paper_only
from falcon.data.config import load as load_data_config
from falcon.data.market import DbMarketData
from falcon.decision import DecisionEngine
from falcon.pipeline import account, desk, workers
from falcon.pipeline.config import load
from falcon.pipeline.demo import DemoMarket
from falcon.pipeline.scan import Row, Scanner, ScanResult, scan_time
from falcon.pipeline.store import ScanStore
from falcon.probability import ProbabilityEngine
from falcon.strikes import SELECTOR
from falcon.traps import DETECTOR
from falcon.universe import StoredUniverse


def _moment(text: str) -> datetime:
    value = datetime.fromisoformat(text)
    return value if value.tzinfo else value.replace(tzinfo=IST)


def table(rows: Sequence[Row]) -> str:
    lines = [
        f"{'#':>3}  {'Stock':<12} {'Result':<9} {'Side':<5} {'Score':>5} {'Other':>5} "
        f"{'Data':>5}  Why"
    ]
    for i, row in enumerate(rows, 1):
        r, signal = row.rating, row.signal
        side = f"{r.direction or '-'}"
        why = signal.reasons[0]
        if signal.plan and signal.decision is not Decision.NO_TRADE:
            p = signal.plan
            why = (
                f"{p.contract.trading_symbol}: entry {p.entry_low:.2f}-{p.entry_high:.2f}, "
                f"stop {p.stop_loss:.2f}, targets {p.target1:.2f}/{p.target2:.2f}/{p.target3:.2f}"
            )
        lines.append(
            f"{i:>3}  {signal.symbol:<12} {signal.decision:<9} {side:<5} {r.score:>5.1f} "
            f"{r.score - r.lead:>5.1f} {r.coverage:>4.0f}%  {why}"
        )
    return "\n".join(lines)


def report(result: ScanResult, top: int) -> str:
    rows = result.ranked()
    shown = rows if top == 0 else rows[:top]
    counts = Counter(row.signal.decision for row in rows)
    buys = counts[Decision.BUY_CE] + counts[Decision.BUY_PE]
    sides = Counter(r.rating.direction for r in rows if r.signal.decision is Decision.WATCH)
    out = [
        f"Scan of {result.as_of.astimezone(IST):%d %b %Y %H:%M} IST: {len(rows)} stocks, "
        f"{buys} BUY, "
        f"{counts[Decision.WATCH]} WATCH ({sides[OptionType.CE]} CE, {sides[OptionType.PE]} PE), "
        f"{counts[Decision.NO_TRADE]} NO TRADE.",
        table(shown),
    ]
    if len(shown) < len(rows):
        out.append(f"{len(rows) - len(shown)} more; use --top 0 to see all.")
    out.append(
        "Score ranks the evidence out of 100. It is not a chance of profit, and WATCH is not a "
        "buy signal."
    )
    for name, count in result.failed_engines.items():
        out.append(f"PROBLEM: {name} failed on {count} stocks; the log has the reason.")
    for symbol, why in result.failed_stocks.items():
        out.append(f"PROBLEM: {symbol} was not scanned ({why}).")
    return "\n".join(out)


def _progress(done: int, total: int) -> None:
    if done % 25 == 0 and done < total:
        print(f"{done} of {total} stocks", file=sys.stderr)


def _account(options: argparse.Namespace) -> int:
    engine = make_engine()
    try:
        create_all(engine)
        if options.command == "halt":
            return account.halt(engine, now(), options.reason)
        if options.command == "resume":
            return account.resume(engine, now(), options.reason, options.accept_drawdown)
        return account.show(engine, now())
    finally:
        engine.dispose()


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m falcon.pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    scan = commands.add_parser("scan")
    scan.add_argument("symbols", nargs="*", type=str.upper, metavar="SYMBOL")
    scan.add_argument("--at", type=_moment, help="a past time, such as 2026-12-28T11:00 (IST)")
    scan.add_argument("--top", type=int, default=25, help="lines to show; 0 shows all")
    scan.add_argument("--demo", action="store_true", help="made-up stocks, nothing is kept")
    commands.add_parser("account")
    commands.add_parser("halt").add_argument("reason")
    resume = commands.add_parser("resume")
    resume.add_argument("reason")
    resume.add_argument(
        "--accept-drawdown", action="store_true",
        help="go on after the drawdown limit: the peak is measured afresh from now",
    )  # fmt: skip
    trade = commands.add_parser("trade")
    trade.add_argument("--once", action="store_true", help="one check, then stop")
    trade.add_argument("--demo", action="store_true", help="made-up signals, nothing is kept")
    commands.add_parser("trades")
    options = parser.parse_args(arguments)
    load_env()
    assert_paper_only()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    if options.command == "trade":
        return desk.demo() if options.demo else desk.trade(options.once)
    if options.command == "trades":
        return desk.trades()
    if options.command != "scan":
        return _account(options)
    if options.at and options.at > now():
        parser.error("--at is in the future.")

    # The demo never touches the real database.
    engine = make_engine("sqlite://" if options.demo else None)
    try:
        create_all(engine)
        if options.demo:
            data = universe = DemoMarket.sample()
            as_of = scan_time(options.at or data.end)
            print("DEMO: these stocks and prices are made up.")
        else:
            data = DbMarketData(engine, load_data_config())
            universe = StoredUniverse(engine)
            as_of = scan_time(options.at or now())
        stocks = universe.stocks(as_of.astimezone(IST).date())
        if not stocks:
            print(
                "No recent stock list is stored for that day. Run `python -m falcon.universe "
                "refresh` first.",
                file=sys.stderr,
            )
            return 2
        if options.symbols:
            unknown = set(options.symbols) - {s.symbol for s in stocks}
            if unknown:
                print(f"Not in the F&O stock list: {', '.join(sorted(unknown))}", file=sys.stderr)
                return 2
            stocks = [s for s in stocks if s.symbol in options.symbols]
        config = load()
        decider = DecisionEngine(
            SELECTOR, DETECTOR, risk=account.AccountGate(engine, data),
            probability=ProbabilityEngine(),
        )  # fmt: skip
        scanner = Scanner(data, universe, engines(), decider, ScanStore(engine), config)
        size = 1 if options.demo else workers.count(config.workers, len(stocks))
        if size == 1:
            result = scanner.run(as_of, stocks, _progress)
        else:
            with workers.pool(size, engine.url.render_as_string(hide_password=False)) as pool:
                result = scanner.run(as_of, stocks, _progress, pool)
        print(report(result, options.top))
        return 1 if result.failed_stocks or result.failed_engines else 0
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
