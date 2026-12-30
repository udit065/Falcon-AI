"""Company events from the command line. Reads only; there is nothing here that can trade.

    python -m falcon.events refresh [SYMBOL ...]     look up corporate actions, once a day
    python -m falcon.events calendar [--days 14]     what is coming, and for which stocks
    python -m falcon.events add results TCS --date 2027-01-11 --url https://...
    python -m falcon.events add order_win LT --text "Rs 5,000 crore order" --url https://...
    python -m falcon.events remove TCS "results|2027-01-11"

`add` is for what no permitted source has: board meetings, dates of results, and disclosures
you have read yourself. With --url it counts as verified. Use --good or --bad where the type
alone does not say which it is.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date

from falcon.contracts import ExternalItem, Provenance, Stock
from falcon.core.clock import IST, now
from falcon.core.config import load_env
from falcon.core.safety import assert_paper_only
from falcon.data.__main__ import App
from falcon.data.external import ExternalStore
from falcon.data.market import DbMarketData
from falcon.data.quality import Issue
from falcon.data.upstox import UpstoxError
from falcon.events import upstox
from falcon.events.calendar import ANNOUNCEMENTS, outlook
from falcon.events.config import load
from falcon.events.kinds import USUAL, EventType
from falcon.fundamentals.__main__ import each_stock

DATED = (EventType.RESULTS, EventType.BOARD_MEETING)


def _refresh(app: App, symbols: list[str]) -> int:
    store, data = _store(app), DbMarketData(app.engine, app.config)

    def work(stock: Stock) -> None:
        def bad(what: str) -> None:
            app.log.add(Issue.INVALID, upstox.SOURCE, stock.symbol, what=what[:100])

        if gone := upstox.refresh(stock, app.client, store, data, now(), bad):
            print(f"{stock.symbol}: {gone} coming events are no longer listed")

    return each_stock(app, symbols, work)


def _store(app: App) -> ExternalStore:
    return ExternalStore(app.engine, app.config, app.log)


def _add(app: App, options: argparse.Namespace) -> int:
    stocks = app.stocks()
    symbols = sorted({s.upper() for s in options.symbols})
    if unknown := [s for s in symbols if s not in stocks]:
        print(f"Not in the F&O stock list: {', '.join(unknown)}", file=sys.stderr)
        return 2
    if options.type in DATED and options.date is None:
        print(f"{options.type.label} needs --date.", file=sys.stderr)
        return 2
    at = now()
    sign = 1 if options.good else -1 if options.bad else USUAL.get(options.type, 0)
    key = f"{options.type}|{options.date or at.astimezone(IST).date()}"
    if options.type not in DATED and options.text:
        key += f"|{options.text[:40]}"
    for symbol in symbols:
        item = ExternalItem(
            kind=ANNOUNCEMENTS, key=key, symbol=symbol, disclosed=bool(options.url),
            url=options.url,
            payload={
                "type": options.type.value, "date": options.date and str(options.date),
                "text": options.text, "sign": sign, "verified": bool(options.url),
            },
            provenance=Provenance(source="owner", data_ts=at, received_ts=at),
        )  # fmt: skip
        _store(app).save(ANNOUNCEMENTS, symbol, [item])
        print(f"Saved for {symbol}: {key}")
    return 0


def _calendar(app: App, days: int) -> int:
    data, cfg, at = DbMarketData(app.engine, app.config), load(), now()
    lines, incomplete = [], []
    for symbol, key in app.stocks().items():
        found = outlook(Stock(symbol=symbol, instrument_key=key), at, data, cfg, days)
        lines += [(e.on, f"{e.name}", symbol) for _, e in found.events]
        if found.gaps:
            incomplete.append(symbol)
    grouped: dict[tuple[date, str], list[str]] = {}
    for on, name, symbol in sorted(lines):
        grouped.setdefault((on, name), []).append(symbol)
    for (on, name), symbols in grouped.items():
        print(f"{on:%a %d %b %Y}  {name:<14} {', '.join(symbols)}")
    print(f"{len(lines)} known events in the next {days} days.")
    if incomplete:
        print(
            f"For {len(incomplete)} stocks an event may be missing, mostly a results date: "
            f"{', '.join(incomplete[:10])}{' ...' if len(incomplete) > 10 else ''}"
        )
    return 0


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m falcon.events")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("refresh").add_argument("symbols", nargs="*", type=str.upper)
    commands.add_parser("calendar").add_argument("--days", type=int, default=14)
    add = commands.add_parser("add")
    add.add_argument("type", type=EventType, metavar="TYPE", help=", ".join(EventType))
    add.add_argument("symbols", nargs="+", metavar="SYMBOL")
    add.add_argument("--date", type=date.fromisoformat, help="such as 2027-01-11")
    add.add_argument("--text", default="")
    add.add_argument("--url", help="where it was disclosed")
    side = add.add_mutually_exclusive_group()
    side.add_argument("--good", action="store_true")
    side.add_argument("--bad", action="store_true")
    remove = commands.add_parser("remove")
    remove.add_argument("symbol", type=str.upper)
    remove.add_argument("key", help="as `add` printed it")
    options = parser.parse_args(arguments)
    load_env()
    assert_paper_only()
    app = App()
    try:
        if options.command == "refresh":
            return _refresh(app, options.symbols)
        if options.command == "calendar":
            return _calendar(app, options.days)
        if options.command == "add":
            return _add(app, options)
        gone = _store(app).withdraw(ANNOUNCEMENTS, options.symbol, [options.key])
        print("Removed." if gone else "There is no such entry.")
        return 0 if gone else 2
    except UpstoxError as error:
        print(error, file=sys.stderr)
        return 2
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
