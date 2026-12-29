"""The F&O stock list from the command line. It needs no token.

    python -m falcon.universe refresh          download today's list and store it
    python -m falcon.universe show RELIANCE    expiries, lot sizes and strikes of one stock

Run `refresh` once each trading morning, after Upstox renews the file at about 6 AM.
"""

from __future__ import annotations

import argparse
import sys
from itertools import groupby

from falcon.core.clock import IST, now
from falcon.core.config import load_env
from falcon.core.db import create_all, make_engine
from falcon.core.safety import assert_paper_only
from falcon.universe.config import load
from falcon.universe.instruments import UniverseError, download, parse
from falcon.universe.store import StoredUniverse


def refresh(universe: StoredUniverse) -> int:
    saved = universe.save(parse(download(load())))
    print(f"{saved.trade_date:%d %b %Y}: {saved.eligible} stocks, {saved.contracts} contracts.")
    for label, names in (("New", saved.added), ("Removed", saved.removed)):
        if names:
            print(f"{label}: {', '.join(names)}")
    if saved.changed_contracts:
        print(f"Contracts with changed terms: {saved.changed_contracts}")
    if saved.issues:
        print("Left out:", ", ".join(f"{n} {issue}" for issue, n in saved.issues.items()))
    if saved.trade_date < now().astimezone(IST).date():
        print("Upstox has not published today's list yet; run this again after 6 AM.")
    return 0


def show(universe: StoredUniverse, symbol: str) -> int:
    today = now().astimezone(IST).date()
    contracts = universe.contracts(symbol, today)
    if not contracts:
        print(f"{symbol} has no stored F&O contracts today. Run `refresh` first.", file=sys.stderr)
        return 1
    for expiry, group in groupby(contracts, key=lambda c: c.expiry):
        listed = list(group)
        strikes = sorted({c.strike for c in listed if c.strike is not None})
        lots = "/".join(str(n) for n in sorted({c.lot_size for c in listed}))
        span = f"{len(strikes)} strikes, {strikes[0]:g} to {strikes[-1]:g}" if strikes else "none"
        print(f"{expiry:%d %b %Y}  lot {lots}  {span}")
    return 0


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m falcon.universe")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("refresh")
    commands.add_parser("show").add_argument("symbol", type=str.upper)
    options = parser.parse_args(arguments)
    load_env()
    assert_paper_only()
    engine = make_engine()
    try:
        create_all(engine)
        universe = StoredUniverse(engine)
        return refresh(universe) if options.command == "refresh" else show(universe, options.symbol)
    except UniverseError as error:
        print(error, file=sys.stderr)
        return 2
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
