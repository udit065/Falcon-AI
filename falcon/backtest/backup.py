"""Copies the past option prices to a private GitHub repository, and back.

    python -m falcon.backtest backup       copies what is loaded and not yet there
    python -m falcon.backtest restore      loads the copy into an empty database

The repository is FALCON_BACKUP_REPO in .env, such as `name/falcon-data`. Git signs in as it
does for everything else on this computer. Upstox allows its data for private use only, so
nothing is sent unless GitHub hides the repository from strangers, and this is checked again
before each push.

Only files made here from the tables of past prices are sent, one per stock and expiry:
`options/RELIANCE/2026-12-29.zip`. A finished expiry never changes, so the repository does not
fill up with old versions. DATES.md and dates.csv say which days are covered. Prices of the
stocks themselves are not copied: Upstox gives them again at any time, also without Plus.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import Engine, delete, func, insert, select

from falcon.backtest.options import DAYS_BEFORE_EXPIRY
from falcon.contracts import Candle, Timeframe
from falcon.core.clock import IST, SESSION_OPEN, now
from falcon.core.db import (
    CandleRow,
    PastBarsRow,
    PastExpiryRow,
    PastStockRow,
    session_factory,
)
from falcon.core.db import Contract as ContractRow
from falcon.data.past import SOURCE, pack, unpack
from falcon.data.sessions import at

SETTING = "FALCON_BACKUP_REPO"
BENCHMARK = "NSE_INDEX|Nifty 50"
PART_BYTES = 200 * 2**20  # GitHub refuses a push over 2 GB.
FILE_BYTES = 95 * 2**20  # GitHub refuses a file over 100 MB; one here is far below 1 MB.
LISTING, PAGE, STOCKS = "dates.csv", "DATES.md", "stocks.json"
COLUMNS = (
    "stock", "expiry", "first_day", "last_day", "days_with_prices", "days_without_prices",
    "options_loaded", "never_traded", "refused_by_upstox", "bars", "downloaded", "note", "file",
)  # fmt: skip
CONTRACT_COLUMNS = (
    "key", "name", "kind", "strike", "lot_size", "tick_size", "first_seen", "last_seen", "loaded",
    "problem",
)  # fmt: skip
PRICE_COLUMNS = ("key", "bar", "time", "open", "high", "low", "close", "volume", "open_interest")


class BackupError(RuntimeError):
    """Nothing more was sent. What is on this computer is untouched."""


# GitHub


def check_private(repo: str, client: httpx.Client | None = None) -> None:
    """Asks GitHub without signing in. Only "not found" will do: a private one looks like that."""
    if not re.fullmatch(r"[\w-]+/[\w.-]+", repo, re.ASCII):
        raise BackupError(f"{SETTING} should look like name/falcon-data, not {repo!r}.")
    owned = client or httpx.Client(timeout=30, trust_env=False)
    try:
        code = owned.get(f"https://api.github.com/repos/{repo}").status_code
    except httpx.HTTPError as error:
        raise BackupError(f"GitHub could not be asked whether {repo} is private.") from error
    finally:
        if client is None:
            owned.close()
    if code == 200:
        raise BackupError(
            f"Not sent: {repo} is PUBLIC, and Upstox allows its data for private use only. "
            "Make it private on GitHub, under Settings > General > Danger Zone."
        )
    if code != 404:
        raise BackupError(f"GitHub did not say whether {repo} is private (answer {code}).")


class Git:
    """A thin copy of the repository. It holds the list of files, not the files themselves."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def __call__(self, *arguments: str) -> str:
        settings = (
            "core.autocrlf=false", "core.longpaths=true", "gc.auto=0", "commit.gpgsign=false",
            "user.name=Falcon", "user.email=falcon@localhost",
        )  # fmt: skip
        command = ["git", *(part for s in settings for part in ("-c", s)), *arguments]
        try:
            done = subprocess.run(
                command, cwd=self.folder, capture_output=True, text=True, encoding="utf-8",
                errors="replace", check=False, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            )  # fmt: skip
        except FileNotFoundError as error:
            raise BackupError("Git is not installed: https://git-scm.com/downloads") from error
        if done.returncode:
            last = (done.stderr.strip().splitlines() or ["no reason given"])[-1]
            raise BackupError(f"git {arguments[0]} failed: {last}")
        return done.stdout

    def files(self) -> set[str]:
        try:
            self("rev-parse", "--verify", "HEAD")
        except BackupError:  # An empty repository.
            return set()
        self("read-tree", "HEAD")
        return set(self("-c", "core.quotepath=false", "ls-files").splitlines())

    def add(self, path: str, content: bytes) -> None:
        if len(content) > FILE_BYTES:
            raise BackupError(f"{path} is too large for GitHub.")
        file = self.folder / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(content)
        self("add", "--force", "--", path)


@contextmanager
def _clone(url: str, *options: str) -> Iterator[Git]:
    space = Path("var")
    space.mkdir(exist_ok=True)
    for left in space.glob("backup-*"):  # from a run that was cut off
        shutil.rmtree(left, ignore_errors=True)
    with tempfile.TemporaryDirectory(dir=space, prefix="backup-", ignore_cleanup_errors=True) as t:
        Git(Path(t))("clone", "--quiet", "--depth", "1", *options, url, "copy")
        yield Git(Path(t) / "copy")


# One stock and expiry as a file


def _text(value: float | None) -> str:
    if value is None or value != value:
        return ""
    return str(int(value)) if value == int(value) else repr(float(value))


def _table(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return out.getvalue().encode()


def _zip(files: dict[str, bytes]) -> bytes:
    """The same content always gives the same bytes."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, content in files.items():
            archive.writestr(zipfile.ZipInfo(name), content, zipfile.ZIP_DEFLATED, 9)
    return out.getvalue()


def _export(contracts: Sequence[ContractRow], bars: Sequence[PastBarsRow]) -> tuple[bytes, dict]:
    """The file, and what the list of dates says about it."""
    loaded: dict[str, list[PastBarsRow]] = defaultdict(list)
    for row in bars:
        loaded[row.instrument_key].append(row)
    prices: list[tuple] = []
    listed: list[tuple] = []
    days: set[date] = set()
    options = quiet = refused = 0
    for c in sorted(contracts, key=lambda c: (c.kind, c.strike or 0, c.instrument_key)):
        own = sorted(loaded[c.instrument_key], key=lambda r: r.timeframe)
        problem = next((r.problem for r in own if r.problem), None)
        listed.append(
            (
                c.instrument_key, c.trading_symbol, c.kind, _text(c.strike), c.lot_size,
                _text(c.tick_size), c.first_seen, c.last_seen, " ".join(r.timeframe for r in own),
                problem or "",
            )  # fmt: skip
        )
        if own and c.kind != "FUT":
            options += 1
            refused += problem is not None
            quiet += problem is None and not any(r.bars for r in own)
        for row in own:
            for start, *values in unpack(row.data).tolist():
                begins = datetime.fromtimestamp(start, IST)
                if c.kind != "FUT":
                    days.add(begins.date())
                prices.append(
                    (c.instrument_key, row.timeframe, f"{begins:%Y-%m-%d %H:%M}",
                     *(_text(v) for v in values))
                )  # fmt: skip
    content = _zip(
        {
            "contracts.csv": _table(CONTRACT_COLUMNS, listed),
            "prices.csv": _table(PRICE_COLUMNS, prices),
        }
    )
    return content, {
        "days": days, "options_loaded": options, "never_traded": quiet,
        "refused_by_upstox": refused, "bars": len(prices),
    }  # fmt: skip


# Copying to GitHub


class Backup:
    def __init__(
        self, engine: Engine, repo: str, *, say: Callable[[str], None] = print,
        url: str | None = None, check: Callable[[str], None] = check_private,
        clock: Callable[[], datetime] = now, part: int = PART_BYTES,
    ) -> None:  # fmt: skip
        self._sessions = session_factory(engine)
        self._repo = repo
        self._url = url or f"https://github.com/{repo}.git"
        self._check = check
        self._say = say
        self._clock = clock
        self._part = part

    def run(self) -> int:
        """Sends whatever is new, in parts. Returns the number of stock months sent."""
        sent = 0
        while True:
            self._check(self._repo)
            with _clone(self._url, "--filter=blob:none", "--no-checkout") as git:
                count, more = self._send_part(git)
            sent += count
            if not more:
                return sent

    def _send_part(self, git: Git) -> tuple[int, bool]:
        files = git.files()
        listing = _read(git("show", f"HEAD:{LISTING}")) if LISTING in files else {}
        todo = self._todo(listing)
        if not todo:
            self._say(f"The backup in {self._repo} is up to date.")
            return 0, False
        self._say(f"Backup: {len(todo)} stock months to copy to {self._repo}.")
        calendar = self._calendar()
        size = count = 0
        for row in todo:
            content, line = self._file(row, calendar)
            if content is not None:
                git.add(line["file"], content)
                size += len(content)
            listing[row.symbol, str(row.expiry)] = line
            count += 1
            if size >= self._part:
                break
        lines = [listing[name] for name in sorted(listing)]
        git.add(LISTING, _table(COLUMNS, [[line[c] for c in COLUMNS] for line in lines]))
        git.add(PAGE, self._page(lines).encode())
        git.add(STOCKS, self._stocks())
        git("commit", "--quiet", "--no-verify", "-m", f"Past option prices: {count} stock months")
        self._check(self._repo)
        git("push", "--quiet", "origin", "HEAD")
        self._say(f"  {count} of {len(todo)} copied ({size / 2**20:.0f} MB).")
        return count, count < len(todo)

    def _todo(self, listing: dict[tuple[str, str], dict[str, str]]) -> list[PastExpiryRow]:
        """Finished expiries that GitHub lacks, or of which this computer has more prices.

        So a new computer with little data never replaces a fuller copy.
        """
        with self._sessions() as session:
            bars = {
                (symbol, expiry): count
                for symbol, expiry, count in session.execute(
                    select(ContractRow.symbol, ContractRow.expiry, func.sum(PastBarsRow.bars))
                    .join(PastBarsRow, PastBarsRow.instrument_key == ContractRow.instrument_key)
                    .where(ContractRow.source == SOURCE)
                    .group_by(ContractRow.symbol, ContractRow.expiry)
                )
            }
            rows = session.scalars(
                select(PastExpiryRow)
                .where(PastExpiryRow.done_at.is_not(None))
                .order_by(PastExpiryRow.expiry.desc(), PastExpiryRow.symbol)
            ).all()
        out = []
        for row in rows:
            if row.detail.get("still_listed"):
                continue  # Copied after it has expired.
            there = listing.get((row.symbol, str(row.expiry)))
            if there is None or bars.get((row.symbol, row.expiry), 0) > int(there["bars"]):
                out.append(row)
        return out

    def _calendar(self) -> list[date]:
        with self._sessions() as session:
            starts = session.scalars(
                select(CandleRow.start).where(
                    CandleRow.instrument_key == BENCHMARK,
                    CandleRow.timeframe == Timeframe.D1.value,
                )
            )
            return sorted({s.astimezone(IST).date() for s in starts})

    def _file(self, row: PastExpiryRow, calendar: list[date]) -> tuple[bytes | None, dict]:
        with self._sessions() as session:
            contracts = session.scalars(
                select(ContractRow).where(
                    ContractRow.symbol == row.symbol, ContractRow.expiry == row.expiry,
                    ContractRow.source == SOURCE,
                )
            ).all()  # fmt: skip
            keys = [c.instrument_key for c in contracts]
            bars = session.scalars(
                select(PastBarsRow).where(PastBarsRow.instrument_key.in_(keys))
            ).all()
        line: dict[str, Any] = dict.fromkeys(COLUMNS, "") | {
            "stock": row.symbol, "expiry": str(row.expiry), "bars": 0,
            "downloaded": f"{row.done_at.astimezone(IST):%Y-%m-%d %H:%M}",
            "note": row.detail.get("left_out", ""),
        }  # fmt: skip
        if "rescaled" in row.detail:
            line["note"] = f"Prices divided by {row.detail['rescaled']} because of a later split."
        if not contracts:
            line["note"] = line["note"] or "Upstox has no contracts for it."
            return None, line
        content, found = _export(contracts, bars)
        days = sorted(found.pop("days"))
        first = row.expiry - timedelta(days=DAYS_BEFORE_EXPIRY)
        open_days = calendar[bisect_left(calendar, first) : bisect_right(calendar, row.expiry)]
        line |= found | {
            "first_day": days[0] if days else "", "last_day": days[-1] if days else "",
            "days_with_prices": len(days),
            "days_without_prices": len(set(open_days) - set(days)),
            "file": f"options/{row.symbol}/{row.expiry}.zip",
        }  # fmt: skip
        return content, {k: str(v) for k, v in line.items()}

    def _stocks(self) -> bytes:
        with self._sessions() as session:
            rows = session.scalars(select(PastStockRow).order_by(PastStockRow.instrument_key))
            found = [[r.instrument_key, r.symbol, r.expiries] for r in rows]
        return ("[\n" + ",\n".join(json.dumps(r) for r in found) + "\n]\n").encode()

    def _page(self, lines: Sequence[dict[str, str]]) -> str:
        with self._sessions() as session:
            wanted = dict(
                session.execute(
                    select(PastExpiryRow.expiry, func.count()).group_by(PastExpiryRow.expiry)
                ).all()
            )
        months: dict[str, list[dict[str, str]]] = defaultdict(list)
        for line in lines:
            months[line["expiry"]].append(line)
        for expiry in wanted:
            months.setdefault(str(expiry), [])
        table, gaps = [], []
        for expiry in sorted(months, reverse=True):
            own = months[expiry]
            total = max(len(own), wanted.get(date.fromisoformat(expiry), 0))
            priced = [line for line in own if line["first_day"]]
            when = sorted(line["downloaded"][:10] for line in own)
            cells = (
                _day(expiry), f"{len(own)} of {total}",
                _day(min(line["first_day"] for line in priced)) if priced else "none",
                _day(max(line["last_day"] for line in priced)) if priced else "none",
                _span(when),
            )  # fmt: skip
            table.append("| " + " | ".join(cells) + " |")
            for line in own:
                why = []
                if int(line["days_without_prices"] or 0):
                    why.append(f"{line['days_without_prices']} trading days without any price")
                if int(line["refused_by_upstox"] or 0):
                    why.append(f"{line['refused_by_upstox']} options refused by Upstox")
                if line["note"]:
                    why.append(line["note"])
                if why:
                    gaps.append(f"| {line['stock']} | {_day(expiry)} | {'; '.join(why)} |")
        shown = 300
        rest = f"\n{len(gaps) - shown} more are in `{LISTING}`.\n" if len(gaps) > shown else ""
        return "\n".join(
            [
                "# Dates covered by the saved option prices",
                "",
                f"Last saved: {self._clock().astimezone(IST):%d %B %Y, %H:%M} India time. "
                f"{len(lines)} stock months are saved. Keep this repository private: Upstox "
                "allows its data for your own use only.",
                "",
                "Each row is one expiry. \"Stocks saved\" below the total means that the rest is "
                "still to be downloaded or copied.",
                "",
                "| Expiry | Stocks saved | Prices from | Prices to | Downloaded |",
                "|---|---|---|---|---|",
                *table,
                "",
                "## Gaps",
                "",
                *(
                    ["| Stock | Expiry | What is missing |", "|---|---|---|", *gaps[:shown], rest]
                    if gaps
                    else ["None in what is saved so far.", ""]
                ),
                f"`{LISTING}` has the exact dates for every stock and opens in Excel. The prices "
                "are 5-minute bars in `options/STOCK/EXPIRY.zip`; bars without a trade are left "
                "out, and an empty open interest means that Upstox did not give one.",
                "",
            ]
        )


def _day(text: str) -> str:
    return f"{date.fromisoformat(text):%d %b %Y}"


def _span(days: Sequence[str]) -> str:
    if not days:
        return "not yet"
    return _day(days[0]) if days[0] == days[-1] else f"{_day(days[0])} to {_day(days[-1])}"


def _read(text: str) -> dict[tuple[str, str], dict[str, str]]:
    return {(line["stock"], line["expiry"]): line for line in csv.DictReader(io.StringIO(text))}


# Loading it back


def restore(engine: Engine, repo: str, *, say: Callable[[str], None] = print, url: str = "") -> int:
    """Adds the expiries that this database lacks. Run `past` afterwards for the stock lists,
    the prices of the stocks and whatever the copy did not have."""
    sessions = session_factory(engine)
    say(f"Downloading the backup from {repo}. It can be several GB.")
    count = 0
    with _clone(url or f"https://github.com/{repo}.git") as git:
        if not (git.folder / LISTING).exists():
            raise BackupError(f"{repo} holds no backup.")
        listing = _read((git.folder / LISTING).read_text(encoding="utf-8"))
        with sessions.begin() as session:
            known = set(session.scalars(select(PastStockRow.instrument_key)))
            done = {
                (r.symbol, str(r.expiry)): r.done_at is not None
                for r in session.scalars(select(PastExpiryRow))
            }
            for key, symbol, expiries in json.loads((git.folder / STOCKS).read_bytes()):
                if key not in known:
                    session.add(
                        PastStockRow(
                            instrument_key=key, symbol=symbol, expiries=expiries, received_ts=now()
                        )
                    )
        for name, line in listing.items():
            if done.get(name):
                continue
            with sessions.begin() as session:
                _restore_one(session, line, git.folder)
            count += 1
            if count % 200 == 0:
                say(f"  {count} stock months loaded")
    say(f"{count} stock months loaded from the backup.")
    return count


def _restore_one(session, line: dict[str, str], folder: Path) -> None:
    symbol, expiry = line["stock"], date.fromisoformat(line["expiry"])
    received = datetime.strptime(line["downloaded"], "%Y-%m-%d %H:%M").replace(tzinfo=IST)
    detail: dict[str, Any] = {"restored": True}
    if line["file"]:
        with zipfile.ZipFile(folder / line["file"]) as archive:
            contracts, prices = (
                list(csv.DictReader(io.StringIO(archive.read(name).decode())))
                for name in ("contracts.csv", "prices.csv")
            )
        bars: dict[tuple[str, str], list[Candle]] = defaultdict(list)
        for p in prices:
            start = datetime.strptime(p["time"], "%Y-%m-%d %H:%M").replace(tzinfo=IST)
            bars[p["key"], p["bar"]].append(
                Candle(
                    start=start, timeframe=Timeframe(p["bar"]), open=float(p["open"]),
                    high=float(p["high"]), low=float(p["low"]), close=float(p["close"]),
                    volume=float(p["volume"]),
                    oi=float(p["open_interest"]) if p["open_interest"] else None,
                )  # fmt: skip
            )
        keys = [c["key"] for c in contracts]
        session.execute(delete(PastBarsRow).where(PastBarsRow.instrument_key.in_(keys)))
        session.execute(delete(ContractRow).where(
            ContractRow.symbol == symbol, ContractRow.expiry == expiry,
            ContractRow.source == SOURCE,
        ))  # fmt: skip
        for c in contracts:
            last = date.fromisoformat(c["last_seen"])
            session.execute(
                insert(ContractRow).values(
                    instrument_key=c["key"], symbol=symbol, kind=c["kind"], expiry=expiry,
                    strike=float(c["strike"]) if c["strike"] else None,
                    lot_size=int(c["lot_size"]), tick_size=float(c["tick_size"]),
                    trading_symbol=c["name"], first_seen=date.fromisoformat(c["first_seen"]),
                    last_seen=last, source=SOURCE, data_ts=at(last, SESSION_OPEN),
                    received_ts=received.astimezone(UTC), status="VALID",
                )  # fmt: skip
            )
            for timeframe in c["loaded"].split():
                own = bars[c["key"], timeframe]
                session.add(
                    PastBarsRow(
                        instrument_key=c["key"], timeframe=timeframe, bars=len(own),
                        data=pack(own), problem=c["problem"] or None, received_ts=received,
                    )  # fmt: skip
                )
    else:
        detail["left_out"] = line["note"]
    if "divided by" in line["note"]:
        detail["rescaled"] = line["note"].split("divided by ")[1].split(" ")[0]
    session.merge(PastExpiryRow(symbol=symbol, expiry=expiry, done_at=received, detail=detail))
