"""Turns outside answers into items. Everything made here except `inferred_activity` and the
coverage notes is a disclosed fact.

Sources, checked on 30 December 2026:

- FII and DII activity and shareholding come from Upstox's read-only API. It has no bulk or
  block deals, insider trades or pledges.
- NSE's website terms forbid automated collection and any use for simulated trading. BSE's
  disclaimer forbids reproducing its data without written consent. So nothing is downloaded
  from either; those facts come only from a file that the owner has the right to use.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Callable, Iterable, Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any

from falcon.contracts import ExternalItem, Provenance
from falcon.core.clock import IST

FII, DII = "fii_flow", "dii_flow"
SHAREHOLDING = "shareholding"
DEAL, INSIDER, PLEDGE = "deal", "insider_trade", "pledge"
COVERAGE = {
    DEAL: "deal_coverage", INSIDER: "insider_coverage", PLEDGE: "pledge_coverage",
}  # fmt: skip
INFERRED = "inferred_activity"

CASH, STOCK_FUTURES, INDEX_FUTURES = "NSE_EQ|CASH", "NSE_FO|STOCK_FUTURES", "NSE_FO|INDEX_FUTURES"
OPTIONS = ("NSE_FO|INDEX_OPTIONS", "NSE_FO|STOCK_OPTIONS")
FII_SEGMENTS = (CASH, INDEX_FUTURES, STOCK_FUTURES, *OPTIONS)
UPSTOX_FII, UPSTOX_DII = "upstox-fii", "upstox-dii"
UPSTOX_HOLDINGS = "upstox-shareholding"

HOLDERS = ("promoters", "fii", "other_dii", "mutual_funds", "retail_and_other")
INSTITUTIONS = ("fii", "other_dii", "mutual_funds")
# Who counts as an institution in a deal. Anyone else is stored and shown, but not scored.
PARTY_TYPES = ("fii", "dii", "mutual_fund", "insurance", "promoter", "other", "unknown")
INSTITUTION_TYPES = ("fii", "dii", "mutual_fund", "insurance")

_CRORE = 1e7
# Upstox documents rupees, but its own FII sample is in crore. No day's trading is as small as
# 10 crore, nor as large as 10 crore crore, so the size tells which one a number is.
_SURELY_RUPEES = 1e8

Bad = Callable[[str, Any], None]


def _number(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("not a number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{value} is not a valid amount")
    return number


def _item(
    kind: str, key: str, symbol: str | None, payload: dict[str, Any], source: str,
    received: datetime, published: datetime | None = None, url: str | None = None,
    disclosed: bool = True,
) -> ExternalItem:  # fmt: skip
    return ExternalItem(
        kind=kind, key=key, symbol=symbol, disclosed=disclosed, url=url, payload=payload,
        provenance=Provenance(source=source, data_ts=published or received, received_ts=received),
    )  # fmt: skip


def flows(kind: str, data: Any, received: datetime, bad: Bad) -> list[ExternalItem]:
    """One item per market segment and day. Upstox does not say when a day's numbers came out,
    so they count from the moment they arrived here."""
    source = UPSTOX_FII if kind == FII else UPSTOX_DII
    out = []
    for segment, rows in (data if isinstance(data, Mapping) else {}).items():
        for row in rows or []:
            try:
                payload = _flow(segment, row)
                if date.fromisoformat(payload["date"]) > received.astimezone(IST).date():
                    raise ValueError("a day in the future")
            except (ValueError, TypeError, KeyError, OverflowError, OSError, AttributeError):
                bad(f"{kind} {segment}", row)
                continue
            out.append(_item(kind, f"{segment}|{payload['date']}", None, payload, source, received))
    return out


def _flow(segment: str, row: Mapping[str, Any]) -> dict[str, Any]:
    if segment not in FII_SEGMENTS:
        raise ValueError("unknown segment")
    day = datetime.fromtimestamp(int(row["time_stamp"]) / 1000, IST).date()
    buy, sell = _number(row["buy_amount"]), _number(row["sell_amount"])
    if segment == CASH and buy + sell == 0:
        raise ValueError("no trading at all: the numbers are not there yet")
    rupees = buy + sell >= _SURELY_RUPEES
    payload: dict[str, Any] = {
        "segment": segment,
        "date": day.isoformat(),
        "buy_crore": round(buy / _CRORE if rupees else buy, 2),
        "sell_crore": round(sell / _CRORE if rupees else sell, 2),
    }
    names: tuple[str, ...] = ()
    if segment in (STOCK_FUTURES, INDEX_FUTURES):
        names = ("total_long_contracts", "total_short_contracts")
    elif segment in OPTIONS:
        names = (
            "total_call_long_contracts", "total_call_short_contracts",
            "total_put_long_contracts", "total_put_short_contracts",
        )  # fmt: skip
    held = {n.removeprefix("total_").removesuffix("_contracts"): _number(row[n]) for n in names}
    if names and not sum(held.values()):
        raise ValueError("no positions at all: the numbers are not there yet")
    return payload | held


def shareholding(symbol: str, data: Any, received: datetime, bad: Bad) -> list[ExternalItem]:
    """One item per quarter, with every kind of holder that Upstox gave for it."""
    quarters: dict[str, dict[str, Any]] = {}
    for entry in data if isinstance(data, list) else []:
        try:
            holder, history = entry["category"], entry["history"]
            if holder not in HOLDERS:
                raise ValueError("unknown holder")
        except (TypeError, KeyError, ValueError):
            bad(f"{SHAREHOLDING} {symbol}", entry)
            continue
        for point in history or []:
            try:
                month = datetime.strptime(point["period"], "%b %Y").strftime("%Y-%m")  # noqa: DTZ007
                value = _number(point["value"])
                if value > 100:
                    raise ValueError("more than all shares")
            except (TypeError, KeyError, ValueError):
                bad(f"{SHAREHOLDING} {symbol}", point)
                continue
            quarters.setdefault(month, {"period": month})[holder] = value
    return [
        _item(SHAREHOLDING, month, symbol, payload, UPSTOX_HOLDINGS, received)
        for month, payload in sorted(quarters.items())
    ]


class FileProblem(ValueError):
    """The file cannot be trusted, so none of it is stored."""


_COLUMNS = {
    DEAL: ("date", "symbol", "deal", "party", "party_type", "side", "quantity", "price", "source"),
    INSIDER: ("date", "symbol", "party", "party_type", "side", "quantity", "price", "source"),
    PLEDGE: ("date", "symbol", "pledged_pct", "source"),
}


def read_file(
    path: Path, kind: str, first: date, through: date, received: datetime
) -> dict[str, list[ExternalItem]]:
    """Items by stock, from a CSV file in which the owner lists every such disclosure of the
    period. One bad line refuses the whole file, because the period would not be complete."""
    if not first <= through <= received.astimezone(IST).date():
        raise FileProblem("The period must start before it ends, and must not reach the future.")
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = set(_COLUMNS[kind]) - set(reader.fieldnames or ())
        if missing:
            raise FileProblem(f"Missing columns: {', '.join(sorted(missing))}.")
        rows, problems = [], []
        for row in reader:
            try:
                rows.append(_row(kind, row, first, through, received))
            except (ValueError, TypeError, AttributeError) as error:
                problems.append(f"line {reader.line_num}: {error}")
    if problems:
        more = f" (and {len(problems) - 5} more)" if len(problems) > 5 else ""
        raise FileProblem("; ".join(problems[:5]) + more)
    out: dict[str, list[ExternalItem]] = {}
    for item in _joined(kind, rows, received):
        assert item.symbol is not None
        out.setdefault(item.symbol, []).append(item)
    return out


def _row(
    kind: str, row: Mapping[str, str], first: date, through: date, received: datetime
) -> dict[str, Any]:
    day = date.fromisoformat(row["date"].strip())
    if not first <= day <= through:
        raise ValueError(f"{day} is outside the period of the file")
    text = {k: " ".join((row.get(k) or "").split()) for k in ("symbol", "party", "source")}
    if not text["symbol"] or not text["source"] or (kind != PLEDGE and not text["party"]):
        raise ValueError("symbol, party and source must not be empty")
    out: dict[str, Any] = {
        "date": day.isoformat(), "symbol": text["symbol"].upper(), "source": text["source"][:64],
        "url": (row.get("url") or "").strip() or None, "published": None,
    }  # fmt: skip
    if (row.get("published") or "").strip():
        published = datetime.fromisoformat(row["published"].strip())
        published = published if published.tzinfo else published.replace(tzinfo=IST)
        if published.astimezone(IST).date() < day or published > received:
            raise ValueError("published before the day itself, or in the future")
        out["published"] = published
    if kind == PLEDGE:
        out["pledged_pct"] = _number(row["pledged_pct"])
        if out["pledged_pct"] > 100:
            raise ValueError("pledged_pct is above 100")
        return out
    side, party_type = row["side"].strip().upper(), row["party_type"].strip().lower() or "unknown"
    if side not in ("BUY", "SELL"):
        raise ValueError("side must be BUY or SELL")
    if party_type not in PARTY_TYPES:
        raise ValueError(f"party_type must be one of {', '.join(PARTY_TYPES)}")
    quantity, price = _number(row["quantity"]), _number(row["price"])
    if not quantity or not price:
        raise ValueError("quantity and price must be above 0")
    out |= {
        "party": text["party"].upper(), "party_type": party_type, "side": side,
        "quantity": quantity, "price": price,
    }  # fmt: skip
    if kind == DEAL:
        out["deal"] = row["deal"].strip().lower()
        if out["deal"] not in ("bulk", "block"):
            raise ValueError("deal must be bulk or block")
    return out


def _joined(kind: str, rows: Iterable[dict[str, Any]], received: datetime) -> list[ExternalItem]:
    """The same line twice counts once. Different lines of one party, side and day are added
    up, so that a corrected file replaces the earlier numbers instead of adding to them."""
    names = {
        DEAL: ("source", "date", "symbol", "deal", "party", "side"),
        INSIDER: ("source", "date", "symbol", "party", "side"),
        PLEDGE: ("source", "date", "symbol"),
    }[kind]
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for row in rows:
        group = groups.setdefault(tuple(row[n] for n in names), [])
        if row not in group:
            group.append(row)
    out = []
    for key, group in groups.items():
        payload = {k: v for k, v in group[0].items() if k not in ("symbol", "url", "published")}
        if kind == PLEDGE:
            if len(group) > 1:
                raise FileProblem(f"{key[2]} has two different pledges on {key[1]}.")
        else:
            if len({row["party_type"] for row in group}) > 1:
                raise FileProblem(f"{group[0]['party']} has two party types.")
            quantity = sum(row["quantity"] for row in group)
            value = sum(row["quantity"] * row["price"] for row in group)
            payload |= {"quantity": quantity, "price": round(value / quantity, 4)}
        times = [row["published"] for row in group]
        published = None if None in times else max(times)
        out.append(
            _item(
                kind, "|".join(key), group[0]["symbol"], payload, group[0]["source"], received,
                published, group[0]["url"],
            )
        )  # fmt: skip
    return out


def coverage(kind: str, first: date, through: date, received: datetime) -> ExternalItem:
    """Says that every disclosure of this period is stored, so that none means none."""
    period = {"from": first.isoformat(), "through": through.isoformat()}
    return _item(
        COVERAGE[kind], f"{first}|{through}", None, period, "owner-file", received,
        disclosed=False,
    )  # fmt: skip


def inferred(symbol: str, payload: dict[str, Any], received: datetime) -> ExternalItem:
    """Never a disclosed fact: this is what price and volume suggest."""
    return _item(
        INFERRED, payload["through"], symbol, payload, "falcon-inferred", received, disclosed=False
    )
