"""Turns signals into tables and sentences. No Streamlit here, so it is easy to test."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import Any

import pandas as pd

from falcon.contracts import (
    INITIAL_WEIGHTS,
    Bias,
    Component,
    DataStatus,
    Decision,
    Evidence,
    PortfolioRisk,
    Signal,
    TrapKind,
)
from falcon.core.clock import IST
from falcon.dashboard.read import Entry, Position
from falcon.learning.review import ExitQuality, Group

BUYS = (Decision.BUY_CE, Decision.BUY_PE)
UNKNOWN = "UNKNOWN"

LABELS = {
    Component.TREND_STRUCTURE: "Trend",
    Component.SMC: "Smart money (SMC)",
    Component.PRICE_MOMENTUM: "Price momentum",
    Component.VOLUME_VWAP: "Volume and VWAP",
    Component.FUTURES_OI: "Futures and OI",
    Component.CHAIN_GREEKS: "Option chain and Greeks",
    Component.REGIME: "Market and sector",
    Component.INSTITUTIONAL: "Big investors (FII, DII)",
    Component.EVENTS_NEWS: "Results, events and news",
    Component.LIQUIDITY: "Ease of buying and selling",
    Component.AI_MODEL: "AI model",
}


def when(moment: datetime, seconds: bool = False) -> str:
    return moment.astimezone(IST).strftime("%d %b %Y, %H:%M:%S" if seconds else "%d %b %Y, %H:%M")


def rupees(value: float | None) -> str:
    """Indian grouping: 12,34,567."""
    if value is None:
        return UNKNOWN
    whole = f"{abs(round(value)):d}"
    head, tail = whole[:-3], whole[-3:]
    while head:
        tail = f"{head[-2:]},{tail}"
        head = head[:-2]
    return f"{'-' if round(value) < 0 else ''}₹{tail}"


def of(signal: Signal, component: Component, engine: str | None = None) -> Evidence | None:
    """The valid evidence for one component, or None."""
    return next(
        (
            e for e in signal.evidence
            if e.component is component and e.status is DataStatus.VALID
            and engine in (None, e.engine)
        ),
        None,
    )  # fmt: skip


def side(signal: Signal) -> str | None:
    """CE or PE when the signal names an option, else None."""
    if signal.plan:
        return signal.plan.contract.kind
    return {Decision.BUY_CE: "CE", Decision.BUY_PE: "PE"}.get(signal.decision)


# Only as a label ("smc: ...") or before a trap's state, so ordinary words stay as they are.
_NAMES = {c.value: label for c, label in LABELS.items()} | {
    k.value: k.value.replace("_", " ") for k in TrapKind
}
_NAME = re.compile(rf"\b({'|'.join(sorted(_NAMES, key=len, reverse=True))})(?=:| \()")


def readable(text: str) -> str:
    """The engines' own names, such as `price_momentum:`, in words."""
    return _NAME.sub(lambda found: _NAMES[found[1]], text)


# Warnings about what Falcon could not see, not about the trade itself.
_ABOUT_DATA = re.compile(
    r" candles: \d|unknown|not validated|no candles|too little (history|is known)|left out"
    r"|not included yet|could be read|has only|no usable|not cover",
    re.IGNORECASE,
)


def risks(signal: Signal) -> list[str]:
    """What speaks against the trade first, then the gaps in the data."""
    return sorted(signal.risk_warnings, key=lambda text: bool(_ABOUT_DATA.search(text)))


def main_reason(signal: Signal) -> str:
    """For a WATCH, the first thing that keeps it from being a BUY."""
    if signal.decision is Decision.WATCH and (missing := missing_for_buy(signal)):
        return f"Not a BUY yet: {missing[0]}"
    return readable(signal.reasons[0])


# What the trap check says when the news engine called its look-ups too old.
_OLD_NEWS = re.compile(
    rf"^Blocked by {TrapKind.STALE_DATA} .*\b(News about \S+|World news) was last looked up on "
)


def old_news(reasons: Iterable[Sequence[str]]) -> int:
    """How many stocks of a scan were blocked because their news was looked up too long ago."""
    return sum(any(_OLD_NEWS.search(r) for r in stock) for stock in reasons)


def ranked(signals: Sequence[Signal]) -> list[Signal]:
    order = {Decision.BUY_CE: 0, Decision.BUY_PE: 0, Decision.WATCH: 1}
    return sorted(
        signals, key=lambda s: (order.get(s.decision, 2), -s.score, -s.coverage, s.symbol)
    )


def counts(signals: Sequence[Signal]) -> Counter[Decision]:
    return Counter(s.decision for s in signals)


def scanner(signals: Sequence[Signal], now: datetime) -> pd.DataFrame:
    rows = []
    for s in ranked(signals):
        p = s.plan
        rows.append(
            {
                "Stock": s.symbol,
                "Result": s.decision.value,
                "Option": f"{p.contract.strike:g} {p.contract.kind}" if p else None,
                "Score": s.score,
                "Data": s.coverage,
                "Why": main_reason(s),
                "Entry up to": p.entry_high if p else None,
                "Stop": p.stop_loss if p else None,
                "Target 1": p.target1 if p else None,
                "Valid": "Yes" if s.expires_at > now else "Expired",
            }
        )
    return pd.DataFrame(rows)


def ideas(signals: Sequence[Signal], option_type: str) -> list[Signal]:
    """BUY signals for this option type first, then the setups on watch."""
    return [
        s for s in ranked(signals)
        if s.decision in (*BUYS, Decision.WATCH) and s.plan and side(s) == option_type
    ]  # fmt: skip


def missing_for_buy(signal: Signal) -> list[str]:
    mark = "Not a BUY: "
    return [r.removeprefix(mark) for r in signal.reasons if r.startswith(mark)]


def points(signal: Signal) -> pd.DataFrame:
    """One row for each of the eleven parts of the score."""
    rows = []
    for component, weight in INITIAL_WEIGHTS.items():
        found = [e for e in signal.evidence if e.component is component]
        valid = [e for e in found if e.status is DataStatus.VALID]
        if valid:
            # With several engines the weakest one counts, as in the decision engine.
            weakest = min(valid, key=lambda e: e.strength or 0)
            views = {e.bias for e in valid}
            view = weakest.bias.value if len(views) == 1 else "MIXED"
            strength, why = (weakest.strength or 0) * 100, "; ".join(weakest.reasons[:2])
            if component is Component.LIQUIDITY:
                view = "-"
        elif found:
            view, strength = UNKNOWN, None
            why = "; ".join(w for e in found for w in e.warnings[:1]) or "No data."
        else:
            view, strength, why = UNKNOWN, None, "Nothing was stored for this part."
        rows.append(
            {
                "Part": LABELS[component],
                "Weight": weight,
                "View": view,
                "Strength": strength,
                "Why": why,
            }  # fmt: skip
        )
    return pd.DataFrame(rows)


def market(signals: Sequence[Signal]) -> Evidence | None:
    """The market regime. It is the same for every stock in a scan."""
    return next((e for s in signals if (e := of(s, Component.REGIME, "regime"))), None)


def leaning(signals: Sequence[Signal]) -> Counter[Bias]:
    """How many stocks have a bullish, bearish or neutral trend."""
    return Counter(e.bias for s in signals if (e := of(s, Component.TREND_STRUCTURE)))


def smc(signals: Sequence[Signal]) -> pd.DataFrame:
    rows = []
    for s in signals:
        e = of(s, Component.SMC)
        if e is None:
            continue
        frames = e.metrics.get("timeframes") or {}
        rows.append(
            {
                "Stock": s.symbol,
                "View": e.bias.value,
                "Strength": (e.strength or 0) * 100,
                **{
                    f"{name} structure": (frames.get(name) or {}).get("structure")
                    for name in ("1d", "4h", "1h", "15m")
                },
                "Latest evidence": "; ".join(e.reasons[:2]),
            }  # fmt: skip
        )
    return _sorted(rows, "Strength")


CONCEPTS = {
    "bos": "Break of structure", "choch": "Change of character", "fvg": "Fair value gap",
    "sweep": "Liquidity sweep",
}  # fmt: skip


def zones(signal: Signal) -> pd.DataFrame:
    """The price zones that smart money concepts see on this stock, now valid."""
    e = of(signal, Component.SMC)
    rows = []
    for name, frame in ((e.metrics.get("timeframes") or {}) if e else {}).items():
        for zone in frame.get("zones") or ():
            concept = zone["concept"]
            rows.append(
                {
                    "Timeframe": name,
                    "Zone": CONCEPTS.get(concept, concept.replace("_", " ").capitalize()),
                    "View": "BULLISH" if zone["side"] > 0 else "BEARISH",
                    "From": zone["low"],
                    "To": zone["high"],
                    "Seen": when(datetime.fromisoformat(zone["detected_at"])),
                }  # fmt: skip
            )
    return pd.DataFrame(rows)


def futures(signals: Sequence[Signal]) -> pd.DataFrame:
    rows = []
    for s in signals:
        e = of(s, Component.FUTURES_OI)
        if e is None:
            continue
        m = e.metrics
        rows.append(
            {
                "Stock": s.symbol,
                "Buildup": str(m.get("buildup", UNKNOWN)).capitalize(),
                "View": e.bias.value,
                "Price change %": m.get("price_change_pct"),
                "OI change %": m.get("oi_change_pct"),
                "Volume (x usual)": m.get("relative_volume"),
                "Basis %": m.get("basis_pct"),
                "Rollover %": m.get("rollover_pct"),
                "Contract": m.get("contract"),
            }  # fmt: skip
        )
    return _sorted(rows, "OI change %")


def chain(signal: Signal) -> dict[str, Any] | None:
    """The option chain analysis that was stored with this signal."""
    e = of(signal, Component.LIQUIDITY)
    return (e.metrics.get("chain") or None) if e else None


def strikes(details: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for row in details.get("strikes") or ():
        call, put = row.get("CE") or {}, row.get("PE") or {}
        rows.append(
            {
                "CE OI": call.get("oi"),
                "CE OI today": call.get("oi_change_day"),
                "CE volume": call.get("volume"),
                "CE IV %": _percent(call.get("iv")),
                "CE price": call.get("premium"),
                "Strike": row["strike"],
                "PE price": put.get("premium"),
                "PE IV %": _percent(put.get("iv")),
                "PE volume": put.get("volume"),
                "PE OI today": put.get("oi_change_day"),
                "PE OI": put.get("oi"),
            }  # fmt: skip
        )
    return pd.DataFrame(rows).sort_values("Strike", ignore_index=True) if rows else pd.DataFrame()


def sector_name(name: str) -> str:
    return name.upper() if len(name) <= 3 else name.replace("_", " ").capitalize()


def sectors(signals: Sequence[Signal]) -> pd.DataFrame:
    """One row a sector, from the sector evidence of its stocks."""
    seen: dict[str, dict[str, Any]] = {}
    for s in signals:
        e = of(s, Component.REGIME, "sector")
        if e is None or "sector" not in e.metrics:
            continue
        m = e.metrics
        seen.setdefault(
            m["sector"],
            {
                "Rank": m.get("sector_rank"),
                "Sector": sector_name(m["sector"]),
                "Phase": str(m.get("phase", UNKNOWN)).capitalize(),
                "Before": str(m.get("phase_before") or UNKNOWN).capitalize(),
                "Against NIFTY, long %": m.get("sector_vs_market_long_pct"),
                "Against NIFTY, recent %": m.get("sector_vs_market_short_pct"),
                "Strongest stocks": ", ".join(m.get("leaders") or ()),
            },
        )
    frame = pd.DataFrame(list(seen.values()))
    return frame if frame.empty else frame.sort_values("Rank", ignore_index=True)


def freshness(signals: Sequence[Signal]) -> pd.DataFrame:
    """Each kind of data the scan used, how new it was, and for how many stocks."""
    newest: dict[str, datetime] = {}
    stocks: dict[str, set[str]] = {}
    for s in signals:
        for e in s.evidence:
            for p in e.provenance:
                kind = ":".join(p.source.split(":")[:2])
                newest[kind] = max(p.data_ts, newest.get(kind, p.data_ts))
                stocks.setdefault(kind, set()).add(s.symbol)
    return pd.DataFrame(
        {
            "Source": k, "Newest": when(newest[k]), "Stocks": len(stocks[k]),
        }
        for k in sorted(newest)
    )  # fmt: skip


def gaps(signals: Sequence[Signal]) -> pd.DataFrame:
    """How many stocks each engine could read. This is where a broken engine shows."""
    total: Counter[str] = Counter()
    good: Counter[str] = Counter()
    why: dict[str, Counter[str]] = {}
    for s in signals:
        for e in s.evidence:
            name = f"{LABELS[e.component]} ({e.engine})"
            total[name] += 1
            if e.status is DataStatus.VALID:
                good[name] += 1
            elif e.warnings:
                why.setdefault(name, Counter())[e.warnings[0].replace(s.symbol, "The stock")] += 1
    return pd.DataFrame(
        {
            "Check": name, "Stocks read": good[name], "Of": n,
            "Most common problem": why[name].most_common(1)[0][0] if name in why else "",
        }
        for name, n in total.items()
    )  # fmt: skip


def open_trades(positions: Sequence[Position]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Option": p.contract, "Expiry": p.expiry, "Bought": when(p.opened_at),
            "Quantity": p.quantity_open, "Entry": p.entry_price, "Stop": p.stop_loss,
            "Price now": p.last_price, "Profit or loss": p.unrealised,
            "Already booked": p.realised, "Targets reached": p.targets_hit,
            "Price from": when(p.last_price_at),
        }
        for p in positions if p.quantity_open
    )  # fmt: skip


def journal(positions: Sequence[Position]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Option": p.contract, "Bought": when(p.opened_at),
            "Closed": when(p.closed_at) if p.closed_at else UNKNOWN, "Entry": p.entry_price,
            "Quantity": p.quantity_opened, "Profit or loss": p.realised,
            "Why closed": p.exit_reason,
        }
        for p in positions if not p.quantity_open
    )  # fmt: skip


def entries(found: Sequence[Entry]) -> pd.DataFrame:
    """The BUY signals that did not become a trade. The others are among the positions."""
    words = {"WAITING": "Waiting", "MISSED": "Missed", "REFUSED": "Not allowed"}
    return pd.DataFrame(
        {
            "Stock": e.symbol, "Signal": e.decision, "Time": when(e.signalled_at),
            "What happened": words[e.outcome], "Why": e.reason,
        }
        for e in found if e.outcome in words
    )  # fmt: skip


def performance(positions: Sequence[Position]) -> dict[str, float | int | None]:
    """Closed trades only, after costs."""
    done = [p.realised for p in positions if not p.quantity_open]
    won, lost = [x for x in done if x > 0], [x for x in done if x < 0]
    return {
        "trades": len(done), "won": len(won), "total": sum(done),
        "win_rate": len(won) / len(done) if done else None,
        "average_win": sum(won) / len(won) if won else None,
        "average_loss": sum(lost) / len(lost) if lost else None,
        "profit_factor": sum(won) / -sum(lost) if lost else None,
    }  # fmt: skip


def readable_label(text: str) -> str:
    """A group of the learning report. Its parts of the score have the engines' names."""
    head, mark, name = text.rpartition(": ")
    return head + mark + _NAMES.get(name, name)


def learned(groups: Sequence[Group], enough: bool) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Group": readable_label(g.name), "Trades": g.trades, "Won %": g.win_rate * 100,
            "False signals %": g.false_rate * 100, "Average R": g.average_r,
            "Against the others": str(g.verdict).capitalize() if enough else UNKNOWN,
        }
        for g in groups
    )  # fmt: skip


def endings(exits: Sequence[ExitQuality]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Why it ended": x.reason.capitalize(), "Trades": x.trades, "Average R": x.average_r,
            "Best R while held": x.peak_r,
            "Sold too early": "Yes" if x.too_early else "Not clear" if x.held_on_r else UNKNOWN,
        }
        for x in exits
    )  # fmt: skip


# The names in config/risk.yaml are made of these parts.
_SCENARIOS = (
    (r"market_down_(\d+)", r"the market falls \1%"),
    (r"market_up_(\d+)", r"the market rises \1%"),
    (r"gap_against_(\d+)", r"every stock moves \1% against its trade"),
    (r"iv_crush(?:_(\d+))?", r"option volatility (IV) drops \1%"),
    (r"iv_spike_(\d+)", r"option volatility (IV) jumps \1%"),
    (r"three_flat_days", "prices stand still for three days"),
    (r"weekend", "a weekend passes"),
)


def scenario(name: str) -> str:
    """In words, or the name itself when a part of it is new."""
    found = []
    rest = name
    for pattern, words in _SCENARIOS:
        hit = re.search(pattern, rest)
        if hit:
            text = hit.expand(words).replace(" %", " sharply")
            found.append((name.index(hit[0]), text))
            rest = rest.replace(hit[0], "", 1)
    if rest.strip("_"):
        return name.replace("_", " ").capitalize()
    parts = [text for _, text in sorted(found)]
    said = ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]
    return said[0].upper() + said[1:]


def scenarios(risk: PortfolioRisk) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "What happens": scenario(s.name),
            "Effect on the account": s.pnl,
            "Counted as fully lost": ", ".join(s.assumed_total_loss),
        }
        for s in sorted(risk.scenarios, key=lambda s: s.pnl)
    )


def _percent(value: float | None) -> float | None:
    return None if value is None or math.isnan(value) else value * 100


def _sorted(rows: list[dict[str, Any]], by: str) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values(by, key=lambda c: c.abs(), ascending=False, ignore_index=True)
