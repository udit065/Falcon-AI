"""Tables about what happens outside the stock's own prices: big investors, results, company
events, world news and markets, and what the AI models say. No Streamlit here.

Each reads the evidence that was stored with the signals, so a page can never show something
that the score did not see. A part that could not be read is UNKNOWN with its reason.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from datetime import date, datetime
from typing import Any

import pandas as pd

from falcon.contracts import DataStatus, Evidence, Signal
from falcon.dashboard.read import Model
from falcon.dashboard.views import UNKNOWN, when

COMPANY_NEWS = "Company news"


def told(signals: Sequence[Signal], engine: str) -> Iterator[tuple[Signal, Evidence]]:
    """What one engine stored for each stock, also when it was not enough for a view."""
    for s in signals:
        for e in s.evidence:
            if e.engine == engine:
                yield s, e


def problem(signals: Sequence[Signal], engine: str) -> str | None:
    """Why the engine could not judge the stocks, or None when it judged at least one."""
    found = [e for _, e in told(signals, engine)]
    if any(e.status is DataStatus.VALID for e in found):
        return None
    why = Counter(
        e.warnings[0].replace(s.symbol, "the stock") for s, e in told(signals, engine) if e.warnings
    )
    return why.most_common(1)[0][0] if why else "Nothing was looked up yet."


def _view(e: Evidence) -> str:
    return e.bias.value if e.status is DataStatus.VALID else e.status.value


def _day(text: str | None) -> str | None:
    return f"{date.fromisoformat(text):%d %b %Y}" if text else None


def link(url: Any) -> str | None:
    return url if isinstance(url, str) and url.startswith(("https://", "http://")) else None


# Big investors


def flows(signals: Sequence[Signal]) -> dict[str, dict[str, Any]]:
    """What FIIs and DIIs did in the whole market. It is the same for every stock."""
    for _, e in told(signals, "institutional"):
        if e.status is DataStatus.VALID:
            facts = e.metrics["disclosed"]
            return {k: facts[k] for k in ("fii_cash", "dii_cash", "fii_futures")} | {
                "fii_index_futures": facts["fii_index_futures"]
            }
    return {}


def holdings(signals: Sequence[Signal]) -> pd.DataFrame:
    """Disclosed facts first. The last column is a guess from prices and says so."""
    rows = []
    for s, e in told(signals, "institutional"):
        if e.status is not DataStatus.VALID:
            continue
        facts, guess = e.metrics["disclosed"], e.metrics["inferred"]
        own, deals = facts["ownership"], facts["deals"]
        rows.append(
            {
                "Stock": s.symbol,
                "View": e.bias.value,
                "Strength": (e.strength or 0) * 100,
                "Institutions own %": own.get("institutions_pct"),
                "Change in quarter": own.get("change_points"),
                "Promoters own %": own.get("promoters_pct"),
                "Promoter shares pledged %": facts["pledge"].get("pledged_pct"),
                "Big deals, net ₹ crore": deals.get("net_crore"),
                "Pattern": ", ".join(facts["radar"]).capitalize() or None,
                "Guess from price and volume": str(guess.get("label", UNKNOWN)).capitalize(),
            }
        )
    return _by_strength(rows)


# Results


def results(signals: Sequence[Signal]) -> pd.DataFrame:
    """The newest quarter of each company against the same quarter a year before."""
    rows = []
    for s, e in told(signals, "fundamentals"):
        m = e.metrics
        if "quarter" not in m:
            continue
        rows.append(
            {
                "Stock": s.symbol,
                "Quarter": f"{date.fromisoformat(m['quarter']):%b %Y}",
                "View": _view(e),
                "Sales growth %": m.get("revenue_growth_pct"),
                "Profit growth %": m.get("profit_growth_pct"),
                "Profit margin %": m.get("net_margin_pct"),
                "Against estimate": str(m.get("surprise") or UNKNOWN).capitalize(),
                "Share price since %": m.get("reaction_pct"),
                "Note": (e.warnings or e.reasons or ("",))[0],
            }
        )
    return pd.DataFrame(rows)


def due(signals: Sequence[Signal]) -> pd.DataFrame:
    """Results dates that are known, and the legal deadline for the others."""
    rows = []
    for s, e in told(signals, "events"):
        known = [x for x in e.metrics.get("upcoming", ()) if x["type"] == "results"]
        gap = next((w for w in e.warnings if w.startswith("Results for ")), None)
        for x in known:
            rows.append({"Stock": s.symbol, "Next results": _day(x["date"]), "Note": x["name"]})
        if gap and not known:
            rows.append({"Stock": s.symbol, "Next results": UNKNOWN, "Note": gap})
    return pd.DataFrame(rows)


# Company events


def upcoming(signals: Sequence[Signal]) -> pd.DataFrame:
    rows = sorted(
        (x["date"], s.symbol, x["name"], x["type"])
        for s, e in told(signals, "events")
        for x in e.metrics.get("upcoming", ())
    )
    return pd.DataFrame(
        {"Date": _day(day), "Stock": stock, "What": name, "Kind": _words(kind)}
        for day, stock, name, kind in rows
    )


def announced(signals: Sequence[Signal]) -> pd.DataFrame:
    rows = [
        (x["at"], s.symbol, x)
        for s, e in told(signals, "events")
        for x in e.metrics.get("recent", ())
    ]
    rows.sort(key=lambda r: (r[0], r[1]), reverse=True)
    return pd.DataFrame(
        {
            "Date": when(datetime.fromisoformat(at))[:11],
            "Stock": stock, "Kind": _words(x["type"]), "What": x["text"],
            "Usually": x["expected"].capitalize(),
            "Checked": "Disclosed" if x["verified"] else "Unverified", "Link": link(x["url"]),
        }
        for at, stock, x in rows
    )  # fmt: skip


def _words(name: str) -> str:
    return name.replace("_", " ").capitalize()


# News


def world_news(signals: Sequence[Signal]) -> pd.DataFrame:
    """One row a story, with the scanned stocks that it helps or hurts."""
    stories: dict[str, dict[str, Any]] = {}
    sides: dict[str, dict[str, list[str]]] = {}
    for s, e in told(signals, "news"):
        for x in e.metrics.get("news", ()):
            if x["topic"] == COMPANY_NEWS:
                continue
            key = x["url"] or x["headline"]
            stories.setdefault(key, x)
            sides.setdefault(key, {}).setdefault(x["sentiment"], []).append(s.symbol)
    order = sorted(stories, key=lambda k: stories[k]["published"], reverse=True)
    return pd.DataFrame(
        {
            "Headline": stories[k]["headline"],
            "Helps": _some(sides[k].get("POSITIVE", ()), 2),
            "Hurts": _some(sides[k].get("NEGATIVE", ()), 2),
            **_story(stories[k]),
            "Link": link(stories[k]["url"]),
        }
        for k in order
    )


def company_news(signals: Sequence[Signal]) -> pd.DataFrame:
    rows = [
        (x["published"], s.symbol, x)
        for s, e in told(signals, "news")
        for x in e.metrics.get("news", ())
        if x["topic"] == COMPANY_NEWS
    ]
    rows.sort(key=lambda r: (r[0], r[1]), reverse=True)
    return pd.DataFrame(
        {
            "Stock": stock, "For it": x["sentiment"].capitalize(), **_story(x),
            "Link": link(x["url"]),
        }
        for _, stock, x in rows
    ).drop(columns="Topic", errors="ignore")  # fmt: skip


def _story(x: dict[str, Any]) -> dict[str, Any]:
    return {
        "Headline": x["headline"], "Topic": x["topic"], "Impact": x["impact"].capitalize(),
        "Lasts": _words(x["duration"]), "Checked": x["reliability"].capitalize(),
        "Published": when(datetime.fromisoformat(x["published"])),
    }  # fmt: skip


def _some(names: Sequence[str], limit: int) -> str | None:
    more = f" and {len(names) - limit} more" if len(names) > limit else ""
    return ", ".join(sorted(names)[:limit]) + more or None


def world_markets(signals: Sequence[Signal]) -> pd.DataFrame:
    found: dict[str, dict[str, Any]] = {}
    for _, e in told(signals, "global_markets"):
        found |= e.metrics.get("drivers", {})
    return pd.DataFrame(
        {
            "Market": d["label"], "Last session": _move(d["move"], d["unit"]),
            "Last week": _move(d["trend"], d["unit"]),
            "Against its usual day": f"{abs(d['times_usual']):.1f} times",
        }
        for d in found.values()
    )  # fmt: skip


def _move(value: float, unit: str) -> str:
    return f"{value * 100:+.0f} basis points" if unit == "points" else f"{value:+.1f}%"


def policy(signals: Sequence[Signal]) -> tuple[dict[str, str], list[str]]:
    """Interest rates and inflation, and the world figures that are not known."""
    for _, e in told(signals, "global_markets"):
        f, missing = e.metrics.get("figures") or {}, e.metrics.get("missing") or []
        rates = {
            "US interest rate": f.get("fed_upper"), "Euro interest rate": f.get("ecb_deposit"),
            "US inflation": f.get("us_inflation_pct"),
        }  # fmt: skip
        return (
            {k: UNKNOWN if v is None else f"{v:g}%" for k, v in rates.items()},
            [x.replace("_", " ") for x in missing],
        )
    return {}, []


# AI


def predictions(signals: Sequence[Signal]) -> pd.DataFrame:
    rows = [
        {
            "Stock": s.symbol, "View": e.bias.value, "Strength": (e.strength or 0) * 100,
            "What the models say": " ".join(e.reasons),
        }
        for s, e in told(signals, "ai") if e.status is DataStatus.VALID
    ]  # fmt: skip
    return _by_strength(rows)


def chances(signals: Sequence[Signal]) -> pd.DataFrame:
    """Only tested chances. An untested one is never shown as a number."""
    rows = []
    for s in signals:
        p = s.probability
        if s.plan is None or p is None or not p.calibrated:
            continue
        rows.append(
            {
                "Stock": s.symbol,
                "Option": f"{s.plan.contract.strike:g} {s.plan.contract.kind}",
                "Result": s.decision.value,
                "Reaches target 1 %": p.target1 * 100,
                "Reaches target 2 %": p.target2 * 100,
                "Hits the stop %": p.stop_loss * 100,
                "Average result, one lot": p.expected_pnl_per_lot,
                "Days held": p.expected_holding_days,
                "Past cases": p.sample_size,
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values("Reaches target 1 %", ascending=False, ignore_index=True)


def models(found: Sequence[Model]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Model": _words(m.purpose), "Predicts": m.about,
            "Learnt until": f"{m.learnt_until:%d %b %Y}", "Examples": m.samples,
            "Test": f"Failed: {m.against}" if m.against else "Passed",
            "In use": "Yes" if m.approved and not m.against else "No",
        }
        for m in found
    )  # fmt: skip


def _by_strength(rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values("Strength", ascending=False, ignore_index=True)
