"""Module 11: what the newest quarterly results say, and how the market took them.

Rules, all with provisional numbers:

1. The newest quarter is compared with the same quarter a year before, because most businesses
   are seasonal: net profit, revenue and net margin.
2. An estimate counts only when the owner entered one. Without it the surprise is UNKNOWN.
3. Good results alone never give a direction. The stock must have moved the same way since they
   came out, by more than it usually does. Otherwise the answer is NEUTRAL.
4. When nobody knows when the results came out, or nothing has traded since, the reaction and
   so the direction is UNKNOWN.
5. The effect fades. After some sessions the results are in the price.

What Upstox does not supply (EBITDA, debt, order book, segments, guidance, estimates) is listed
as unknown in the metrics unless the owner added it.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

from falcon.contracts import (
    Bias,
    Component,
    DataStatus,
    Evidence,
    MarketData,
    Stock,
    Universe,
)
from falcon.core.clock import IST
from falcon.core.external import external_data
from falcon.fundamentals import reports
from falcon.fundamentals.config import FundamentalsConfig, load
from falcon.fundamentals.reaction import Reaction, reaction
from falcon.fundamentals.reports import Books, Report, growth_pct


def _clip(value: float) -> float:
    return max(-1.0, min(1.0, value))


class FundamentalsEngine:
    name = "fundamentals"
    components = (Component.EVENTS_NEWS,)

    def __init__(self, config: FundamentalsConfig | None = None) -> None:
        self._config = config

    @property
    def config(self) -> FundamentalsConfig:
        if self._config is None:
            self._config = load()
        return self._config

    def evaluate(
        self, stock: Stock, as_of: datetime, data: MarketData, universe: Universe
    ) -> Sequence[Evidence]:
        return (self._evaluate(stock, as_of, data),)

    def _evaluate(self, stock: Stock, as_of: datetime, data: MarketData) -> Evidence:
        cfg = self.config
        outside = external_data(data)
        books = reports.read(outside, stock.symbol, as_of)
        latest = books.latest

        def unknown(
            why: str, status: DataStatus = DataStatus.UNKNOWN, reasons: Sequence[str] = (),
            metrics: dict[str, Any] | None = None,
        ) -> Evidence:  # fmt: skip
            return Evidence(
                component=Component.EVENTS_NEWS, engine=self.name, symbol=stock.symbol,
                as_of=as_of, status=status, bias=Bias.UNKNOWN, strength=None,
                reasons=tuple(reasons), warnings=(why,), metrics=metrics or {},
            )  # fmt: skip

        if books.checked is None:
            return unknown("Company results have not been looked up.")
        if latest is None:
            return unknown("Upstox has no quarterly results for this company.")
        business, reasons, metrics = self._business(books)
        if as_of - books.checked > timedelta(days=cfg.max_check_age_days):
            return unknown(
                f"Company results were last looked up on {books.checked.astimezone(IST):%d %b %Y}.",
                DataStatus.STALE, metrics=metrics,
            )  # fmt: skip
        today = as_of.astimezone(IST).date()
        following = reports.next_quarter(latest.end)
        year_end = books.years[-1].end if books.years else None
        if reports.late(following, year_end, today, cfg):
            due = reports.deadline(following, year_end, cfg)
            return unknown(
                f"Company results are old (newest: {latest.end:%b %Y}; those for "
                f"{following:%b %Y} were due by {due:%d %b %Y}).",
                DataStatus.STALE, metrics=metrics,
            )  # fmt: skip
        if business is None:
            return unknown(
                f"The same quarter a year before {latest.end:%b %Y} is not stored in full, so "
                "growth is unknown.", reasons=reasons, metrics=metrics,
            )  # fmt: skip
        window = reports.published(books, outside, as_of, cfg)
        if window is None:
            return unknown(
                f"Nobody recorded when the {latest.end:%b %Y} results came out, so the market's "
                "reaction is unknown.", reasons=reasons, metrics=metrics,
            )  # fmt: skip
        found = reaction(
            data, stock.instrument_key, *window, as_of, cfg.usual_move_sessions
        )  # fmt: skip
        if isinstance(found, str):
            return unknown(
                f"The market's reaction to the results is unknown: {found}.", reasons=reasons,
                metrics=metrics,
            )  # fmt: skip
        return self._judge(stock, as_of, books, latest, business, found, reasons, metrics)

    def _judge(
        self, stock: Stock, as_of: datetime, books: Books, latest: Report, business: float,
        found: Reaction, reasons: list[str], metrics: dict[str, Any],
    ) -> Evidence:  # fmt: skip
        cfg = self.config
        reacted = _clip(found.usual_moves / cfg.full_reaction)
        fade = max(0.0, 1 - (found.sessions - 1) / cfg.fresh_sessions)
        less = ", less NIFTY's move" if found.against_market else ""
        reasons = [
            *reasons,
            f"Since the results the stock moved {found.move_pct:+.1f}%{less}, "
            f"{abs(found.usual_moves):.1f} times its usual move over {found.sessions} sessions.",
        ]
        metrics = {
            **metrics, "business_score": round(business, 4), "reaction_score": round(reacted, 4),
            "reaction_pct": round(found.move_pct, 2), "sessions_since_results": found.sessions,
        }  # fmt: skip
        warnings = []
        if not found.against_market:
            warnings.append("NIFTY's move is unknown, so the reaction may be the market's.")
        bias, strength = Bias.NEUTRAL, 0.0
        if fade == 0:
            reasons.append(f"They are {found.sessions} sessions old, so they are in the price.")
        elif abs(business) < cfg.min_business:
            reasons.append("The results are neither clearly good nor clearly bad.")
        elif abs(reacted) < cfg.min_reaction:
            reasons.append("The market hardly reacted, so the results give no direction.")
        elif business * reacted < 0:
            word = "good" if business > 0 else "bad"
            warnings.append(f"The market moved against {word} results.")
        else:
            bias = Bias.BULLISH if business > 0 else Bias.BEARISH
            strength = min(abs(business), abs(reacted)) * fade
        side = "below" if bias is Bias.BULLISH else "above"
        return Evidence(
            component=Component.EVENTS_NEWS, engine=self.name, symbol=stock.symbol, as_of=as_of,
            status=DataStatus.VALID, bias=bias, strength=strength, reasons=tuple(reasons),
            warnings=tuple(warnings),
            invalidation=()
            if bias is Bias.NEUTRAL
            else (f"The stock closes {side} {found.base:.2f}, its price before the results.",),
            metrics=metrics,
            provenance=(
                latest.item.provenance,
                *(i.provenance for i in books.note_items),
                found.provenance,
            ),
        )  # fmt: skip

    def _business(self, books: Books) -> tuple[float | None, list[str], dict[str, Any]]:
        """The quality of the newest quarter from -1 to +1, or None without a year before."""
        cfg = self.config
        now, before = books.latest, books.year_ago
        assert now is not None
        metrics = _picture(books)
        if before is None:
            return None, [], metrics
        f, g = now.figures, before.figures
        profit, old_profit = f.get("net_profit"), g.get("net_profit")
        revenue_growth = growth_pct(f.get("revenue"), g.get("revenue"))
        margins = (now.margin, before.margin)
        if profit is None or old_profit is None or revenue_growth is None or None in margins:
            return None, [], metrics
        profit_growth = growth_pct(profit, old_profit)
        margin_change = margins[0] - margins[1]
        if profit_growth is not None:
            profit_part = _clip(profit_growth / cfg.full_profit_growth_pct)
            said = f"net profit {profit_growth:+.1f}%"
        else:  # From a loss: the sign of the change is all that can be said.
            profit_part = float((profit > old_profit) - (profit < old_profit))
            said = f"net profit Rs {old_profit:,.0f} to {profit:,.0f} crore"
        w = cfg.weights
        score = (
            w.net_profit * profit_part
            + w.revenue * _clip(revenue_growth / cfg.full_revenue_growth_pct)
            + w.margin * _clip(margin_change / cfg.full_margin_change)
        )
        reasons = [
            f"Results for {now.end:%b %Y} ({now.basis}) against a year before: {said}, revenue "
            f"{revenue_growth:+.1f}%, net margin {margin_change:+.1f} points to {now.margin:.1f}%."
        ]
        surprise = growth_pct(profit, books.notes.get("estimate_net_profit"))
        if surprise is not None:
            score = (score + _clip(surprise / cfg.full_surprise_pct)) / 2
            word = "above" if surprise >= 0 else "below"
            reasons.append(f"Net profit was {abs(surprise):.1f}% {word} the entered estimate.")
            metrics["surprise"] = "POSITIVE" if surprise > 0 else "NEGATIVE" if surprise else "NONE"
            metrics["surprise_pct"] = round(surprise, 2)
        metrics |= {
            "revenue_growth_pct": round(revenue_growth, 2),
            "profit_growth_pct": None if profit_growth is None else round(profit_growth, 2),
            "margin_change": round(margin_change, 2),
            "margin": "IMPROVED" if margin_change > 0 else "WORSENED" if margin_change else "SAME",
        }
        return score, reasons, metrics


def _picture(books: Books) -> dict[str, Any]:
    """Everything known about the company, also what is only context, and what is missing."""
    now = books.latest
    assert now is not None
    out: dict[str, Any] = {
        "quarter": str(now.end), "basis": now.basis, "figures_crore": dict(now.figures),
        "net_margin_pct": None if now.margin is None else round(now.margin, 2),
        "surprise": "UNKNOWN", "ratios": dict(books.ratios), "entered": dict(books.notes),
    }  # fmt: skip
    if books.years:
        year, before = books.years[-1], reports.same_period_before(books.years)
        out["year"] = {"end": str(year.end), **year.figures}
        if before is not None:
            for name in ("revenue", "net_profit", "cash_from_operations"):
                change = growth_pct(year.figures.get(name), before.figures.get(name))
                if change is not None:
                    out["year"][f"{name}_growth_pct"] = round(change, 2)
    wanted = (*reports.NOTE_NUMBERS, *reports.NOTE_TEXTS)
    out["unknown"] = [name for name in wanted if name not in books.notes]
    return out
