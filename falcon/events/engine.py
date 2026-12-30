"""Module 12: what happened to the company lately, and what is coming.

Rules, all with provisional numbers:

1. Coming events are warnings, never a direction. They make any direction less certain.
2. Orders, promoter changes and regulatory news have a direction. A merger, a dividend or a
   split has none by itself.
3. An event counts only when the stock has since moved the same way by more than usual.
4. A news headline is unverified. It counts for half of what the owner entered with a source.
5. Many articles about one thing count once, and events that contradict each other cancel out.
6. Finding nothing is NEUTRAL only if the company's news were really looked up. Otherwise the
   answer is UNKNOWN.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

from falcon.contracts import (
    Bias,
    Component,
    DataStatus,
    Evidence,
    ExternalItem,
    MarketData,
    Provenance,
    Stock,
    Universe,
)
from falcon.core.clock import IST
from falcon.core.external import external_data
from falcon.events.calendar import ANNOUNCEMENTS, Outlook, outlook
from falcon.events.config import EventsConfig, load
from falcon.events.kinds import EventType, classify
from falcon.events.upstox import ACTIONS
from falcon.fundamentals.reaction import Reaction, reaction

NEWS = "news"  # written by falcon.news
_NOT_NEWS = (EventType.RESULTS, EventType.BOARD_MEETING)  # Module 11 judges results.


@dataclass(frozen=True)
class Happened:
    type: EventType
    sign: int
    text: str
    verified: bool
    start: datetime  # The market can have known it from here
    end: datetime  # and surely did from here.
    item: ExternalItem


class EventsEngine:
    name = "events"
    components = (Component.EVENTS_NEWS,)

    def __init__(self, config: EventsConfig | None = None) -> None:
        self._config = config

    @property
    def config(self) -> EventsConfig:
        if self._config is None:
            self._config = load()
        return self._config

    def evaluate(
        self, stock: Stock, as_of: datetime, data: MarketData, universe: Universe
    ) -> Sequence[Evidence]:
        return (self._evaluate(stock, as_of, data),)

    def _evaluate(self, stock: Stock, as_of: datetime, data: MarketData) -> Evidence:
        cfg = self.config
        coming = outlook(stock, as_of, data, cfg, cfg.lookahead_days)
        happened = self._happened(stock, as_of, data)
        judged = [
            (e, self._score(e, stock, as_of, data)) for e in happened if e.sign
        ]  # fmt: skip
        counted = [(e, *s) for e, s in judged if not isinstance(s, str) and s[0]]
        good = max((c for c in counted if c[1] > 0), key=lambda c: c[1], default=None)
        bad = min((c for c in counted if c[1] < 0), key=lambda c: c[1], default=None)
        metrics = self._metrics(coming, happened, judged)
        warnings = [*(f"Coming up: {e.name} on {e.on:%d %b}." for _, e in coming.events)]
        warnings += coming.gaps
        reasons = [_say(e) for e in happened]
        looked, why, status = self._looked(stock, as_of, data)

        def evidence(status: DataStatus, bias: Bias, strength: float | None, **more) -> Evidence:
            return Evidence(
                component=Component.EVENTS_NEWS, engine=self.name, symbol=stock.symbol,
                as_of=as_of, status=status, bias=bias, strength=strength, metrics=metrics,
                warnings=tuple(warnings), **more,
            )  # fmt: skip

        chosen = good or bad
        if good and bad:
            warnings.append("Good and bad events contradict each other.")
        elif chosen is not None:
            event, score, found = chosen
            strength = abs(score) * (cfg.upcoming_factor if coming.events else 1)
            up = score > 0
            return evidence(
                DataStatus.VALID, Bias.BULLISH if up else Bias.BEARISH, strength,
                reasons=(
                    _say(event),
                    f"The stock moved {found.move_pct:+.1f}% since, "
                    f"{abs(found.usual_moves):.1f} times its usual move.",
                    *(r for r in reasons if r != _say(event)),
                ),
                invalidation=(
                    f"The stock closes {'below' if up else 'above'} {found.base:.2f}, its price "
                    f"before the {event.type.label} news.",
                ),
                provenance=(event.item.provenance, found.provenance),
            )  # fmt: skip
        if looked is None:
            warnings.append(why)
            return evidence(status, Bias.UNKNOWN, None, reasons=tuple(reasons))
        unjudged = [s for _, s in judged if isinstance(s, str)]
        if unjudged and len(unjudged) == len(judged):
            warnings.append(f"The market's reaction is unknown: {unjudged[0]}.")
            return evidence(DataStatus.UNKNOWN, Bias.UNKNOWN, None, reasons=tuple(reasons))
        if judged and not counted:
            reasons.append("The price does not confirm a direction.")
        return evidence(
            DataStatus.VALID, Bias.NEUTRAL, 0.0,
            reasons=tuple(reasons) or ("No company event was found in the last days.",),
            provenance=(
                looked, *dict.fromkeys(e.item.provenance for e in happened),
            ),
        )  # fmt: skip

    def _looked(
        self, stock: Stock, as_of: datetime, data: MarketData
    ) -> tuple[Provenance | None, str, DataStatus]:
        """Whether the company's news were looked up lately."""
        checked = external_data(data).external_checked(NEWS, stock.symbol, as_of)
        if checked is None:
            return None, "The company's news have not been looked up.", DataStatus.UNKNOWN
        if as_of - checked > timedelta(hours=self.config.max_news_age_hours):
            when = f"{checked.astimezone(IST):%d %b %H:%M}"
            return None, f"The company's news were last looked up at {when}.", DataStatus.STALE
        source = Provenance(source="news-look-up", data_ts=checked, received_ts=checked)
        return source, "", DataStatus.VALID

    def _happened(self, stock: Stock, as_of: datetime, data: MarketData) -> list[Happened]:
        """Newest first."""
        cfg, outside = self.config, external_data(data)
        since = as_of - timedelta(days=cfg.recent_days)
        out = []
        for item in outside.external(ANNOUNCEMENTS, stock.symbol, as_of):
            p, told = item.payload, item.provenance.data_ts
            kind = EventType(p["type"])
            if kind in _NOT_NEWS:
                continue
            day = date.fromisoformat(p["date"]) if p.get("date") else None
            start = told
            if day is not None and day <= told.astimezone(IST).date():
                start = datetime.combine(day, datetime.min.time(), IST)
            if start >= since:
                text = p.get("text") or kind.label
                out.append(Happened(kind, p["sign"], text, p["verified"], start, told, item))
        for item in outside.external(ACTIONS, stock.symbol, as_of, since):
            p, told = item.payload, item.provenance.data_ts
            if p["announced"] and date.fromisoformat(p["announced"]) >= since.date():
                kind = EventType(p["type"])
                out.append(Happened(kind, 0, p["text"], True, told, told, item))
        for item in outside.external(NEWS, stock.symbol, as_of, since):
            p, told = item.payload, item.provenance.data_ts
            if p.get("shared_with", 1) > cfg.max_shared_stocks:
                continue
            found = classify(p["heading"])
            if found:
                out.append(Happened(*found, p["heading"], False, told, told, item))
        return sorted(out, key=lambda e: e.end, reverse=True)

    def _score(
        self, event: Happened, stock: Stock, as_of: datetime, data: MarketData
    ) -> tuple[float, Reaction] | str:
        """Signed strength, 0 when the price does not confirm it, or why it is unknown."""
        cfg = self.config
        found = reaction(
            data, stock.instrument_key, event.start, event.end, as_of, cfg.usual_move_sessions
        )
        if isinstance(found, str):
            return found
        moved = max(-1.0, min(1.0, found.usual_moves / cfg.full_reaction))
        fade = max(0.0, 1 - (found.sessions - 1) / cfg.fresh_sessions)
        if moved * event.sign < cfg.min_reaction:
            return 0.0, found
        weight = cfg.weights.get(event.type, 0.0)
        trust = 1.0 if event.verified else cfg.unverified_factor
        return moved * weight * trust * fade, found

    @staticmethod
    def _metrics(coming: Outlook, happened: list[Happened], judged: list) -> dict[str, Any]:
        scores = {id(e): None if isinstance(s, str) else round(s[0], 4) for e, s in judged}
        return {
            "upcoming": [
                {"type": kind.value, "name": e.name, "date": str(e.on)}
                for kind, e in coming.events
            ],
            "calendar_complete": not coming.gaps,
            "recent": [
                {
                    "type": e.type.value, "text": e.text, "verified": e.verified,
                    "expected": {1: "UP", 0: "UNCLEAR", -1: "DOWN"}[e.sign],
                    "at": e.end.isoformat(), "url": e.item.url, "score": scores.get(id(e)),
                }
                for e in happened[:10]
            ],
        }  # fmt: skip


def _say(event: Happened) -> str:
    source = "disclosed" if event.verified else "unverified"
    kind = event.type.label.capitalize()
    return f"{kind} on {event.end.astimezone(IST):%d %b} ({source}): {event.text}"
