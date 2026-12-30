"""Module 14: what recent news may mean for one stock.

Each headline is classified by fixed word lists (config/news.yaml), copies are joined and
outdated news is dropped. Of all stories on one topic only the strongest counts, so that a
loud day does not add up to certainty. Unverified news counts for less. When good and bad
news are both strong the answer is NEUTRAL, with a warning.

If company news or world news has not been looked up lately the answer is UNKNOWN or STALE:
the missing half could hold the reason not to trade. What was found is still shown.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from falcon.contracts import (
    Bias,
    Component,
    DataStatus,
    Evidence,
    MarketData,
    Provenance,
    Stock,
    Universe,
)
from falcon.core.clock import IST
from falcon.core.external import external_data
from falcon.global_markets.config import SectorGroups, load_sectors
from falcon.global_markets.engine import root
from falcon.news import config as settings
from falcon.news.config import Impact, NewsConfig, Turn
from falcon.news.sources import COMPANY_NEWS, WORLD_NEWS
from falcon.news.stories import COMPANY, Story, freshness_weight, stories, valid_until

NAMED = 3
KEPT = 10


@dataclass(frozen=True)
class Effect:
    """One story as it concerns one stock. `size` is from -1 (bad) to 1 (good)."""

    story: Story
    topic: str
    size: float

    @property
    def sentiment(self) -> str:
        return "POSITIVE" if self.size > 0 else "NEGATIVE" if self.size < 0 else "NEUTRAL"


def effect_of(
    story: Story, symbol: str, sector: str | None, weight: float, config: NewsConfig
) -> Effect:
    """The strongest of the story's topics for this stock."""
    size = weight * config.impact_weight[story.impact]
    size *= 1.0 if story.verified else config.unverified_factor
    size *= config.round_up_factor if story.round_up else 1.0
    found = []
    for view in story.views:
        on = -1.0 if view.topic == COMPANY else config.topics[view.topic].effect.on(symbol, sector)
        sign = {Turn.WORSE: 1.0, Turn.BETTER: -1.0, Turn.NEUTRAL: 0.0}[view.turn]
        found.append(Effect(story, view.topic, on * sign * size))
    return max(found, key=lambda e: abs(e.size))


def affected(story: Story, config: NewsConfig, sectors: SectorGroups) -> dict[str, str]:
    """The stock mapping of a world story: which stocks it helps or hurts beyond the market."""
    out = {}
    for symbol, sector in sectors.by_symbol.items():
        named = [
            v for v in story.views
            if symbol in config.topics[v.topic].effect.stocks
            or sector in config.topics[v.topic].effect.sectors
        ]  # fmt: skip
        effect = effect_of(story, symbol, sector, 1.0, config)
        if named and effect.size:
            out[symbol] = effect.sentiment
    return out


class NewsEngine:
    name = "news"
    components = (Component.EVENTS_NEWS,)

    def __init__(
        self, config: NewsConfig | None = None, sectors: SectorGroups | None = None
    ) -> None:
        self._config = config
        self._sectors = sectors
        self._last: tuple[Any, datetime, list[tuple[Story, float]]] | None = None
        self._lock = threading.Lock()

    @property
    def config(self) -> NewsConfig:
        if self._config is None:
            self._config = settings.load()
        return self._config

    @property
    def sectors(self) -> SectorGroups:
        if self._sectors is None:
            self._sectors = load_sectors()
        return self._sectors

    def world(self, as_of: datetime, data: MarketData) -> list[tuple[Story, float]]:
        """World stories that still count, with their weights. Read once per scan."""
        source = root(data)
        with self._lock:
            if self._last and self._last[0] is source and self._last[1] == as_of:
                return self._last[2]
            found = self._fresh(WORLD_NEWS, None, as_of, data)
            if found:
                self._last = (source, as_of, found)
            return found

    def _fresh(
        self, kind: str, symbol: str | None, as_of: datetime, data: MarketData
    ) -> list[tuple[Story, float]]:
        cfg = self.config
        since = as_of - timedelta(days=cfg.lookback_days)
        items = external_data(data).external(kind, symbol, as_of, since)
        told = stories(items, cfg, company=symbol is not None)
        weighed = [(s, freshness_weight(s, as_of, cfg)) for s in told]
        return [(s, w) for s, w in weighed if w > 0]

    def _look_ups(
        self, symbol: str, as_of: datetime, data: MarketData
    ) -> tuple[DataStatus, list[str], list[Provenance]]:
        """Whether both kinds were looked up lately enough to say that nothing is missing."""
        status, why, made = DataStatus.VALID, [], []
        for kind, about, label in (
            (COMPANY_NEWS, symbol, f"News about {symbol}"), (WORLD_NEWS, None, "World news"),
        ):  # fmt: skip
            at = external_data(data).external_checked(kind, about, as_of)
            if at is None:
                status = DataStatus.UNKNOWN
                why.append(f"{label} was never looked up.")
                continue
            if as_of - at > timedelta(minutes=self.config.max_check_age_minutes):
                if status is DataStatus.VALID:
                    status = DataStatus.STALE
                why.append(f"{label} was last looked up on {at.astimezone(IST):%d %b at %H:%M}.")
            made.append(Provenance(source=f"{kind}-look-up", data_ts=at, received_ts=at))
        return status, why, made

    def evaluate(
        self, stock: Stock, as_of: datetime, data: MarketData, universe: Universe
    ) -> Sequence[Evidence]:
        cfg, symbol = self.config, stock.symbol
        sector = self.sectors.by_symbol.get(symbol)
        status, warnings, made = self._look_ups(symbol, as_of, data)
        fresh = [*self._fresh(COMPANY_NEWS, symbol, as_of, data), *self.world(as_of, data)]
        effects = [effect_of(s, symbol, sector, w, cfg) for s, w in fresh]
        effects.sort(key=lambda e: (-abs(e.size), -e.story.published.timestamp()))
        good, bad = self._side(effects, 1), self._side(effects, -1)
        score = good - bad
        telling = [e for e in effects if e.size]
        warnings += _cautions(effects)
        metrics: dict[str, Any] = {
            "score": round(score, 4), "good": round(good, 4), "bad": round(bad, 4),
            "stories": len(effects), "news": [self._row(e) for e in effects[:KEPT]],
        }  # fmt: skip
        lines = [_say(e) for e in telling[:NAMED]]
        if status is not DataStatus.VALID:
            return (
                Evidence(
                    component=Component.EVENTS_NEWS, engine=self.name, symbol=symbol, as_of=as_of,
                    status=status, bias=Bias.UNKNOWN, strength=None, reasons=tuple(lines),
                    warnings=tuple(warnings), metrics=metrics,
                ),
            )  # fmt: skip

        bias = Bias.NEUTRAL
        if min(good, bad) >= cfg.conflict_from:
            warnings.append("Good and bad news are both strong, so news gives no direction.")
        elif abs(score) >= cfg.neutral_below:
            bias = Bias.BULLISH if score > 0 else Bias.BEARISH
        if not lines:
            lines = [f"No fresh news with a clear direction for {symbol}."]
        turns = ("The news is denied or reversed, or it becomes outdated.",)
        return (
            Evidence(
                component=Component.EVENTS_NEWS, engine=self.name, symbol=symbol, as_of=as_of,
                status=DataStatus.VALID, bias=bias, strength=min(abs(score), 1.0),
                reasons=tuple(lines), warnings=tuple(warnings),
                invalidation=() if bias is Bias.NEUTRAL else turns, metrics=metrics,
                provenance=(*made, *(e.story.provenance for e in telling[:KEPT])),
            ),
        )  # fmt: skip

    @staticmethod
    def _side(effects: Sequence[Effect], sign: int) -> float:
        """The strongest story of each topic, joined so that the whole never passes 1."""
        strongest: dict[str, float] = {}
        for e in effects:
            if e.size * sign > 0:
                strongest[e.topic] = max(strongest.get(e.topic, 0.0), abs(e.size))
        rest = 1.0
        for size in strongest.values():
            rest *= 1 - size
        return 1 - rest

    def _row(self, effect: Effect) -> dict[str, Any]:
        """The classification that the requirement document asks for."""
        s, cfg = effect.story, self.config
        topic = "Company news" if effect.topic == COMPANY else cfg.topics[effect.topic].label
        return {
            "headline": s.headline, "topic": topic, "sentiment": effect.sentiment,
            "impact": s.impact.value, "duration": s.duration.value, "reliability": s.reliability,
            "published": s.published.isoformat(), "valid_until": valid_until(s, cfg).isoformat(),
            "outlets": list(s.outlets), "copies": s.copies, "url": s.url,
            "size": round(effect.size, 4),
        }  # fmt: skip


def _say(effect: Effect) -> str:
    s = effect.story
    word = {"POSITIVE": "Good", "NEGATIVE": "Bad"}[effect.sentiment]
    return (
        f"{word} news, {s.impact.value.lower()} impact, {s.reliability.lower()}, "
        f'{s.published.astimezone(IST):%d %b %H:%M}: "{s.headline}"'
    )


def _cautions(effects: Sequence[Effect]) -> list[str]:
    out = []
    big = [e for e in effects if e.story.impact in (Impact.HIGH, Impact.CRITICAL)]
    if big:
        out.append("News with a high impact is out: prices and option premiums can jump.")
    if any(e.size and not e.story.verified for e in effects):
        out.append("Some of this news is unverified.")
    return out
