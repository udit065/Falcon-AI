"""Module 10 as evidence: are big investors buying or selling?

The score uses disclosed facts alone: FII and DII trading and futures positions of the whole
market, and the shareholding and deals of this stock. What price and volume suggest is shown
next to it as inferred, and never changes the bias or the strength.

Without fresh FII trading there is no answer: a quarterly shareholding alone is too old to say
what institutions do now.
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
    ExternalData,
    ExternalItem,
    MarketData,
    Provenance,
    Stock,
    Timeframe,
    Universe,
)
from falcon.core.clock import IST
from falcon.core.external import external_data
from falcon.institutional import analysis, sources
from falcon.institutional.analysis import Gap, Reading, disclosed
from falcon.institutional.config import InstitutionalConfig, load

_NAMES = {
    "fii_cash": "FII share trading", "dii_cash": "DII share trading",
    "fii_futures": "FII futures positions", "ownership": "Shareholding",
    "deals": "Bulk and block deals",
}  # fmt: skip
_INVALIDATION = {
    Bias.BULLISH: ("FIIs turn to net selling, or institutions disclose sales of this stock.",),
    Bias.BEARISH: ("FIIs turn to net buying, or institutions disclose purchases of this stock.",),
    Bias.NEUTRAL: (),
}


class InstitutionalEngine:
    name = "institutional"
    components = (Component.INSTITUTIONAL,)

    def __init__(self, config: InstitutionalConfig | None = None) -> None:
        self._config = config

    @property
    def config(self) -> InstitutionalConfig:
        if self._config is None:
            self._config = load()
        return self._config

    def evaluate(
        self, stock: Stock, as_of: datetime, data: MarketData, universe: Universe
    ) -> Sequence[Evidence]:
        cfg, known = self.config, external_data(data)
        today = as_of.astimezone(IST).date()
        # Every item is stored on or after the day it is about, so this misses no recent day.
        lately = as_of - timedelta(days=2 * cfg.flow_sessions + 20)
        fii = disclosed(known.external(sources.FII, None, as_of, lately))
        dii = disclosed(known.external(sources.DII, None, as_of, lately))
        cash = analysis.flow("FIIs", fii, sources.CASH, today, cfg)
        if isinstance(cash, Gap):
            why = f"FII share trading is {cash.status}: {cash.why}."
            return (
                Evidence.unknown(
                    Component.INSTITUTIONAL, self.name, stock.symbol, as_of, why, cash.status
                ),
            )

        def files(kind: str) -> Any:
            notes = known.external(sources.COVERAGE[kind], None, as_of)
            return analysis.covered_since(notes, today, cfg)

        def items(kind: str) -> list[ExternalItem]:
            return disclosed(known.external(kind, stock.symbol, as_of))

        bars = data.candles(stock.instrument_key, Timeframe.D1, as_of, cfg.turnover_sessions)
        parts: dict[str, Reading | Gap] = {
            "fii_cash": cash,
            "dii_cash": analysis.flow("DIIs", dii, sources.CASH, today, cfg),
            "fii_futures": analysis.futures_position(fii, sources.STOCK_FUTURES, today, cfg),
            "ownership": analysis.ownership(items(sources.SHAREHOLDING), today, cfg),
            "deals": analysis.deals(
                items(sources.DEAL), files(sources.DEAL),
                analysis.usual_turnover(bars, cfg), today, cfg,
            ),
        }  # fmt: skip
        weights = cfg.weights.model_dump()
        readings = {k: v for k, v in parts.items() if isinstance(v, Reading)}
        score = sum(weights[k] * r.score for k, r in readings.items())
        warnings = [
            f"{_NAMES[k]}: {v.status}, {v.why}." for k, v in parts.items() if isinstance(v, Gap)
        ]
        for reading in readings.values():
            warnings += reading.warnings
        bias = Bias.NEUTRAL
        if abs(score) >= cfg.neutral_below:
            bias = Bias.BULLISH if score > 0 else Bias.BEARISH
        own = [r for k, r in readings.items() if k in ("ownership", "deals") and r.used]
        if not own:
            warnings.append("Nothing here is about this stock itself, only the whole market.")
        elif bias is not Bias.NEUTRAL and all(r.score * score < 0 for r in own):
            warnings.append("What is disclosed about this stock points the other way.")

        insiders = analysis.insiders(items(sources.INSIDER), files(sources.INSIDER), today, cfg)
        pledge = analysis.pledge(items(sources.PLEDGE), files(sources.PLEDGE))
        if not isinstance(pledge, Gap) and (pledge["change_points"] or 0) > 0:
            warnings.append(
                f"Promoters pledged more of their shares: now {pledge['pledged_pct']:.1f}%."
            )
        index = analysis.futures_position(fii, sources.INDEX_FUTURES, today, cfg)
        facts = {
            **{k: _shown(v) for k, v in parts.items()},
            "fii_index_futures": _shown(index),
            "fii_options": analysis.option_position(fii, today, cfg),
            "insider_trades": _shown(insiders),
            "pledge": _shown(pledge),
            "radar": [label for r in readings.values() for label in r.radar],
        }
        return (
            Evidence(
                component=Component.INSTITUTIONAL, engine=self.name, symbol=stock.symbol,
                as_of=as_of, status=DataStatus.VALID, bias=bias, strength=min(abs(score), 1.0),
                reasons=tuple(r.reason for r in readings.values()), warnings=tuple(warnings),
                invalidation=_INVALIDATION[bias],
                metrics={
                    "score": round(score, 4),
                    "disclosed": facts,
                    "inferred": self._inferred(stock, as_of, known),
                },
                provenance=_origins(readings.values()),
            ),
        )  # fmt: skip

    def _inferred(self, stock: Stock, as_of: datetime, known: ExternalData) -> dict[str, Any]:
        found = [
            i for i in known.external(sources.INFERRED, stock.symbol, as_of,
                                      as_of - timedelta(days=30))
            if not i.disclosed
        ]  # fmt: skip
        if not found:
            return {"status": "UNKNOWN", "why": "no data"}
        newest = max(found, key=lambda i: i.payload["through"]).payload
        through = datetime.fromisoformat(newest["through"]).date()
        today = as_of.astimezone(IST).date()
        if analysis.missed_weekdays(through, today) > self.config.max_missed_weekdays:
            return {"status": "STALE", "why": f"the newest is from {through}"}
        return {**newest, "note": "Inferred from price and volume. Nobody disclosed this."}


def _shown(value: Reading | Gap | dict[str, Any]) -> dict[str, Any]:
    if isinstance(value, Gap):
        return {"status": value.status.value, "why": value.why}
    if isinstance(value, Reading):
        return {"score": round(value.score, 4), **value.metrics}
    return value


def _origins(readings) -> tuple[Provenance, ...]:
    """The newest item of each source."""
    newest: dict[str, Provenance] = {}
    for reading in readings:
        for item in reading.used:
            origin = item.provenance
            if origin.source not in newest or origin.data_ts > newest[origin.source].data_ts:
                newest[origin.source] = origin
    return tuple(newest.values())
