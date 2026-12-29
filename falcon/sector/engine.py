"""Module 15: is the stock's sector gaining or losing, and does the stock lead its sector?

Rules, all with provisional numbers:

1. Sector trend: the order of price, 20 EMA and 50 EMA, and the size of the last month's move.
2. Sector against NIFTY over 60 and 10 sessions. The two together give the rotation phase.
3. Stock against its sector, measured the same way. The top quarter of a sector are leaders.
4. A fresh 20-session high or low of the sector is a breakout or breakdown.
5. Relative strength alone gives no direction: a stock that merely falls less than others is
   no reason to buy a call. So the bias must not go against the sector's own trend.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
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
from falcon.core.config import load as load_config
from falcon.sector.config import SectorConfig
from falcon.sector.series import Problem
from falcon.sector.strength import Break, Phase
from falcon.sector.view import MarketView, SectorReading, view_of

_BREAK = {Break.BREAKOUT: 1.0, Break.BREAKDOWN: -1.0, Break.NONE: 0.0}
NAMED = 3


def say(name: str) -> str:
    return {"it": "IT", "fmcg": "FMCG", "psu_banks": "PSU banks"}.get(name, name.replace("_", " "))


class SectorEngine:
    name = "sector"
    components = (Component.REGIME,)

    def __init__(self, config: SectorConfig | None = None) -> None:
        self._config = config

    @property
    def config(self) -> SectorConfig:
        if self._config is None:
            self._config = load_config("sector", SectorConfig)
        return self._config

    def evaluate(
        self, stock: Stock, as_of: datetime, data: MarketData, universe: Universe
    ) -> Sequence[Evidence]:
        view = view_of(data, universe, as_of, self.config)
        return (self._evaluate(stock, view),)

    def _unknown(
        self, stock: Stock, view: MarketView, why: str, status: DataStatus = DataStatus.UNKNOWN
    ) -> Evidence:
        return Evidence.unknown(
            Component.REGIME, self.name, stock.symbol, view.as_of, why, status
        )

    def _evaluate(self, stock: Stock, view: MarketView) -> Evidence:
        cfg = self.config
        name = cfg.sector_by_symbol.get(stock.symbol)
        if name is None:
            return self._unknown(stock, view, f"{stock.symbol} has no sector in sector.yaml.")
        own = view.series(stock.instrument_key)
        if isinstance(own, Problem):
            return self._unknown(stock, view, f"{own.why}.", own.status)
        sector = view.sector(name)
        if isinstance(sector, Problem):
            return self._unknown(stock, view, f"Sector: {sector.why}.", sector.status)
        ranking = view.ranking(name)
        mine = ranking.get(stock.symbol)
        if mine is None:
            return self._unknown(stock, view, f"{stock.symbol}: too little price history.")

        w = cfg.weights
        score = (
            w.sector_trend * sector.trend
            + w.sector_relative * sector.relative.score
            + w.stock_relative * mine.score
            + w.breakout * _BREAK[sector.broke]
        )
        bias = Bias.NEUTRAL
        warnings: list[str] = []
        if abs(score) >= cfg.neutral_below:
            if score * sector.trend > 0:
                bias = Bias.BULLISH if score > 0 else Bias.BEARISH
            else:
                word = "strong" if score > 0 else "weak"
                warnings.append(f"Only relatively {word}: the sector itself moves the other way.")

        place = list(ranking).index(stock.symbol) + 1
        role = self._role(place, len(ranking), mine.score)
        leaders = [s for s in ranking if ranking[s].score > 0][:NAMED]
        if bias is Bias.BULLISH and role == "LAGGARD":
            warnings.append(f"The stock lags its sector. Stronger: {', '.join(leaders)}.")
        if bias is Bias.BEARISH and role == "LEADER":
            warnings.append("The stock holds up better than its sector.")
        missing = len(view.members(name)) - len(ranking)
        if missing:
            warnings.append(f"{missing} stocks of the sector have no usable prices.")
        places = list(view.sectors)
        phase = sector.relative.phase
        measure = "index" if sector.from_index else "average of its F&O stocks"
        reasons = [
            f"Sector {say(name)} ({measure}) is {phase.lower()}: "
            f"{sector.relative.long_pct:+.1f}% against NIFTY in {cfg.long_sessions} sessions, "
            f"{sector.relative.short_pct:+.1f}% in {cfg.short_sessions}. "
            f"Rank {places.index(name) + 1} of {len(places)} sectors.",
            f"{stock.symbol} against its sector: {mine.long_pct:+.1f}% and {mine.short_pct:+.1f}%. "
            f"Rank {place} of {len(ranking)}.",
        ]
        if sector.phase_before and sector.phase_before is not phase:
            reasons.append(
                f"The sector went from {sector.phase_before.lower()} to {phase.lower()} "
                f"within {cfg.rotation_sessions} sessions."
            )
        if sector.level is not None:
            reasons.append(f"Sector {sector.broke.lower()} past {sector.level:.2f}.")
        market = view.benchmark
        assert not isinstance(market, Problem)
        used = {s.name: s for s in (own, sector.series, market)}
        return Evidence(
            component=Component.REGIME, engine=self.name, symbol=stock.symbol, as_of=view.as_of,
            status=DataStatus.VALID, bias=bias, strength=min(abs(score), 1.0),
            reasons=tuple(reasons), warnings=tuple(warnings),
            invalidation=self._invalidation(bias, sector),
            metrics={
                "score": round(score, 4),
                "sector": name, "sector_source": sector.series.name,
                **summary(sector),
                "sector_rank": places.index(name) + 1, "sectors_ranked": len(places),
                "stock_vs_sector_long_pct": round(mine.long_pct, 2),
                "stock_vs_sector_short_pct": round(mine.short_pct, 2),
                "stock_vs_sector_score": round(mine.score, 4),
                "stock_rank": place, "stocks_ranked": len(ranking), "role": role,
                "leaders": leaders,
            },
            provenance=tuple(s.provenance(view.as_of) for s in used.values()),
        )  # fmt: skip

    def _role(self, place: int, count: int, score: float) -> str:
        """The first and last quarter, and only if they really beat or trail the sector."""
        cfg = self.config
        if count < cfg.min_peers:
            return "UNKNOWN"
        edge = max(1, int(count * cfg.leader_share))
        if place <= edge and score > 0:
            return "LEADER"
        if place > count - edge and score < 0:
            return "LAGGARD"
        return "MIDDLE"

    @staticmethod
    def _invalidation(bias: Bias, sector: SectorReading) -> tuple[str, ...]:
        if bias is Bias.NEUTRAL:
            return ()
        up = bias is Bias.BULLISH
        out = [f"The sector's trend turns {'down' if up else 'up'}."]
        if sector.level is not None:
            word = "below" if up else "above"
            if (sector.broke is Break.BREAKOUT) == up:
                out.append(f"The sector closes back {word} {sector.level:.2f}.")
        return tuple(out)


def summary(sector: SectorReading) -> dict[str, Any]:
    return {
        "phase": sector.relative.phase.value,
        "phase_before": sector.phase_before and sector.phase_before.value,
        "sector_trend": round(sector.trend, 4),
        "sector_vs_market_long_pct": round(sector.relative.long_pct, 2),
        "sector_vs_market_short_pct": round(sector.relative.short_pct, 2),
        "sector_vs_market_score": round(sector.relative.score, 4),
        "sector_break": sector.broke.value,
    }


def rotation(
    data: MarketData, universe: Universe, as_of: datetime, config: SectorConfig | None = None
) -> list[dict[str, Any]]:
    """Every readable sector, strongest first, with its leading stocks. For the dashboard."""
    view = view_of(data, universe, as_of, config or load_config("sector", SectorConfig))
    return [
        {
            "sector": name,
            **summary(reading),
            # Where an opportunity is developing: gaining on the market with its own trend up.
            "developing": reading.trend > 0
            and reading.relative.phase in (Phase.LEADING, Phase.IMPROVING),
            "leaders": [s for s, r in view.ranking(name).items() if r.score > 0][:NAMED],
        }
        for name, reading in view.sectors.items()
    ]
