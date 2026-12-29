"""Module 16: what kind of market is it? The same answer for every stock at one moment.

Direction gives the bias. High volatility and events lower the strength, because they make
any direction less dependable. Risk appetite is reported and does not change the score.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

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
from falcon.regime.config import RegimeConfig
from falcon.regime.market import Regime, read
from falcon.sector.config import SectorConfig
from falcon.sector.series import Problem
from falcon.sector.view import MarketView, view_of

_BIAS = {"BULLISH": Bias.BULLISH, "BEARISH": Bias.BEARISH, "SIDEWAYS": Bias.NEUTRAL}
_INVALIDATION = {
    Bias.BULLISH: ("NIFTY's trend turns down, or most F&O stocks fall below their average.",),
    Bias.BEARISH: ("NIFTY's trend turns up, or most F&O stocks rise above their average.",),
    Bias.NEUTRAL: (),
}


class RegimeEngine:
    name = "regime"
    components = (Component.REGIME,)

    def __init__(
        self, config: RegimeConfig | None = None, sectors: SectorConfig | None = None
    ) -> None:
        self._config = config
        self._sectors = sectors
        self._last: tuple[MarketView, Regime | Problem] | None = None

    @property
    def config(self) -> RegimeConfig:
        if self._config is None:
            self._config = load_config("regime", RegimeConfig)
        return self._config

    def regime(
        self, as_of: datetime, data: MarketData, universe: Universe
    ) -> Regime | Problem:
        if self._sectors is None:
            self._sectors = load_config("sector", SectorConfig)
        view = view_of(data, universe, as_of, self._sectors)
        last = self._last
        if last is None or last[0] is not view:
            last = self._last = (view, read(view, self.config))
        return last[1]

    def evaluate(
        self, stock: Stock, as_of: datetime, data: MarketData, universe: Universe
    ) -> Sequence[Evidence]:
        found = self.regime(as_of, data, universe)
        if isinstance(found, Problem):
            return (
                Evidence.unknown(
                    Component.REGIME, self.name, stock.symbol, as_of, f"{found.why}.", found.status
                ),
            )
        bias = _BIAS[found.direction]
        return (
            Evidence(
                component=Component.REGIME, engine=self.name, symbol=stock.symbol, as_of=as_of,
                status=DataStatus.VALID, bias=bias, strength=found.strength,
                reasons=found.reasons, warnings=found.warnings, invalidation=_INVALIDATION[bias],
                metrics={"labels": found.labels, **found.metrics},
                provenance=tuple(s.provenance(as_of) for s in found.used),
            ),
        )  # fmt: skip
