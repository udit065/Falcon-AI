"""Module 18: the chances and the expected result of one planned trade.

It follows `falcon.decision.engine.ProbabilityModel`. The numbers come from a model that was
trained on past trades of the same plan, tested on later days and approved by the owner. In
every other case the answer is None, which means UNKNOWN: an unproven number is never shown.

The trade is assumed to end as in the backtest's standard exit, which follows the paper trading
rules. The expected result is for one lot, which cannot be sold in parts: it closes at target 2,
at the first, breakeven or trailing stop, or when its time is up. The chance of the stop is that
of the first stop. Exits because the evidence turned are not in these numbers.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import datetime

from falcon.ai.config import load as load_ai
from falcon.ai.store import Loaded, ModelStore, default_store
from falcon.contracts import DataStatus, Evidence, OptionType, Probability, Stock, TradePlan
from falcon.core.clock import IST
from falcon.probability.features import FEATURES, features, points_of

log = logging.getLogger(__name__)
PURPOSE = "probability"


class ProbabilityEngine:
    def __init__(
        self,
        store: Callable[[], ModelStore | None] = default_store,
        version: int | None = None,
        max_age_days: float | None = None,
    ) -> None:
        self._open = store
        self._store: ModelStore | None = None
        self._version = version
        self._max_age = max_age_days
        self._known: tuple[datetime, Loaded | str] | None = None

    def _model(self, as_of: datetime) -> Loaded | str:
        if self._known is None or self._known[0] != as_of:
            if self._store is None:
                self._store = self._open()
            found: Loaded | str = "no approved model"
            if self._store:
                if self._version is None:
                    # Only needed once a model exists, and it loads the backtest package.
                    from falcon.backtest.config import load as load_backtest
                    from falcon.decision.config import load as load_decision
                    from falcon.probability.samples import version

                    self._version = version(load_backtest(), load_decision())
                age = self._max_age or load_ai().max_model_age_days
                found = self._store.usable([PURPOSE], as_of, self._version, age)[PURPOSE]
            if isinstance(found, str):
                log.info("Probabilities are UNKNOWN: %s.", found)
            self._known = (as_of, found)
        return self._known[1]

    def __call__(
        self, stock: Stock, plan: TradePlan, evidence: Sequence[Evidence], as_of: datetime
    ) -> Probability | None:
        model = self._model(as_of)
        if isinstance(model, str) or model.fitted.features != FEATURES:
            return None
        if any(e.symbol != stock.symbol or e.as_of > as_of for e in evidence):
            raise ValueError("The evidence is for another stock, or from later.")
        points = points_of([e for e in evidence if e.status is DataStatus.VALID])
        side, day = OptionType(plan.contract.kind), as_of.astimezone(IST).date()
        x = features(points, side, day, plan.contract.expiry)[None]
        fitted = model.fitted
        # A trade unlike all past ones, for example with a component that never had data then.
        if (x < fitted.low).any() or (x > fitted.high).any():
            return None
        chances = fitted.predict(x)
        full, then_closed, stopped, _ = (float(c) for c in chances[0])
        risk = plan.entry - plan.stop_loss
        expected = {name: float(fitted.expect(chances, name)[0]) for name in fitted.means}
        return Probability(
            target1=min(1.0, full + then_closed), target2=full,
            stop_loss=stopped,
            expected_pnl_per_lot=round(expected["r"] * risk * plan.contract.lot_size, 2),
            expected_holding_days=max(0.0, expected["days"]),
            calibrated=True, sample_size=fitted.samples,
            expected_move_pct=expected["move_r"] * risk / plan.entry * 100,
            expectancy_r=expected["r"], model_id=model.id,
        )  # fmt: skip
