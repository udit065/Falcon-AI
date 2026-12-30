"""Module 17 as evidence: what the validated and approved models say about one stock.

Without such a model the answer is UNKNOWN, never a guess. The strength is the models'
confidence. It is not the chance that a trade succeeds; that is Module 18.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta

import numpy as np

from falcon.ai.config import AiConfig, load
from falcon.ai.features import DAILY, INTRADAY, VERSION, Bars, Seen, features
from falcon.ai.store import Loaded, ModelStore, default_store
from falcon.ai.tasks import TASKS, Task
from falcon.contracts import (
    Bias,
    Component,
    DataStatus,
    Evidence,
    MarketData,
    Provenance,
    Stock,
    Timeframe,
    Universe,
)
from falcon.core.config import load as load_config
from falcon.sector.config import SectorConfig


def look(data: MarketData, key: str, as_of: datetime) -> Seen | None:
    # One more than needed on both sides: today's own daily bar is left out later.
    daily = Bars.of(data.candles(key, Timeframe.D1, as_of, DAILY + 1), Timeframe.D1)
    bars = Bars.of(data.candles(key, Timeframe.M15, as_of, INTRADAY), Timeframe.M15)
    return features(daily, bars, as_of) if len(daily) and len(bars) else None


def answer(loaded: Loaded, task: Task, seen: Seen) -> np.ndarray | str:
    """The chance of each class, or why the model cannot say."""
    if not task.applies(seen):
        return "does not apply now"
    if loaded.fitted.features != task.features or loaded.fitted.classes != task.classes:
        return "was trained for another version of this task"
    x = np.array([[seen[name] for name in task.features]])
    if not np.isfinite(x).all():
        return "has no volume data"
    if (x < loaded.fitted.low).any() or (x > loaded.fitted.high).any():
        return "has never seen a situation like this"
    return loaded.fitted.predict(x)[0]


class AiEngine:
    name = "ai"
    components = (Component.AI_MODEL,)

    def __init__(
        self,
        store: Callable[[], ModelStore | None] = default_store,
        config: AiConfig | None = None,
    ) -> None:
        self._open = store
        self._store: ModelStore | None = None
        self._config = config
        self._known: tuple[datetime, Mapping[str, Loaded | str]] | None = None

    def _models(self, as_of: datetime, cfg: AiConfig) -> Mapping[str, Loaded | str]:
        """Read once for each scan, so that an approval counts from the next one."""
        if self._known is None or self._known[0] != as_of:
            if self._store is None:
                self._store = self._open()
            found = (
                self._store.usable(TASKS, as_of, VERSION, cfg.max_model_age_days)
                if self._store
                else dict.fromkeys(TASKS, "no approved model")
            )
            self._known = (as_of, found)
        return self._known[1]

    def evaluate(
        self, stock: Stock, as_of: datetime, data: MarketData, universe: Universe
    ) -> Sequence[Evidence]:
        cfg = self._config = self._config or load()

        def unknown(why: str, status: DataStatus = DataStatus.UNKNOWN) -> Sequence[Evidence]:
            return (
                Evidence.unknown(Component.AI_MODEL, self.name, stock.symbol, as_of, why, status),
            )

        models = self._models(as_of, cfg)
        ready = {n: m for n, m in models.items() if isinstance(m, Loaded)}
        if not any(TASKS[n].points for n in ready):
            reasons = sorted({m for n, m in models.items() if isinstance(m, str)})
            return unknown(f"No AI model can be used: {'; '.join(reasons)}.")
        seen = look(data, stock.instrument_key, as_of)
        if seen is None:
            return unknown("The AI models need 61 days of prices and today's prices.")
        if as_of - seen.price_at > timedelta(minutes=cfg.max_price_age_minutes):
            return unknown(
                f"The newest price is from {seen.price_at:%d %b %H:%M}.", DataStatus.STALE
            )

        leans, said, silent = {}, {}, []
        market: Seen | None = None
        for name, model in ready.items():
            task, view = TASKS[name], seen
            if task.index:
                key = load_config("sector", SectorConfig).benchmark
                market = market or look(data, key, as_of)
                if market is None:
                    silent.append(f"The {name} model has no NIFTY prices.")
                    continue
                view = market
            chances = answer(model, task, view)
            if isinstance(chances, str):
                silent.append(f"The {name} model {chances}.")
                continue
            said[name] = {
                "model": model.id,
                "chances": dict(zip(task.classes, np.round(chances, 4).tolist(), strict=True)),
                "usual": dict(
                    zip(task.classes, np.round(model.fitted.base, 4).tolist(), strict=True)
                ),
            }
            if task.points:
                leans[name] = float((chances - model.fitted.base) @ np.array(task.points(view)))
        if not leans:
            return unknown(" ".join(silent))

        lean = float(np.mean(list(leans.values())))
        bias = Bias.BULLISH if lean > 0 else Bias.BEARISH
        if abs(lean) < cfg.neutral_below:
            bias = Bias.NEUTRAL
        strength = 0.0 if bias is Bias.NEUTRAL else min(1.0, abs(lean) / cfg.full_lean)
        reasons = [_reason(n, said[n]) for n in said]
        if any(x * lean < 0 for x in leans.values()):
            silent.append("The AI models disagree with each other, which lowers the strength.")
        return (
            Evidence(
                component=Component.AI_MODEL, engine=self.name, symbol=stock.symbol, as_of=as_of,
                status=DataStatus.VALID, bias=bias, strength=strength, reasons=tuple(reasons),
                warnings=tuple(silent),
                invalidation=(
                    ()
                    if bias is Bias.NEUTRAL
                    else (f"The AI models no longer lean {bias.lower()} at a later scan.",)
                ),
                metrics={
                    "ai_confidence": round(strength, 4),
                    "leans": {n: round(x, 4) for n, x in leans.items()},
                    "predictions": said,
                },
                provenance=(
                    Provenance(
                        source="candles", data_ts=seen.price_at, received_ts=as_of
                    ),
                ),
            ),
        )  # fmt: skip


def _reason(name: str, said: Mapping) -> str:
    """The outcome that the model raises most above its usual share."""
    usual = said["usual"]
    top = max(said["chances"], key=lambda c: said["chances"][c] - usual[c])
    return (
        f"The {name} model gives {top} {said['chances'][top]:.0%}; "
        f"its usual share is {usual[top]:.0%}."
    )
