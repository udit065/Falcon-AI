"""Builds the training samples from stored prices, with the same features as live use."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime

import numpy as np

from falcon.ai.config import AiConfig
from falcon.ai.features import Bars, features
from falcon.ai.models import Dataset
from falcon.ai.tasks import TASKS, Task
from falcon.contracts import MarketData, Timeframe
from falcon.data.sessions import at, in_session

_SPLIT = 0.35  # As in the features: such a move is not a real one.


def build(
    data: MarketData, days: Mapping[str, Sequence[date]], end: datetime, cfg: AiConfig,
    tasks: Sequence[Task], progress: Callable[[int, int], None] = lambda done, total: None,
) -> dict[str, Dataset]:  # fmt: skip
    """One dataset per task. `days` says on which days each instrument may be learnt from,
    which for a stock are the days it was in the F&O list. Prices after `end` are not read."""
    rows: dict[str, list[tuple[int, int, int, np.ndarray]]] = {t.name: [] for t in tasks}
    for count, (key, own) in enumerate(days.items(), 1):
        span = (end.date() - min(own)).days + 120 if own else 0
        daily = Bars.of(data.candles(key, Timeframe.D1, end, span), Timeframe.D1)
        bars = Bars.of(data.candles(key, Timeframe.M15, end, span * 25), Timeframe.M15)
        for day in own if len(daily) and len(bars) else ():
            later = int(np.searchsorted(daily.day, day.toordinal(), side="right"))
            for clock in cfg.scan_times:
                as_of = at(day, clock)
                if as_of > end or not in_session(key, as_of):
                    continue
                seen = features(daily, bars, as_of)
                if seen is None or (as_of - seen.price_at).total_seconds() > 1800:
                    continue
                for task in tasks:
                    closes = daily.close[later : later + task.horizon]
                    if len(closes) < task.horizon or not task.applies(seen):
                        continue
                    before = daily.close[later - 1 : later + task.horizon - 1]
                    gaps = np.log(daily.open[later : later + task.horizon] / before)
                    x = np.array([seen[name] for name in task.features])
                    if np.abs(gaps).max() > _SPLIT or not np.isfinite(x).all():
                        continue
                    known = int(daily.day[later + task.horizon - 1])
                    rows[task.name].append((day.toordinal(), known, task.label(seen, closes), x))
        progress(count, len(days))
    return {name: _dataset(TASKS[name], found) for name, found in rows.items()}


def _dataset(task: Task, rows: list[tuple[int, int, int, np.ndarray]]) -> Dataset:
    rows.sort(key=lambda r: r[0])
    return Dataset(
        x=np.array([r[3] for r in rows]).reshape(len(rows), len(task.features)),
        y=np.array([r[2] for r in rows], dtype=int), day=np.array([r[0] for r in rows], dtype=int),
        end=np.array([r[1] for r in rows], dtype=int), features=task.features,
        classes=task.classes,
    )  # fmt: skip
