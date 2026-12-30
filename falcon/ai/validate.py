"""Decides whether a model may be offered for approval.

1. The last part of the days is the holdout. Nothing is chosen with it, and it is used once.
2. Walk-forward on the rest: train on everything before, predict the next days, again and
   again. A training sample whose answer became known on a test day is left out.
3. The model must beat the better of two simple baselines: the plain frequencies, and the
   fixed rule. The gain must be larger than luck explains, given how many models were tried.
4. Its probabilities must match what happened: of the cases given 60%, about 60% occur.

Every reason against a model is listed. It is validated only when there is none. The model
that is stored is the very one that was tested on the holdout.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from pydantic import BaseModel

from falcon.ai.config import ValidationConfig
from falcon.ai.models import BASELINES, CANDIDATES, Dataset, Fitted, Rule, fit, losses


class Range(BaseModel):
    low: float
    mean: float
    high: float


class Bin(BaseModel):
    predicted: float
    actual: float
    samples: int


class Reliability(BaseModel):
    """Predictions of one outcome against how often it happened."""

    error: float  # the average gap, weighted by samples
    bins: list[Bin]


class Fold(BaseModel):
    train_until: date
    test_from: date
    test_to: date
    train_samples: int
    test_samples: int
    gain: float | None  # of the chosen model over the baseline, in log loss


class Tested(BaseModel):
    """How the chosen model did on days it had not seen."""

    samples: int
    days: int
    gain: Range | None
    reliability: dict[str, Reliability]
    # Predicted against actual average result, where the task has one.
    promised: float | None = None
    earned: Range | None = None


class Report(BaseModel):
    purpose: str
    about: str
    classes: list[str]
    features: list[str]
    data_from: date
    data_until: date
    holdout_from: date | None
    samples: int
    frequencies: dict[str, float]
    losses: dict[str, float]  # average walk-forward log loss of every candidate
    baseline: str | None
    chosen: str | None
    folds: list[Fold]
    walk_forward: Tested | None
    holdout: Tested | None
    warnings: list[str] = []
    against: list[str]

    @property
    def validated(self) -> bool:
        return not self.against


@dataclass(frozen=True)
class Question:
    """What is asked of a dataset besides its classes."""

    purpose: str
    about: str
    rule: Rule
    events: Mapping[str, tuple[int, ...]]  # the outcomes to calibrate, as sums of classes
    horizon: int  # sessions that a prediction looks ahead
    needs_skill: bool = True  # False: honest frequencies are already a useful answer
    result: str | None = None  # the value whose predicted average must not be too rosy


def cut(days: np.ndarray, cfg: ValidationConfig) -> tuple[list[np.ndarray], np.ndarray]:
    """The test periods of the walk-forward, and the holdout days."""
    size = max(1, math.ceil(len(days) * cfg.holdout_share))
    before, holdout = days[: max(0, len(days) - size)], days[max(0, len(days) - size) :]
    starts = range(cfg.train_days, len(before), cfg.test_days)
    return [before[s : s + cfg.test_days] for s in starts], holdout


def bootstrap(
    amount: np.ndarray, day: np.ndarray, block: int, cfg: ValidationConfig, tests: int = 1
) -> Range:
    """The range of the average. Whole runs of days are drawn, since neighbours are alike."""
    days, place = np.unique(day, return_inverse=True)
    total, count = np.bincount(place, weights=amount), np.bincount(place)
    size = min(block, len(days))
    rng = np.random.default_rng(cfg.seed)
    starts = rng.integers(0, len(days), (cfg.simulations, math.ceil(len(days) / size)))
    index = ((starts[:, :, None] + np.arange(size)) % len(days)).reshape(cfg.simulations, -1)
    index = index[:, : len(days)]
    means = total[index].sum(axis=1) / count[index].sum(axis=1)
    tail = (1 - cfg.confidence) / tests * 100
    return Range(
        low=float(np.percentile(means, tail)), mean=float(amount.mean()),
        high=float(np.percentile(means, 100 - tail)),
    )  # fmt: skip


def reliability(chance: np.ndarray, happened: np.ndarray, bins: int) -> Reliability:
    edges = np.unique(np.quantile(chance, np.linspace(0, 1, bins + 1)[1:-1]))
    group = np.searchsorted(edges, chance, side="right")
    found = [
        Bin(
            predicted=float(chance[group == g].mean()), actual=float(happened[group == g].mean()),
            samples=int((group == g).sum()),
        )
        for g in np.unique(group)
    ]  # fmt: skip
    error = sum(b.samples * abs(b.predicted - b.actual) for b in found) / len(chance)
    return Reliability(error=float(error), bins=found)


def _test(
    chances: np.ndarray, baseline: np.ndarray | None, promised: np.ndarray | None,
    data: Dataset, ask: Question, cfg: ValidationConfig, tests: int = 1,
) -> Tested:  # fmt: skip
    block = max(cfg.block_days, ask.horizon)
    gain = None
    if baseline is not None:
        better = losses(baseline, data.y) - losses(chances, data.y)
        gain = bootstrap(better, data.day, block, cfg, tests)
    return Tested(
        samples=len(data), days=len(np.unique(data.day)), gain=gain,
        reliability={
            name: reliability(
                chances[:, list(members)].sum(axis=1), np.isin(data.y, members), cfg.bins
            )
            for name, members in ask.events.items()
        },
        promised=None if promised is None else float(promised.mean()),
        earned=bootstrap(data.values[ask.result], data.day, block, cfg) if ask.result else None,
    )  # fmt: skip


def _pick(
    loss: Mapping[str, np.ndarray], day: np.ndarray, names: Sequence[str], block: int,
    cfg: ValidationConfig,
) -> str:  # fmt: skip
    """The simplest candidate, unless a more complex one is better by more than its noise."""
    best = names[0]
    for name in names[1:]:
        gain = bootstrap(loss[best] - loss[name], day, block, cfg)
        if gain.mean > 0 and gain.mean > (gain.high - gain.low) / 4:
            best = name
    return best


def validate(
    data: Dataset, ask: Question, cfg: ValidationConfig, *, threads: int = 0,
    problems: Sequence[str] = (), warnings: Sequence[str] = (),
) -> tuple[Report, Fitted | None]:  # fmt: skip
    """The verdict, and the model it is about. `problems` are reasons against that the caller
    knows, such as made-up prices."""
    days = np.unique(data.day)
    periods, held = cut(days, cfg)
    block = max(cfg.block_days, ask.horizon)

    parts: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
    folds: list[Fold] = []
    results: dict[str, list[np.ndarray]] = {}
    for period in periods:
        train = data.take(data.end < period[0])
        # An answer that becomes known in the holdout may not help to choose the model.
        rows = np.isin(data.day, period) & (data.end < held[0])
        if not len(train) or not rows.any():
            continue
        models = fit(train, ask.rule, cfg, threads)
        x = data.x[rows]
        # A candidate that could not be trained on so little data answers as the baseline.
        answers = {n: models.get(n, models[BASELINES[0]]).predict(x) for n in CANDIDATES}
        if ask.result:
            for name in CANDIDATES:
                expected = models.get(name, models[BASELINES[0]]).expect(answers[name], ask.result)
                results.setdefault(name, []).append(expected)
        parts.append((rows, answers))
        folds.append(
            Fold(
                train_until=date.fromordinal(int(train.end.max())),
                test_from=date.fromordinal(int(period[0])),
                test_to=date.fromordinal(int(period[-1])),
                train_samples=len(train), test_samples=int(rows.sum()), gain=None,
            )
        )  # fmt: skip

    report = Report(
        purpose=ask.purpose, about=ask.about, classes=list(data.classes),
        features=list(data.features),
        data_from=date.fromordinal(int(days[0])) if len(days) else date.min,
        data_until=date.fromordinal(int(data.end.max())) if len(days) else date.min,
        holdout_from=date.fromordinal(int(held[0])) if len(held) else None,
        samples=len(data),
        frequencies={
            c: float((data.y == i).mean()) if len(data) else 0.0
            for i, c in enumerate(data.classes)
        },
        losses={}, baseline=None, chosen=None, folds=folds, walk_forward=None, holdout=None,
        warnings=list(warnings), against=list(problems),
    )  # fmt: skip
    if not parts:
        need = math.ceil((cfg.train_days + cfg.min_test_blocks * block) / (1 - cfg.holdout_share))
        report.against.append(f"Only {len(days)} days with samples; about {need} are needed.")
        return report, None

    order = np.concatenate([np.flatnonzero(rows) for rows, _ in parts])
    tested = data.take(order)
    chances = {n: np.concatenate([a[n] for _, a in parts]) for n in CANDIDATES}
    loss = {n: losses(c, tested.y) for n, c in chances.items()}
    report.losses = {n: float(v.mean()) for n, v in loss.items()}
    baseline = min(BASELINES, key=lambda n: report.losses[n])
    trained = [n for n in CANDIDATES if n not in BASELINES]
    chosen = _pick(loss, tested.day, CANDIDATES if not ask.needs_skill else trained, block, cfg)
    report.baseline, report.chosen = baseline, chosen

    start = 0
    for fold, (rows, _) in zip(folds, parts, strict=True):
        stop = start + int(rows.sum())
        fold.gain = float((loss[baseline][start:stop] - loss[chosen][start:stop]).mean())
        start = stop
    promised = np.concatenate(results[chosen]) if ask.result else None
    report.walk_forward = walked = _test(
        chances[chosen], chances[baseline], promised, tested, ask, cfg, len(trained)
    )

    develop = data.take(data.end < held[0])
    final = fit(develop, ask.rule, cfg, threads)
    model = final.get(chosen)
    if model is None:
        report.against.append(f"{chosen} could not be trained on all days before the holdout.")
        return report, None
    last = data.take(data.day >= held[0])
    predicted = model.predict(last.x)
    report.holdout = _test(
        predicted, final[baseline].predict(last.x),
        model.expect(predicted, ask.result) if ask.result else None, last, ask, cfg,
    )  # fmt: skip
    report.against += _against(walked, report.holdout, folds, ask, block, cfg)
    return report, model


def _against(
    walked: Tested, holdout: Tested, folds: Sequence[Fold], ask: Question, block: int,
    cfg: ValidationConfig,
) -> list[str]:  # fmt: skip
    why = []
    if walked.samples < cfg.min_test_samples:
        why.append(f"Only {walked.samples} predictions tested; {cfg.min_test_samples} needed.")
    if walked.days < cfg.min_test_blocks * block:
        why.append(f"Only {walked.days} test days; {cfg.min_test_blocks * block} needed.")
    if holdout.samples < cfg.min_holdout_samples:
        why.append(
            f"Only {holdout.samples} samples in the holdout; {cfg.min_holdout_samples} needed."
        )
    if ask.needs_skill:
        if walked.gain is None or walked.gain.low <= 0:
            why.append("Not clearly better than a simple baseline on days it had not seen.")
        wins = sum((f.gain or 0) > 0 for f in folds)
        if wins < cfg.min_winning_folds * len(folds):
            why.append(f"Better than the baseline in only {wins} of {len(folds)} test periods.")
        if holdout.gain is None or holdout.gain.mean <= 0:
            why.append("Not better than the baseline in the holdout.")
    for tested, limit, where in (
        (walked, cfg.max_calibration_error, "in the walk-forward test"),
        (holdout, cfg.max_holdout_error, "in the holdout"),
    ):
        for name, found in tested.reliability.items():
            if found.error > limit:
                why.append(
                    f"The chance of {name} is off by {found.error:.0%} on average {where}; "
                    f"{limit:.0%} is allowed."
                )
        if tested.promised is not None and tested.earned and tested.promised > tested.earned.high:
            why.append(
                f"It expects {tested.promised:+.2f} per trade {where}, but the trades made "
                f"{tested.earned.mean:+.2f}."
            )
    return why
