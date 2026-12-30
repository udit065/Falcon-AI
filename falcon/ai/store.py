"""Keeps trained models: the file in var/models, its report and approval in `model_registry`.

A new model does nothing until the owner approves it, and only a validated one can be
approved. The registry holds the checksum of the file, so a file that was changed or swapped
is never opened.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
from collections.abc import Collection
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from sqlalchemy import Engine, select

from falcon.ai.models import Fitted, single_thread
from falcon.ai.validate import Report
from falcon.core.clock import IST
from falcon.core.db import ModelRow, create_all, make_engine, session_factory

log = logging.getLogger(__name__)

LIBRARIES = ("scikit-learn", "xgboost", "lightgbm")


def default_folder() -> Path:
    return Path(os.environ.get("FALCON_MODEL_DIR") or "var/models")


def libraries() -> dict[str, str]:
    found = {}
    for name in LIBRARIES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = "missing"
    return found


@dataclass(frozen=True)
class Loaded:
    id: str
    report: Report
    fitted: Fitted
    train_until: datetime


class ModelStore:
    def __init__(self, engine: Engine, folder: Path | None = None) -> None:
        self._sessions = session_factory(engine)
        self.folder = folder or default_folder()
        self._opened: dict[str, Fitted] = {}

    def save(self, report: Report, fitted: Fitted, version_: int, now: datetime) -> str:
        import joblib

        seen = self._same_holdout(report)
        if seen:
            report.warnings.append(
                f"These holdout days already judged {seen} earlier model(s) for this purpose. "
                "Trying again until one passes proves nothing."
            )
        # To the microsecond, so that two models never share a name.
        name = f"{report.purpose}-{now.astimezone(IST):%Y%m%d-%H%M%S-%f}"
        buffer = io.BytesIO()
        joblib.dump(fitted, buffer)
        self.folder.mkdir(parents=True, exist_ok=True)
        part = self._file(name).with_suffix(".part")
        part.write_bytes(buffer.getvalue())
        part.replace(self._file(name))
        with self._sessions.begin() as session:
            session.add(
                ModelRow(
                    id=name, purpose=report.purpose, trained_at=now,
                    # The last day whose prices played any part, also in the tests.
                    train_until=datetime.combine(report.data_until, time(23, 59), IST),
                    metrics={
                        "report": report.model_dump(mode="json"),
                        "sha256": hashlib.sha256(buffer.getvalue()).hexdigest(),
                        "libraries": libraries(),
                        "version": version_,
                    },
                    approved_at=None,
                )
            )  # fmt: skip
        return name

    def _same_holdout(self, report: Report) -> int:
        if report.holdout_from is None:
            return 0
        rows = [r for r in self.rows() if r.purpose == report.purpose]
        ends = [date.fromisoformat(r.metrics["report"]["data_until"]) for r in rows]
        return sum(end >= report.holdout_from for end in ends)

    def _file(self, name: str) -> Path:
        return self.folder / f"{name}.joblib"

    def rows(self) -> list[ModelRow]:
        with self._sessions() as session:
            return list(session.scalars(select(ModelRow).order_by(ModelRow.trained_at)))

    def approve(self, name: str, now: datetime) -> str | None:
        """For the owner only. Returns why it is refused, or None."""
        with self._sessions.begin() as session:
            row = session.get(ModelRow, name)
            if row is None:
                return "there is no such model."
            against = row.metrics["report"]["against"]
            if against:
                return f"it is not validated: {against[0]}"
            if self._read(row) is None:
                return "its file is missing, was changed, or needs other library versions."
            row.approved_at = now
        return None

    def withdraw(self, name: str) -> bool:
        with self._sessions.begin() as session:
            row = session.get(ModelRow, name)
            if row is None:
                return False
            row.approved_at = None
        return True

    def usable(
        self, purposes: Collection[str], as_of: datetime, version_: int, max_age_days: float
    ) -> dict[str, Loaded | str]:
        """For each purpose, the newest approved model that has seen nothing from `as_of` or
        later, or why there is none."""
        rows = [r for r in self.rows() if r.approved_at is not None]
        out: dict[str, Loaded | str] = {}
        for purpose in purposes:
            own = [r for r in rows if r.purpose == purpose]
            past = [r for r in own if r.train_until < as_of]
            if not past:
                out[purpose] = (
                    "its approved models learnt from later days" if own else "no approved model"
                )
                continue
            row = max(past, key=lambda r: (r.train_until, r.trained_at))
            if row.metrics["report"]["against"]:
                out[purpose] = "its model is not validated"
            elif as_of - row.train_until > timedelta(days=max_age_days):
                out[purpose] = f"its model is too old: it learnt until {row.train_until:%d %b %Y}"
            elif row.metrics["version"] != version_:
                out[purpose] = "its model was trained by an older version of the code"
            elif (fitted := self._read(row)) is None:
                out[purpose] = "its model file is missing, was changed, or needs other libraries"
            else:
                report = Report.model_validate(row.metrics["report"])
                out[purpose] = Loaded(row.id, report, fitted, row.train_until)
        return out

    def _read(self, row: ModelRow) -> Fitted | None:
        """The file is opened only after its checksum matched: opening runs code in it."""
        if row.id in self._opened:
            return self._opened[row.id]
        if row.metrics["libraries"] != libraries():
            return None
        try:
            content = self._file(row.id).read_bytes()
        except OSError:
            return None
        if hashlib.sha256(content).hexdigest() != row.metrics["sha256"]:
            log.error("The file of model %s was changed. It is not used.", row.id)
            return None
        import joblib

        fitted = self._opened[row.id] = single_thread(joblib.load(io.BytesIO(content)))
        return fitted


def default_store() -> ModelStore | None:
    """None when nothing was ever trained here, so that no empty database is created."""
    if not any(default_folder().glob("*.joblib")):
        return None
    engine = make_engine()
    create_all(engine)
    return ModelStore(engine)
