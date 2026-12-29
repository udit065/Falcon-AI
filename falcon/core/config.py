"""Configuration. Each piece owns one file, config/<piece>.yaml, and one pydantic model.

Secrets come only from environment variables (see .env.example).
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel

CONFIG_DIR = Path(os.environ.get("FALCON_CONFIG_DIR", Path(__file__).parents[2] / "config"))


def load[T: BaseModel](piece: str, model: type[T]) -> T:
    path = CONFIG_DIR / f"{piece}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    return model.model_validate(data or {})


def load_env(path: Path | str = ".env") -> None:
    """Call once at the start of an entry point. Real environment variables win."""
    file = Path(path)
    if not file.exists():
        return
    for line in file.read_text(encoding="utf-8-sig").splitlines():
        name, separator, value = line.strip().partition("=")
        if separator and not name.startswith("#") and value.strip():
            os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def secret(name: str) -> str | None:
    return os.environ.get(name) or None


def database_url() -> str:
    url = secret("DATABASE_URL")
    if url:
        return url
    path = Path("var")
    path.mkdir(exist_ok=True)
    return f"sqlite:///{path / 'falcon.sqlite'}"
