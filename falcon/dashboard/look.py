"""The dark and the light theme, and which one was chosen last."""

from __future__ import annotations

import json
from pathlib import Path

CHOICE = Path("var") / "dashboard.json"
DARK, LIGHT = "dark", "light"
THEMES = {
    DARK: {
        "base": "dark", "primaryColor": "#338ced", "backgroundColor": "#0b0b0c",
        "secondaryBackgroundColor": "#1b1b1e", "textColor": "#efefef",
    },
    LIGHT: {
        "base": "light", "primaryColor": "#257de0", "backgroundColor": "#ffffff",
        "secondaryBackgroundColor": "#f3f4f6", "textColor": "#191919",
    },
}  # fmt: skip
# Calls and puts keep their hues on every chart, in the shade that reads best on each theme.
CALL = {DARK: "#338ced", LIGHT: "#257de0"}
PUT = {DARK: "#e76624", LIGHT: "#f47230"}


def chosen() -> str:
    try:
        found = json.loads(CHOICE.read_text(encoding="utf-8"))["theme"]
    except (OSError, ValueError, KeyError, TypeError):
        return DARK
    return found if isinstance(found, str) and found in THEMES else DARK


def choose(theme: str) -> None:
    CHOICE.parent.mkdir(parents=True, exist_ok=True)
    CHOICE.write_text(json.dumps({"theme": theme}), encoding="utf-8")


def options(theme: str) -> dict[str, str]:
    """As Streamlit's settings."""
    return {f"theme.{name}": value for name, value in THEMES[theme].items()}
