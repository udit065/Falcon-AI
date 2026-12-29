"""Finds the evidence engines. Pieces plug in without editing any shared file.

A package takes part by exposing `ENGINE`, an object that follows
`falcon.contracts.EvidenceEngine`, in its `__init__.py`.
"""

from __future__ import annotations

from importlib import import_module

from falcon.contracts import EvidenceEngine

ENGINE_PACKAGES = (
    "technical", "mtf", "smc", "futures", "chain", "greeks", "regime", "sector",
    "institutional", "fundamentals", "events", "global_markets", "news", "ai",
)  # fmt: skip


def engines() -> dict[str, EvidenceEngine]:
    found: dict[str, EvidenceEngine] = {}
    for name in ENGINE_PACKAGES:
        engine = getattr(import_module(f"falcon.{name}"), "ENGINE", None)
        if engine is not None:
            found[name] = engine
    return found
