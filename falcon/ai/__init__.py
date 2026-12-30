"""Module 17: AI predictions. Training is `python -m falcon.ai`, never part of a scan."""

from falcon.ai.engine import AiEngine

ENGINE = AiEngine()

__all__ = ["ENGINE", "AiEngine"]
