"""Module 19, false signal and trap detection. See `falcon.traps.detector`."""

from falcon.traps.detector import FalseSignalDetector

DETECTOR = FalseSignalDetector()

__all__ = ["DETECTOR", "FalseSignalDetector"]
