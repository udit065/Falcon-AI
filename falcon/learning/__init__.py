"""Module 24, learning from closed paper trades. It reports and suggests; it changes nothing.

See `review` for what is concluded and when, and `trades` for what is read.
"""

from falcon.learning.config import LearningConfig, load
from falcon.learning.review import Report, Suggestion, Verdict, review
from falcon.learning.trades import Lesson, lessons

__all__ = [
    "LearningConfig", "Lesson", "Report", "Suggestion", "Verdict", "lessons", "load", "review",
]  # fmt: skip
