"""Module 12: company events, and the event calendar of each stock."""

from falcon.events.calendar import calendar
from falcon.events.engine import EventsEngine

ENGINE = EventsEngine()

__all__ = ["ENGINE", "EventsEngine", "calendar"]
