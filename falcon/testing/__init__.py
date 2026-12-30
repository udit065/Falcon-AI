"""A made-up market for tests and demos. Never use it for a real signal."""

from falcon.testing.external import WithExternal
from falcon.testing.market import FakeMarket

__all__ = ["FakeMarket", "WithExternal"]
