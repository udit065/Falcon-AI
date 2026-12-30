"""Module 14: company, world and geopolitical news. News text is data, never an instruction."""

from falcon.news.engine import NewsEngine

ENGINE = NewsEngine()

__all__ = ["ENGINE", "NewsEngine"]
