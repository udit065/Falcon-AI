"""Loads and repairs candle history."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import datetime, timedelta
from statistics import median

from falcon.contracts import Candle, Timeframe
from falcon.core.clock import IST, SESSION_OPEN, now
from falcon.data.config import DataConfig
from falcon.data.quality import Issue, QualityLog
from falcon.data.sessions import at, day_final_time
from falcon.data.store import Saved, Store
from falcon.data.upstox import HISTORY, UpstoxAuthError, UpstoxClient, UpstoxError


class History:
    def __init__(
        self,
        client: UpstoxClient,
        store: Store,
        config: DataConfig,
        log: QualityLog,
        clock: Callable[[], datetime] = now,
    ) -> None:
        self._client = client
        self._store = store
        self._config = config
        self._log = log
        self._clock = clock

    def update(self, key: str, timeframe: Timeframe) -> Saved:
        """Brings one instrument up to date. Safe to stop and run again at any point."""
        today = self._clock().astimezone(IST).date()
        yesterday = today - timedelta(days=1)
        days = (
            self._config.five_minute_history_days
            if timeframe is Timeframe.M5
            else self._config.daily_history_days
        )
        oldest = today - timedelta(days=days)
        total = Saved()
        span = self._store.candle_span(key, timeframe)
        first = oldest
        if span:
            last = span[1].astimezone(IST).date()
            first = max(oldest, last - timedelta(days=self._config.overlap_days))
            recent = self._client.history(key, timeframe, first, yesterday)
            if self._adjusted(key, timeframe, recent):
                first = min(oldest, span[0].astimezone(IST).date())
            else:
                total = _add(total, self._store.save_candles(key, recent, HISTORY))
                first = today
        if first < today:
            for chunk in self._client.history_chunks(key, timeframe, first, yesterday):
                total = _add(total, self._store.save_candles(key, chunk, HISTORY))
        return _add(total, self.fill_today(key, timeframe))

    def fill_today(self, key: str, timeframe: Timeframe = Timeframe.M5) -> Saved:
        """The running day's closed bars. Also fills the gap after a lost connection."""
        moment = self._clock().astimezone(IST)
        day = moment.date()
        ready = day_final_time(key, day) if timeframe is Timeframe.D1 else at(day, SESSION_OPEN)
        if day.weekday() >= 5 or moment < ready:
            return Saved()
        return self._store.save_candles(key, self._client.today(key, timeframe), HISTORY)

    def update_all(
        self, keys: Iterable[str], report: Callable[[str], None] = lambda _: None
    ) -> list[str]:
        """Returns the instruments that failed. One failure does not stop the others."""
        failed = []
        for key in keys:
            try:
                for timeframe in (Timeframe.D1, Timeframe.M5):
                    saved = self.update(key, timeframe)
                    report(f"{key} {timeframe}: {saved.new} new, {saved.changed} changed")
            except UpstoxAuthError:
                raise
            except UpstoxError as error:
                failed.append(key)
                report(f"{key}: failed ({error})")
            self._log.flush(self._clock())
        return failed

    def _adjusted(self, key: str, timeframe: Timeframe, recent: list[Candle]) -> bool:
        """True when the exchange rescaled past prices, for example after a split.

        Every overlapping bar then differs by the same factor. Saving only the new part
        would leave a false jump in the middle of the series.
        """
        if not recent:
            return False
        stored = self._store.closes(key, timeframe, recent[0].start)
        ratios = [c.close / stored[c.start] for c in recent if c.start in stored]
        if not ratios:
            return False
        middle = median(ratios)
        steady = all(abs(r / middle - 1) < 0.002 for r in ratios)
        if abs(middle - 1) < 0.005 or not steady:
            return False
        self._log.add(Issue.ADJUSTED, HISTORY, key, factor=round(middle, 6))
        return True


def _add(a: Saved, b: Saved) -> Saved:
    return Saved(
        a.new + b.new, a.changed + b.changed, a.duplicate + b.duplicate, a.rejected + b.rejected
    )
