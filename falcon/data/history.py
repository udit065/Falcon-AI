"""Loads and repairs candle history."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import fields
from datetime import date, datetime, time, timedelta
from statistics import median

from falcon.contracts import Candle, Timeframe
from falcon.core.clock import IST, SESSION_OPEN, now
from falcon.data.config import DataConfig
from falcon.data.quality import Issue, QualityLog
from falcon.data.sessions import at, day_final_time, is_derivative
from falcon.data.store import Saved, Store
from falcon.data.upstox import HISTORY, INTRADAY_SPAN, UpstoxAuthError, UpstoxClient, UpstoxError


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
        self.incomplete: dict[str, list[date]] = {}

    def update(self, key: str, timeframe: Timeframe) -> Saved:
        """Brings one instrument up to date. Safe to stop and run again at any point.

        The newest stored bar does not show that older ones are there: the live feed and
        the token check store recent bars on their own. So every day is looked at. Update
        the daily bars first, because they tell on which days the instrument traded.
        """
        today = self._clock().astimezone(IST).date()
        if timeframe is Timeframe.D1:
            total = self._update_daily(key, today)
        else:
            total = self._update_intraday(key, today)
        return _add(total, self.fill_today(key, timeframe))

    def _update_daily(self, key: str, today: date) -> Saved:
        """Always the whole range: one request covers ten years."""
        yesterday = today - timedelta(days=1)
        first = today - timedelta(days=self._config.daily_history_days)
        stored = self._store.closes(key, Timeframe.D1)
        if stored:
            first = min(first, min(stored).astimezone(IST).date())
        bars = self._client.history(key, Timeframe.D1, first, yesterday)
        # Compare recent days only: an old split has already been dealt with.
        self._adjusted(key, bars[-self._config.overlap_days :], stored)
        return self._store.save_candles(key, bars, HISTORY)

    def _update_intraday(self, key: str, today: date) -> Saved:
        yesterday = today - timedelta(days=1)
        oldest = today - timedelta(days=self._config.five_minute_history_days)
        whole = {d for d in self._store.whole_days(key) if d < today}
        if not whole:
            return self._load(key, oldest, yesterday)
        newest = max(whole)
        first = max(oldest, newest - timedelta(days=self._config.overlap_days))
        recent = self._client.history(key, Timeframe.M5, first, yesterday)
        # Later days may hold a few bars that were fetched after a price adjustment.
        limit = at(newest + timedelta(days=1), time(0))
        stored = {
            start: close
            for start, close in self._store.closes(key, Timeframe.M5, at(first, time(0))).items()
            if start < limit
        }
        if self._adjusted(key, recent, stored):
            return self._load(key, min(oldest, min(whole)), yesterday)
        total = self._store.save_candles(key, recent, HISTORY)
        for start, end in _requests(d for d in self.missing_days(key) if d < first):
            total = _add(total, self._load(key, start, end))
        return total

    def _load(self, key: str, first: date, last: date) -> Saved:
        """Saves each part as it arrives, so an interrupted download is not lost."""
        total = Saved()
        for chunk in self._client.history_chunks(key, Timeframe.M5, first, last):
            total = _add(total, self._store.save_candles(key, chunk, HISTORY))
        return total

    def missing_days(self, key: str) -> list[date]:
        """Past days on which the instrument traded but the 5-minute bars are not all here."""
        today = self._clock().astimezone(IST).date()
        oldest = today - timedelta(days=self._config.five_minute_history_days)
        traded = self._store.traded_days(key, oldest)
        if not traded and not is_derivative(key):  # Without daily bars, any weekday might be one.
            days = (oldest + timedelta(days=n) for n in range((today - oldest).days))
            traded = {d for d in days if d.weekday() < 5}
        return sorted(d for d in traded - self._store.whole_days(key) if d < today)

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
        """Returns the instruments that failed. One failure does not stop the others.

        `incomplete` then holds those that Upstox answered with some days still missing.
        """
        failed = []
        self.incomplete = {}
        for key in keys:
            try:
                for timeframe in (Timeframe.D1, Timeframe.M5):
                    saved = self.update(key, timeframe)
                    report(f"{key} {timeframe}: {saved.new} new, {saved.changed} changed")
                missing = self.missing_days(key)
                if missing:
                    self.incomplete[key] = missing
                    days = [str(d) for d in missing]
                    self._log.add(Issue.GAP, HISTORY, key, count=len(days), days=days[-20:])
                    report(f"{key}: 5-minute prices still missing for {len(days)} days")
            except UpstoxAuthError:
                raise
            except UpstoxError as error:
                failed.append(key)
                report(f"{key}: failed ({error})")
            self._log.flush(self._clock())
        return failed

    def _adjusted(self, key: str, recent: list[Candle], stored: Mapping[datetime, float]) -> bool:
        """True when the exchange rescaled past prices, for example after a split.

        Every overlapping bar then differs by the same factor. Saving only the new part
        would leave a false jump in the middle of the series.
        """
        ratios = [c.close / stored[c.start] for c in recent if c.start in stored]
        if not ratios:
            return False
        middle = median(ratios)
        steady = all(abs(r / middle - 1) < 0.002 for r in ratios)
        if abs(middle - 1) < 0.005 or not steady:
            return False
        self._log.add(Issue.ADJUSTED, HISTORY, key, factor=round(middle, 6))
        return True


def _requests(days: Iterable[date]) -> Iterator[tuple[date, date]]:
    """Groups sorted days into as few ranges as possible that each fit one request."""
    first = last = None
    for day in days:
        if first is not None and day - first > INTRADAY_SPAN:
            yield first, last
            first = None
        first, last = first or day, day
    if first is not None:
        yield first, last


def _add(a: Saved, b: Saved) -> Saved:
    return Saved(*(getattr(a, f.name) + getattr(b, f.name) for f in fields(Saved)))
