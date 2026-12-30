"""What a model sees of one instrument at one moment.

Training and live use call the same `features`, on bars that had closed by then. Today's
daily bar is never used, also not after the close: today comes from the 15-minute bars. Every
move is measured in the instrument's own usual daily moves, so that stocks can be compared.

Anything missing makes the whole answer None. Nothing is filled in.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np

from falcon.contracts import Candle, Timeframe
from falcon.core.clock import IST, SESSION_OPEN, bar_close

VERSION = 1  # Raise it when a feature changes its meaning; older models then stop being used.
DAILY = 61
INTRADAY = 25 * 11  # today and the ten days before
_SPLIT = 0.35  # An overnight move beyond this is probably an unadjusted split.
_MAX_GAP = timedelta(days=6)  # A weekend with holidays around it.

PRICE_FEATURES = (
    "ret_1", "ret_5", "ret_20", "ret_60", "vol_level", "vol_5_20", "vol_20_60", "range_place",
    "to_high_20", "to_low_20", "up_share_14", "from_mean_20", "from_mean_50", "efficiency_20",
    "gap", "since_open", "day_range", "day_place", "last_hour", "time_of_day",
)  # fmt: skip
VOLUME_FEATURES = ("from_vwap", "volume_today", "volume_5_20")
FEATURES = PRICE_FEATURES + VOLUME_FEATURES


@dataclass(frozen=True)
class Bars:
    """Candles as arrays, oldest first."""

    day: np.ndarray  # date ordinals
    closed: np.ndarray  # when each bar was complete, as a timestamp
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray

    @classmethod
    def of(cls, candles: Sequence[Candle], timeframe: Timeframe) -> Bars:
        numbers = np.array(
            [(c.open, c.high, c.low, c.close, c.volume) for c in candles], dtype=float
        ).reshape(-1, 5)
        return cls(
            np.array([c.start.astimezone(IST).date().toordinal() for c in candles], dtype=int),
            np.array([bar_close(c.start, timeframe).timestamp() for c in candles], dtype=float),
            *numbers.T,
        )

    def part(self, start: int, stop: int) -> Bars:
        names = ("day", "closed", "open", "high", "low", "close", "volume")
        return Bars(*(getattr(self, n)[start:stop] for n in names))

    def __len__(self) -> int:
        return len(self.day)


@dataclass(frozen=True)
class Seen:
    """The features at one moment, and what the labels are measured from."""

    values: np.ndarray  # in the order of FEATURES
    price: float
    usual: float  # the standard deviation of daily log returns
    high_20: float
    low_20: float
    price_at: datetime

    def __getitem__(self, name: str) -> float:
        return float(self.values[FEATURES.index(name)])


def history(daily: Bars, day: date) -> Bars:
    """The daily bars before `day`, as many as the features need."""
    stop = int(np.searchsorted(daily.day, day.toordinal()))
    return daily.part(max(0, stop - DAILY), stop)


def intraday(bars: Bars, as_of: datetime) -> Bars:
    stop = int(np.searchsorted(bars.closed, as_of.timestamp(), side="right"))
    return bars.part(max(0, stop - INTRADAY), stop)


def features(daily: Bars, bars: Bars, as_of: datetime) -> Seen | None:
    """Both may hold later bars: they are cut at `as_of` here.

    Volume features are NaN for an index, which has no volume. The models for an index do not
    use them.
    """
    today = as_of.astimezone(IST).date()
    past, recent = history(daily, today), intraday(bars, as_of)
    now = recent.part(int(np.searchsorted(recent.day, today.toordinal())), len(recent))
    if len(past) < DAILY or not len(now):
        return None
    if today.toordinal() - past.day[-1] > _MAX_GAP.days:
        return None
    price, close = float(now.close[-1]), past.close
    moves = np.diff(np.log(close))
    usual = float(moves[-20:].std())
    gap = math.log(now.open[0] / close[-1])
    gaps = np.log(past.open[1:] / close[:-1])
    if usual < 1e-5 or np.abs(gaps).max() > _SPLIT or abs(gap) > _SPLIT:
        return None

    def move(sessions: int) -> float:
        return math.log(price / close[-sessions]) / (usual * math.sqrt(sessions))

    high, low = float(past.high[-20:].max()), float(past.low[-20:].min())
    top, bottom = float(now.high.max()), float(now.low.min())
    ups, downs = moves[-14:].clip(min=0).sum(), -moves[-14:].clip(max=0).sum()
    path = np.abs(np.diff(close[-21:])).sum()
    opened = datetime.combine(today, SESSION_OPEN, IST)
    before = now.close[-5] if len(now) > 4 else now.open[0]
    found = {
        "ret_1": move(1), "ret_5": move(5), "ret_20": move(20), "ret_60": move(60),
        "vol_level": math.log(usual),
        "vol_5_20": math.log(max(float(moves[-5:].std()), usual / 10) / usual),
        "vol_20_60": math.log(usual / float(moves[-60:].std())),
        "range_place": (price - low) / (high - low),
        "to_high_20": math.log(high / price) / usual,
        "to_low_20": math.log(price / low) / usual,
        "up_share_14": float(ups / (ups + downs)) if ups + downs else 0.5,
        "from_mean_20": math.log(price / close[-20:].mean()) / usual,
        "from_mean_50": math.log(price / close[-50:].mean()) / usual,
        "efficiency_20": float((close[-1] - close[-21]) / path) if path else 0.0,
        "gap": gap / usual,
        "since_open": math.log(price / now.open[0]) / usual,
        "day_range": math.log(top / bottom) / usual,
        "day_place": (price - bottom) / (top - bottom) if top > bottom else 0.5,
        "last_hour": math.log(price / before) / usual,
        "time_of_day": (now.closed[-1] - opened.timestamp()) / 60 / 375,
        **_volume(past, recent, now, today, price, usual),
    }  # fmt: skip
    values = np.array([found[name] for name in FEATURES])
    if not np.isfinite(values[: len(PRICE_FEATURES)]).all():
        return None
    return Seen(values, price, usual, high, low, datetime.fromtimestamp(now.closed[-1], IST))


def _volume(
    past: Bars, recent: Bars, now: Bars, today: date, price: float, usual: float
) -> dict[str, float]:
    traded, typical = float(now.volume.sum()), (now.high + now.low + now.close) / 3
    # The same part of the day on the days before, so that the time of day does not matter.
    clock = now.closed[-1] - datetime.combine(today, SESSION_OPEN, IST).timestamp()
    same = []
    for day in np.unique(recent.day[recent.day < today.toordinal()])[-10:]:
        opened = datetime.combine(date.fromordinal(int(day)), SESSION_OPEN, IST).timestamp()
        rows = (recent.day == day) & (recent.closed <= opened + clock)
        same.append(float(recent.volume[rows].sum()))
    average = float(np.mean(same)) if len(same) >= 5 else 0.0
    long, short = float(past.volume[-20:].mean()), float(past.volume[-5:].mean())
    if min(traded, average, long, short) <= 0:
        return dict.fromkeys(VOLUME_FEATURES, math.nan)
    vwap = float((typical * now.volume).sum() / traded)
    return {
        "from_vwap": math.log(price / vwap) / usual,
        "volume_today": math.log(traded / average),
        "volume_5_20": math.log(short / long),
    }
