from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Sequence


class RateLimiter:
    """Keeps several limits at once, such as 50 a second and 2,000 in 30 minutes.

    One limiter counts one process. Two processes that share a token each need lower limits.
    """

    def __init__(
        self,
        limits: Sequence[tuple[int, float]],
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._limits = tuple(limits)
        self._sent: deque[float] = deque(maxlen=max(count for count, _ in limits))
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()

    def acquire(self) -> None:
        """Waits until one more request is allowed, then counts it."""
        while True:
            with self._lock:
                current = self._clock()
                wait = 0.0
                for count, seconds in self._limits:
                    if len(self._sent) >= count:
                        wait = max(wait, self._sent[-count] + seconds - current)
                if wait <= 0:
                    self._sent.append(current)
                    return
            self._sleep(wait)
