"""Which stored signals to send, and the record of what was sent.

A BUY, HOLD or EXIT has a message of its own. The setups on watch from one scan share
one. An alert is sent while its signal is valid, once. If the connection breaks just after
Telegram took a message, the alert can arrive twice: that is better than not at all.
"""

from __future__ import annotations

import json
import logging
import os
from collections import defaultdict
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta
from pathlib import Path

from falcon.contracts import Decision, Signal
from falcon.core.clock import IST, now
from falcon.dashboard import views
from falcon.dashboard.read import Reader, made_up
from falcon.data.sessions import market_open
from falcon.telegram.client import Telegram, TelegramError
from falcon.telegram.config import TelegramConfig
from falcon.telegram.message import fitted, old_news, watch_list

log = logging.getLogger(__name__)
LOOK_BACK = timedelta(days=1)  # no signal is valid for longer
KEEP = timedelta(days=30)
WARN_WITHIN = timedelta(hours=1)  # A warning about an older scan helps nobody.


class Sent:
    """The keys of sent alerts in a small file, so that a restart repeats nothing."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._keys: dict[str, str] = {}
        if path.exists():
            # A damaged file must stop the program: ignoring it would send everything again.
            self._keys = json.loads(path.read_text(encoding="utf-8"))

    def __contains__(self, key: str) -> bool:
        return key in self._keys

    def add(self, keys: Iterable[str], moment: datetime) -> None:
        self._keys |= dict.fromkeys(keys, moment.isoformat())
        oldest = moment - KEEP
        self._keys = {k: t for k, t in self._keys.items() if datetime.fromisoformat(t) >= oldest}
        self._path.parent.mkdir(parents=True, exist_ok=True)
        part = self._path.with_suffix(".part")
        part.write_text(json.dumps(self._keys, indent=0), encoding="utf-8")
        os.replace(part, self._path)


def key(signal: Signal) -> str:
    """A setup on watch comes back in every scan, so it counts once a day for each option."""
    if signal.decision is Decision.WATCH and signal.plan:
        day = signal.as_of.astimezone(IST).date()
        return f"WATCH|{signal.plan.contract.instrument_key}|{day}"
    return f"{signal.decision.value}|{signal.id}"


class Alerts:
    def __init__(
        self,
        reader: Reader,
        telegram: Telegram,
        sent: Sent,
        config: TelegramConfig,
        clock: Callable[[], datetime] = now,
    ) -> None:
        self._reader = reader
        self._telegram = telegram
        self._sent = sent
        self._config = config
        self._clock = clock
        self._progress: tuple[datetime | None, int] | None = None
        self._checked: datetime | None = None  # The last scan whose news was checked.

    def due(self) -> list[Signal]:
        moment = self._clock()
        if not self._reader.ready():
            return []
        found: dict[str, Signal] = {}
        for signal in self._reader.decided(self._config.decisions, moment - LOOK_BACK):
            if signal.as_of <= moment < signal.expires_at and key(signal) not in self._sent:
                found[key(signal)] = signal  # The newest of the same alert.
        return list(found.values())

    def send(self) -> int:
        """Sends what is due. Stops at the first failure; the rest stays due.

        The setups on watch from one scan go out together, once that scan has ended.
        """
        if not self._reader.ready():
            return 0
        due = []
        for signal in self.due():
            if made_up([signal]):
                log.warning("Not sent: the signal for %s has made-up prices.", signal.symbol)
            else:
                due.append(signal)
        messages, watch = [], defaultdict(list)
        for signal in due:
            if signal.decision is Decision.WATCH:
                watch[signal.as_of].append(signal)
            else:
                messages.append((fitted(signal, self._config.max_lines), [signal]))
        ended = self._scan_ended()
        if ended:
            for found in watch.values():
                messages += watch_list(found)
        for text, signals in messages:
            self._telegram.send(text)
            self._sent.add([key(s) for s in signals], self._clock())
        return len(messages) + (ended and self._warn_of_old_news())

    def _warn_of_old_news(self) -> int:
        """At most once a day for the scans in market hours, and once for the closing scan."""
        as_of, moment = self._progress[0], self._clock()
        if as_of == self._checked or moment - as_of > WARN_WITHIN:
            return 0
        mark = f"OLD NEWS|{as_of.astimezone(IST).date()}|{market_open(as_of)}"
        blocked = views.old_news(self._reader.reasons(as_of))
        warn = blocked > 0 and mark not in self._sent
        if warn:
            self._telegram.send(old_news(as_of, blocked))
            self._sent.add([mark], moment)
        self._checked = as_of
        return int(warn)

    def _scan_ended(self) -> bool:
        """A scan stores its stocks one by one, so it has ended when no more were added."""
        before, self._progress = self._progress, self._reader.progress()
        return before == self._progress


def follow(alerts: Alerts, config: TelegramConfig, sleep: Callable[[float], None]) -> None:
    """Runs until it is stopped, or until a setting must be changed."""
    failures = 0
    while True:
        wait = config.poll_seconds
        try:
            count = alerts.send()
            failures = 0
            if count:
                log.warning("Alerts sent: %d.", count)
        except TelegramError as error:
            if error.final:
                raise
            failures += 1
            wait = error.retry_after or min(wait * 2**failures, 300)
            log.warning("%s Trying again in %.0f seconds.", error, wait)
        sleep(wait)
