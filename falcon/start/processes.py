"""Running the other programs, on Windows and elsewhere."""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import IO

WINDOWS = os.name == "nt"
LOGS = Path("var") / "logs"


class Program:
    """One running `python -m ...`. What it prints goes to var/logs."""

    def __init__(self, name: str, arguments: Sequence[str], *, keep_log: bool = False) -> None:
        LOGS.mkdir(parents=True, exist_ok=True)
        self.log = LOGS / f"{name}.log"
        # UTF-8, because a Windows log file could otherwise not hold every sign.
        environment = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
        with self.log.open("ab" if keep_log else "wb") as output:
            self._process = subprocess.Popen(
                [sys.executable, "-m", *arguments], stdin=subprocess.DEVNULL, stdout=output,
                stderr=subprocess.STDOUT, env=environment, start_new_session=not WINDOWS,
            )  # fmt: skip

    def code(self) -> int | None:
        """The exit code, or None while it runs."""
        return self._process.poll()

    def lines(self) -> list[str]:
        try:
            return self.log.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []

    def stop(self, *, asked: bool = False) -> None:
        """Ends it together with the programs that it started. `asked`: Ctrl+C reached it."""
        if self.code() is not None:
            return
        if not WINDOWS:
            self._signal(signal.SIGINT)
        if asked or not WINDOWS:
            try:
                self._process.wait(10)
                return
            except subprocess.TimeoutExpired:
                pass
        if WINDOWS:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(self._process.pid)],
                capture_output=True, check=False,
            )  # fmt: skip
        else:
            self._signal(signal.SIGKILL)
        self._process.wait(10)

    def _signal(self, number: int) -> None:
        try:
            os.killpg(self._process.pid, number)
        except ProcessLookupError:
            pass


def only_one(path: Path) -> IO[bytes] | None:
    """A lock that lasts as long as the returned file is open, or None when another window has
    it. Two windows would send every alert twice."""
    path.parent.mkdir(parents=True, exist_ok=True)
    file = path.open("ab")
    try:
        if WINDOWS:
            import msvcrt

            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        file.close()
        return None
    return file


class _Power(ctypes.Structure):
    _fields_ = [
        ("line", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("percent", ctypes.c_ubyte),
        ("saver", ctypes.c_ubyte), ("seconds", ctypes.c_uint32), ("full", ctypes.c_uint32),
    ]  # fmt: skip


def battery() -> int | None:
    """Percent left while a Windows laptop runs on its battery, otherwise None."""
    power = _Power()
    if not WINDOWS or not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(power)):
        return None
    return power.percent if power.line == 0 and power.percent <= 100 else None


class _Memory(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint32), ("load", ctypes.c_uint32), ("total", ctypes.c_uint64),
        ("free", ctypes.c_uint64), ("page_total", ctypes.c_uint64), ("page_free", ctypes.c_uint64),
        ("own_total", ctypes.c_uint64), ("own_free", ctypes.c_uint64),
        ("own_extended", ctypes.c_uint64),
    ]  # fmt: skip


def free_memory() -> int | None:
    """Megabytes that programs can still take without pushing others out, None if unknown."""
    if WINDOWS:
        memory = _Memory(length=ctypes.sizeof(_Memory))
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            return None
        return memory.free // 2**20
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
        return next(int(x.split()[1]) // 1024 for x in lines if x.startswith("MemAvailable:"))
    except (OSError, StopIteration):
        return None


def stay_awake(on: bool) -> None:
    """Keeps Windows from going to sleep by itself. Closing the lid still does."""
    if WINDOWS:
        continuous, system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(
            ctypes.c_uint(continuous | (system_required if on else 0))
        )
