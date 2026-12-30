"""A long test may be stopped at any moment. These tests stop real worker processes."""

import os
import signal
import subprocess
import sys
import time
from datetime import date

import pytest
from test_past import Desk, weekdays

from falcon.backtest import runner

DAYS = weekdays(date(2026, 10, 5), date(2026, 10, 14))
SCRIPT = """
import sys
from datetime import date
from pathlib import Path
from falcon.backtest import runner

if __name__ == "__main__":
    days = [date.fromisoformat(d) for d in sys.argv[3:]]
    runner.collect(sys.argv[1], days, days, Path(sys.argv[2]), symbols=None,
                   assume_universe=False, workers=2, report=lambda s: print(s, flush=True))
"""


@pytest.fixture
def url(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    desk = Desk(tmp_path / "one.sqlite")
    minutes = range(9 * 60 + 15, 15 * 60 + 30, 5)
    desk.upstox.times = [f"{m // 60:02d}:{m % 60:02d}" for m in minutes]
    desk.load()
    desk.client.close()
    desk.engine.dispose()
    return f"sqlite:///{tmp_path / 'one.sqlite'}"


def collect(url, cache, said, report=None):
    return runner.collect(
        url, DAYS, DAYS, cache, symbols=None, assume_universe=False, workers=2,
        report=report or said.append,
    )  # fmt: skip


def finished(cache):
    return {f: f.stat().st_mtime_ns for f in cache.rglob("*.jsonl")}


def alive(pid):
    if sys.platform == "win32":
        listed = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True
        ).stdout
        return str(pid) in listed
    try:
        with open(f"/proc/{pid}/stat") as file:
            return file.read().split()[2] != "Z"
    except FileNotFoundError:
        return False


def workers_of(pid):
    if sys.platform == "win32":
        command = f"(Get-CimInstance Win32_Process -Filter 'ParentProcessId={pid}').ProcessId"
        found = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True
        )
        return [int(word) for word in found.stdout.split()]
    with open(f"/proc/{pid}/task/{pid}/children") as file:
        return [int(word) for word in file.read().split()]


def test_a_killed_test_goes_on_where_it_was(url, tmp_path):
    """As when the window is closed or the laptop's battery runs out."""
    cache, script = tmp_path / "killed", tmp_path / "go.py"
    script.write_text(SCRIPT, encoding="utf-8")
    root = str(runner.PACKAGE.parent)
    process = subprocess.Popen(
        [sys.executable, str(script), url, str(cache), *map(str, DAYS)],
        stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": root},
    )  # fmt: skip
    line = process.stdout.readline()
    workers = workers_of(process.pid)
    process.kill()
    process.wait()
    process.stdout.close()
    assert line.startswith("1 of ")
    assert workers

    end = time.monotonic() + 30
    while any(map(alive, workers)) and time.monotonic() < end:
        time.sleep(0.2)
    assert not any(map(alive, workers))  # Nothing stays behind and uses the memory.

    before, said = finished(cache), []
    assert 0 < len(before) < len(DAYS)
    resumed = collect(url, cache, said)
    assert said[0] == f"{len(before)} of {len(DAYS)} days were already done."
    after = finished(cache)
    assert len(after) == len(DAYS)
    assert before.items() <= after.items()  # The finished days were not made again.

    whole = collect(url, tmp_path / "whole", [])
    assert resumed == whole and len(whole) >= len(DAYS)


def test_ctrl_c_leaves_at_once_and_keeps_the_finished_days(url, tmp_path):
    said = []

    def stop(text):
        said.append(text)
        if len(said) == 2:
            signal.raise_signal(signal.SIGINT)

    # A shell may have started the tests with Ctrl+C switched off.
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            collect(url, tmp_path / "cache", said, stop)
    finally:
        signal.signal(signal.SIGINT, before)
    assert len(finished(tmp_path / "cache")) == 2
    again = []
    assert len(collect(url, tmp_path / "cache", again)) >= len(DAYS)
    assert again[0] == f"2 of {len(DAYS)} days were already done."
