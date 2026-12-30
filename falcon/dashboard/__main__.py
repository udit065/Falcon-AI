"""Opens the dashboard in the browser.

    python -m falcon.dashboard          the stored scans, or made-up stocks if there are none
    python -m falcon.dashboard --demo   always the made-up stocks

It can be reached only from this computer. Close the window to stop it.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

from falcon.core.config import load_env
from falcon.core.db import make_engine
from falcon.core.safety import assert_paper_only
from falcon.dashboard.look import chosen, options
from falcon.dashboard.read import Reader

HOST = "127.0.0.1"
PORTS = range(8501, 8521)
DATABASE = "FALCON_DASHBOARD_DATABASE"


def free_port() -> int:
    for port in PORTS:
        with socket.socket() as probe:
            if probe.connect_ex((HOST, port)) != 0:
                return port
    raise SystemExit("Too many dashboards are open. Close one and try again.")


def has_scan() -> bool:
    engine = make_engine()
    try:
        return Reader(engine).ready()
    finally:
        engine.dispose()


def command(port: int) -> list[str]:
    return [
        sys.executable, "-m", "streamlit", "run", str(Path(__file__).with_name("app.py")),
        "--server.address", HOST, "--server.port", str(port),
        # Without headless, Streamlit first asks for an email address in the window.
        "--server.headless", "true", "--browser.gatherUsageStats", "false",
        "--client.toolbarMode", "minimal", "--server.fileWatcherType", "none",
        *(part for name, value in options(chosen()).items() for part in (f"--{name}", value)),
    ]  # fmt: skip


def _open_when_ready(port: int) -> None:
    for _ in range(120):
        with socket.socket() as probe:
            if probe.connect_ex((HOST, port)) == 0:
                webbrowser.open(f"http://localhost:{port}")
                return
        time.sleep(0.5)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m falcon.dashboard")
    parser.add_argument("--demo", action="store_true", help="show made-up stocks")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    asked = parser.parse_args(arguments)
    load_env()
    assert_paper_only()
    environment = {k: v for k, v in os.environ.items() if k != DATABASE}
    if asked.demo or not has_scan():
        from falcon.dashboard import demo  # The whole scanner; not needed otherwise.

        print("Preparing the demonstration with made-up stocks. This takes about half a minute.")
        environment[DATABASE] = demo.database()
    port = free_port()
    print(f"Falcon AI is open at http://localhost:{port}. Close this window to stop it.")
    if not asked.no_browser:
        threading.Thread(target=_open_when_ready, args=(port,), daemon=True).start()
    try:
        return subprocess.run(command(port), env=environment).returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
