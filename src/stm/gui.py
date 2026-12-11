"""Windowed app (StrategyTestMockUp.exe): the 1280 x 720 app window plus a tray icon, no console.

- Closing the window quits the app (window, tray icon and local server).
- Tray menu: Show window (default, also on double-click), Open in browser, Quit.
- A second launch brings the running window to the front and exits.
- Output goes to db/app.log; startup errors are shown in a message box.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import traceback
import urllib.request
import webbrowser
from importlib import resources
from pathlib import Path

TITLE = "StrategyTestMockUp"
LOG_MAX = 1_000_000


def _log_file(home: Path | None) -> Path | None:
    try:
        from stm import config as cfgmod
        from stm.workspace.store import Store

        store = Store.from_config(cfgmod.load(home))
        store.db_dir.mkdir(parents=True, exist_ok=True)
        return store.db_dir / "app.log"
    except Exception:
        return None


def _redirect_output(log: Path | None) -> None:
    """The windowed exe has no console (sys.stdout is None): send all output to db/app.log."""
    if log is None:
        return
    try:
        if log.is_file() and log.stat().st_size > LOG_MAX:
            log.replace(log.with_suffix(".log.1"))
        f = open(log, "a", encoding="utf-8", buffering=1)  # noqa: SIM115 - lives as long as the app
    except OSError:
        return
    if sys.stdout is None or getattr(sys, "frozen", False):
        sys.stdout = f
    if sys.stderr is None or getattr(sys, "frozen", False):
        sys.stderr = f


def message_box(text: str, title: str = TITLE, error: bool = True) -> None:
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, title, 0x10 if error else 0x40)
    except Exception:
        print(text, file=sys.stderr)


def focus_running(home: Path | None) -> bool:
    """If the app already runs for this workspace, bring its window forward; True if it did."""
    try:
        from stm import config as cfgmod
        from stm.api.app import port_file
        from stm.workspace.store import Store

        f = port_file(Store.from_config(cfgmod.load(home)))
        if not f.is_file():
            return False
        url = json.loads(f.read_text(encoding="utf-8"))["url"]
        req = urllib.request.Request(url + "/api/app/show", method="POST", data=b"{}",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3) as r:
            return r.status == 200
    except Exception:
        return False                 # stale app.json or a server without a window: start normally


def _icon_image():
    from PIL import Image

    with resources.files("stm").joinpath("ui", "static", "img", "icon.png").open("rb") as fh:
        return Image.open(fh).copy()


def make_tray(url: str, show, quit_app):
    """Tray icon; returns the pystray Icon (not started) or None if no tray backend is available."""
    try:
        import pystray
    except ImportError:
        return None

    def on_show(icon, item):
        show()

    def on_browser(icon, item):
        webbrowser.open(url + "/market")

    def on_quit(icon, item):
        quit_app()

    menu = pystray.Menu(
        pystray.MenuItem("Show window", on_show, default=True),
        pystray.MenuItem("Open in browser", on_browser),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Quit", on_quit),
    )
    return pystray.Icon("StrategyTestMockUp", _icon_image(), f"{TITLE} · {url}", menu)


def run(home: Path | None = None) -> None:
    from stm.api.server import _unpublish, _window, start

    server, th, url, pf = start(home)
    state = server.config.app.state.stm
    print(f"{TITLE} running at {url}")
    stop = threading.Event()
    tray = None

    def quit_app():
        stop.set()
        if state.close_window is not None:
            try:
                state.close_window()          # ends webview.start() in the main thread
            except Exception:
                pass

    def show():
        if state.show_window is not None:
            state.show_window()
        else:
            webbrowser.open(url + "/market")

    try:
        tray = make_tray(url, show, quit_app)
        if tray is not None:
            try:
                tray.run_detached()
            except Exception as exc:          # no tray backend: the window alone still works
                print(f"tray icon not available: {exc}")
                tray = None
        if not _window(url, print, state):    # blocks until the window is closed
            webbrowser.open(url + "/market")  # no WebView2: browser + tray, until Quit
            state.show_window = lambda: webbrowser.open(url + "/market")
            if tray is None:
                message_box(f"{TITLE} is running at {url} (opened in your browser).\n\n"
                            "Close this message to stop it.", error=False)
            else:
                stop.wait()
    finally:
        if tray is not None:
            try:
                tray.stop()
            except Exception:
                pass
        server.should_exit = True
        th.join(5)
        _unpublish(pf)
        print(f"{TITLE} stopped")


def main() -> None:
    home = Path(os.environ["STM_HOME"]) if os.environ.get("STM_HOME") else None
    _redirect_output(_log_file(home))
    try:
        if focus_running(home):
            return
        run(home)
        for s in (sys.stdout, sys.stderr):
            if s:
                s.flush()
        os._exit(0)  # pystray's non-daemon tray threads can block interpreter shutdown
    except Exception as exc:
        traceback.print_exc()
        message_box(f"{TITLE} could not start:\n\n{type(exc).__name__}: {exc}\n\nDetails: db\\app.log")
        sys.exit(1)
