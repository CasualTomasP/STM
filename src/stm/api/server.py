"""Start the local API server, optionally in a fixed 1280 x 720 pywebview window.

The running app publishes its port in db/app.json so the MCP server finds it.
"""

from __future__ import annotations

import json
import os
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

from stm.api.app import create_app, free_port, port_file

WINDOW_W, WINDOW_H = 1280, 720


class _Server(uvicorn.Server):
    def install_signal_handlers(self):  # running in a thread: leave signals to the main thread
        pass


def _publish(app, host: str, port: int) -> Path:
    store = app.state.stm.store
    f = port_file(store)
    f.write_text(json.dumps({"host": host, "port": port, "pid": os.getpid(), "started": time.time(),
                             "url": f"http://{host}:{port}"}), encoding="utf-8")
    return f


def _unpublish(f: Path) -> None:
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
        if data.get("pid") == os.getpid():
            f.unlink()
    except (OSError, ValueError):
        pass


def start(home: Path | None = None, port: int | None = None, host: str | None = None):
    """Start the server in a background thread; returns (server, thread, url, port_file)."""
    app = create_app(home)
    cfg = app.state.stm.cfg
    host = host or cfg.api_host
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("the API only listens on the local machine (127.0.0.1)")
    port = free_port(host, port or cfg.api_port)
    server = _Server(uvicorn.Config(app, host=host, port=port, log_level="warning", access_log=False))
    th = threading.Thread(target=server.run, name="stm-api", daemon=True)
    th.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.025)
    pf = _publish(app, host, port)
    return server, th, f"http://{host}:{port}", pf


def serve(home: Path | None = None, port: int | None = None, *, window: bool = True, browser: bool = False,
          echo=print) -> None:
    server, th, url, pf = start(home, port)
    echo(f"StrategyTestMockUp running at {url}  (API docs: {url}/api/docs)")
    try:
        if window and _window(url, echo, server.config.app.state.stm):
            return
        if browser or window:
            webbrowser.open(url + "/market")
            echo("opened in your browser (pywebview not available); press Ctrl+C to stop")
        else:
            echo("press Ctrl+C to stop")
        while th.is_alive():
            th.join(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.should_exit = True
        th.join(5)
        _unpublish(pf)


def _window(url: str, echo, state=None, on_ready=None) -> bool:
    """Fixed-size app window (blocks until it is closed); returns False if pywebview can't run here.
    `state` (AppState) gets a show_window() hook so a second launch / the tray can bring it forward."""
    try:
        import webview
    except ImportError:
        return False
    try:
        win = webview.create_window("StrategyTestMockUp", url + "/market", width=WINDOW_W, height=WINDOW_H,
                                    resizable=True, min_size=(1152, 648), background_color="#0f0f12", text_select=True)

        def show():
            try:
                win.restore()
            except Exception:
                pass
            win.show()
            try:                       # bring to front: briefly on top, then normal again
                win.on_top = True
                win.on_top = False
            except Exception:
                pass

        if state is not None:
            state.show_window = show
            state.close_window = win.destroy
        if on_ready is not None:
            on_ready(win)

        def fit_content():
            """Window sizes include the title bar / borders: grow the window until the page
            viewport is exactly 1280 x 720 (works at any DPI and border style)."""
            win.events.loaded.wait(15)
            for _ in range(3):
                try:
                    iw, ih = win.evaluate_js("[window.innerWidth, window.innerHeight]")
                except Exception:
                    return
                if (iw, ih) == (WINDOW_W, WINDOW_H) or not iw or not ih:
                    return
                win.resize(win.width + (WINDOW_W - int(iw)), win.height + (WINDOW_H - int(ih)))
                time.sleep(0.2)

        webview.start(fit_content)
        return True
    except Exception as exc:  # no WebView2 / GUI backend
        echo(f"window not available ({type(exc).__name__}: {exc})")
        return False
