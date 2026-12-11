"""Windowed app helpers: executable resolution, single instance focus, show route, tray menu."""

import json
import sys

import pytest
from fastapi.testclient import TestClient

from stm import config as cfgmod
from stm import gui
from stm.api.app import create_app


def test_cli_executable_from_windowed_exe(monkeypatch, tmp_path):
    gui_exe = tmp_path / "StrategyTestMockUp.exe"
    gui_exe.write_bytes(b"")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(gui_exe))
    assert cfgmod.cli_executable() == str(gui_exe)              # no stm.exe next to it
    (tmp_path / "stm.exe").write_bytes(b"")
    assert cfgmod.cli_executable() == str(tmp_path / "stm.exe")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "stm.exe"))
    assert cfgmod.cli_executable() == str(tmp_path / "stm.exe")


def test_cli_executable_from_source(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert cfgmod.cli_executable() == sys.executable


def test_show_route(tmp_path):
    app = create_app(tmp_path)
    with TestClient(app, base_url="http://127.0.0.1") as c:
        assert c.post("/api/app/show").status_code == 409
        calls = []
        app.state.stm.show_window = lambda: calls.append(1)
        assert c.post("/api/app/show").json() == {"shown": True} and calls == [1]


def test_focus_running_brings_existing_window_forward(tmp_path):
    from stm.api.server import _unpublish, start

    server, th, url, pf = start(tmp_path, 8896)
    try:
        calls = []
        server.config.app.state.stm.show_window = lambda: calls.append(1)
        assert gui.focus_running(tmp_path) is True and calls == [1]
    finally:
        server.should_exit = True
        th.join(5)
        _unpublish(pf)
    assert gui.focus_running(tmp_path) is False                # nothing running


def test_focus_running_ignores_stale_port_file(ws):
    from stm.api.app import port_file

    port_file(ws).write_text(json.dumps({"url": "http://127.0.0.1:1", "pid": 1}), encoding="utf-8")
    assert gui.focus_running(ws.db_dir.parent) is False


def test_tray_menu():
    pytest.importorskip("pystray")
    calls = []
    icon = gui.make_tray("http://127.0.0.1:1", lambda: calls.append("show"), lambda: calls.append("quit"))
    items = [i for i in icon.menu.items if i.text and not set(i.text) <= set("- ")]
    assert [i.text for i in items] == ["Show window", "Open in browser", "Quit"]
    assert items[0].default
    items[0](icon)
    items[2](icon)
    assert calls == ["show", "quit"]


def test_icon_assets_present():
    from importlib import resources

    img = resources.files("stm").joinpath("ui", "static", "img")
    assert img.joinpath("icon.png").is_file() and img.joinpath("icon.ico").is_file()
