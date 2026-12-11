"""spec-mcp-exit: several MCP servers per app, and every one exits when the app goes away."""
import json
import socket
import threading
import time
import types

import pytest

from stm.api import state as stmod
from stm.api.server import start
from stm.mcp import server as srv


def _free():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def until(fn, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if fn():
            return True
        time.sleep(0.05)
    return False



@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(srv, "HEARTBEAT_EVERY", 0.2)
    codes = []

    def fake_exit(code):
        codes.append(code)
        raise SystemExit(code)     # ends the heartbeat thread only; the real os._exit would kill pytest

    monkeypatch.setattr(srv, "os", types.SimpleNamespace(getpid=srv.os.getpid, _exit=fake_exit))
    app = {}

    def boot():
        app["server"], app["th"], app["url"], app["pf"] = start(tmp_path, _free())
        app["st"] = app["server"].config.app.state.stm
        return app

    def kill():
        app["server"].should_exit = True
        app["th"].join(10)

    ws = srv.Workspace(tmp_path)
    links = []

    def link():
        lk = srv.AppLink(ws, ["list_markets"])
        links.append(lk)
        lk._register()
        t = threading.Thread(target=lk._loop, daemon=True)
        t.start()
        lk.thread = t
        return lk

    yield types.SimpleNamespace(boot=boot, kill=kill, link=link, app=app, codes=codes, ws=ws, home=tmp_path)
    for lk in links:
        lk._stop.set()
    if app.get("server") and not app["server"].should_exit:
        kill()


def connects(app):
    return sum("MCP connected" in e.message for e in app["st"].store.recent_activity(500))


def test_two_sessions_stay_registered_one_log_line_each(env):
    app = env.boot()
    a, b = env.link(), env.link()
    assert a.registered and b.registered and a.session != b.session
    time.sleep(1.5)                                   # ~7 heartbeats each
    assert a.registered and b.registered and not env.codes
    assert len(app["st"].mcp.live()) == 2
    assert connects(app) == 2


def test_app_killed_both_exit_fast(env):
    env.boot()
    a, b = env.link(), env.link()
    env.kill()
    t0 = time.time()
    assert until(lambda: not a.thread.is_alive() and not b.thread.is_alive(), 10)
    assert time.time() - t0 < 10 and env.codes == [0, 0]


def test_clean_quit_unregister_then_exit(env):
    app = env.boot()
    a, b = env.link(), env.link()
    env.kill()
    assert until(lambda: env.codes == [0, 0], 10)


def test_app_closes_during_reregister_still_exits(env):
    app = env.boot()
    a = env.link()
    app["st"].mcp.sessions.clear()                    # heartbeat now answers register:True
    real = a._post

    def post(path, body):
        if path.endswith("/register"):
            env.kill()                                # app dies exactly while re-registering
        return real(path, body)

    a._post = post
    assert until(lambda: not a.thread.is_alive(), 10)
    assert env.codes == [0]


def test_started_without_app_stays_up_then_registers(env):
    a = env.link()                                    # no app, no app.json
    time.sleep(1.0)
    assert not a.registered and not env.codes and a.thread.is_alive()
    import asyncio
    s = srv.StmServer("x", enabled=[]); s.link = a
    with pytest.raises(srv.ToolError, match="not running"):
        asyncio.run(s.call_tool("list_markets", {}))
    env.boot()                                        # app opens later
    assert until(lambda: a.registered, 10) and not env.codes


def test_restart_makes_every_server_exit(env):
    app = env.boot()
    a, b = env.link(), env.link()
    import urllib.request
    urllib.request.urlopen(urllib.request.Request(app["url"] + "/api/mcp/restart", data=b"{}", method="POST",
                          headers={"Content-Type": "application/json"}), timeout=5).read()
    assert until(lambda: env.codes == [0, 0], 10)


def test_status_fields_and_count(env):
    import urllib.request
    app = env.boot()
    env.link(); env.link()
    st = json.loads(urllib.request.urlopen(app["url"] + "/api/mcp/status", timeout=5).read())
    for k in ("connected", "tools_registered", "pending_change", "tools", "activity", "config", "enabled_count",
              "total", "sessions", "session", "client", "since", "last_seen"):
        assert k in st
    assert st["connected"] and st["sessions"] == 2 and st["tools_registered"] == ["list_markets"]


def test_stale_sessions_dropped(env, monkeypatch):
    m = stmod.McpState()
    m.sessions["a"] = stmod.McpSession("a", last_seen=time.time() - 100)
    assert not m.connected() and not m.sessions
