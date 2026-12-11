"""MCP end to end: a real MCP client starts `stm mcp serve` over stdio next to a running app,
calls all 9 tools, and checks tool selection (absent when disabled, applies on the next connection)."""

import asyncio
import json
import socket
import sys
import time
import urllib.request

import pytest

mcp = pytest.importorskip("mcp")
from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

from stm.api.server import start  # noqa: E402
from stm.generator import MarketSpec, generate, storage  # noqa: E402

def free_port() -> int:
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        return sk.getsockname()[1]


def wait_until(fn, timeout=30.0, step=0.25):
    """Poll instead of a fixed sleep: the MCP process registers / heartbeats on its own schedule."""
    end = time.time() + timeout
    while time.time() < end:
        if fn():
            return True
        time.sleep(step)
    return False


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    home = tmp_path_factory.mktemp("mcphome")
    server, th, url, pf = start(home, free_port())
    from stm.api.state import AppState  # noqa: F401  (examples installed by the app)
    st = server.config.app.state.stm
    storage.save(st.store, generate(MarketSpec(symbols=2, years=3, seed=5)))
    yield home, url
    server.should_exit = True
    th.join(10)


def http(url, method, path, body=None):
    req = urllib.request.Request(url + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read() or b"null")


def data(res):
    if getattr(res, "structured_content", None):
        return res.structured_content
    parts = [getattr(c, "text", "") for c in res.content]
    try:
        return json.loads(parts[0])
    except (ValueError, IndexError):
        return {"_text": " ".join(parts)}


def params(home):
    return StdioServerParameters(command=sys.executable, args=["-m", "stm", "mcp", "serve", "--home", str(home)])


def test_all_nine_tools(app):
    home, url = app

    async def go():
        async with stdio_client(params(home)) as (r, w):
            async with ClientSession(r, w) as s:
                init = await s.initialize()
                assert "stm" in (init.server_info.name or "")
                names = sorted(t.name for t in (await s.list_tools()).tools)
                assert len(names) == 9
                assert await asyncio.to_thread(wait_until, lambda: http(url, "GET", "/api/mcp/status")["connected"])
                st = http(url, "GET", "/api/mcp/status")
                assert st["connected"] and len(st["tools_registered"]) == 9

                assert data(await s.call_tool("list_markets", {}))["markets"]
                rd = data(await s.call_tool("read_strategy", {"strategy": "ema_cross_rsi"}))
                assert "strategy.py" in rd["files"] and rd["params"]
                code = rd["files"]["strategy.py"]
                ed = data(await s.call_tool("edit_strategy", {"strategy": "ema_cross_rsi", "patch": [
                    {"old": 'Float("atr_mult", 2.0', "new": 'Float("atr_mult", 2.5'}]}))
                assert ed.get("version") and ed["param_changes"]
                # the edit shows in the editor (the app's file API)
                f = http(url, "GET", "/api/strategies/ema_cross_rsi/files/strategy.py")
                assert 'Float("atr_mult", 2.5' in (f["content"] if isinstance(f, dict) else f)
                assert (await s.call_tool("edit_strategy", {"strategy": "ema_cross_rsi",
                                                           "patch": [{"old": "nope nope", "new": "x"}]})).is_error
                broken = await s.call_tool("edit_strategy", {"strategy": "ema_cross_rsi", "patch": [
                    {"old": "def on_bar(self, ctx):", "new": "def on_bar(self, ctx)"}]})
                assert broken.is_error and "restored" in str(data(broken))
                bt = data(await s.call_tool("run_backtest", {"strategy": "ema_cross_rsi", "market": "latest",
                                                             "overrides": {"slippage": 8}}))
                assert bt["run_id"] and "benchmarks" in bt
                gr = data(await s.call_tool("get_results", {"run_id": bt["run_id"], "trades": 5}))
                assert gr["run_id"] == bt["run_id"] and len(gr["trades"]) <= 5
                assert "by_rule" in data(await s.call_tool("get_blocked_trades", {"run_id": "latest", "limit": 10}))
                assert len(data(await s.call_tool("list_risk_profiles", {}))["profiles"]) >= 3
                assert len(data(await s.call_tool("get_risk_profile", {"name": "Normal"}))["rules"]) == 26
                sp = data(await s.call_tool("set_risk_profile", {"name": "Normal", "changes": {"max_heat.pct": 5}}))
                assert sp["changes"]
                assert (await s.call_tool("set_risk_profile", {"name": "Normal",
                                                              "changes": {"max_heat.pct": -3}})).is_error
                await s.call_tool("edit_strategy", {"strategy": "ema_cross_rsi", "content": code})
                msgs = " | ".join(a["message"] for a in http(url, "GET", "/api/mcp/activity?n=40"))
                assert "Claude set atr_mult 2.0 → 2.5" in msgs
                assert f"Claude ran backtest {bt['run_id']}" in msgs
                assert any(r["run_id"] == bt["run_id"] for r in http(url, "GET", "/api/runs"))

    asyncio.run(go())


def test_tool_selection_applies_on_next_connection(app):
    home, url = app
    http(url, "PUT", "/api/mcp/tools", {"read_only": True})

    async def go():
        async with stdio_client(params(home)) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                names = sorted(t.name for t in (await s.list_tools()).tools)
                assert len(names) == 6 and "edit_strategy" not in names
                res = await s.call_tool("edit_strategy", {"strategy": "ema_cross_rsi", "content": "x"})
                assert res.is_error and "disabled in StrategyTestMockUp" in str(data(res))
                assert await asyncio.to_thread(wait_until, lambda: http(url, "GET", "/api/mcp/status")["connected"])
                http(url, "PUT", "/api/mcp/tools", {"all": True})
                # still connected: the running session keeps its tool set
                assert len((await s.list_tools()).tools) == 6
                assert http(url, "GET", "/api/mcp/status")["pending_change"]
        # next connection gets the new set
        async with stdio_client(params(home)) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                assert len((await s.list_tools()).tools) == 9

    asyncio.run(go())
    assert wait_until(lambda: http(url, "GET", "/api/mcp/status")["enabled_count"] == 9)
