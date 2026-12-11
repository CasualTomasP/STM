"""MCP server (stdio) for Claude Desktop: `stm mcp serve`.

- The tool selection ([mcp] enabled_tools in stm.toml) is read once at start-up;
  only enabled tools are registered, a call to a disabled one is refused.
- Tools work directly on the workspace (db/), the same files the app uses; the app
  sees every change (the editor reloads, the run log re-reads its file).
- The app must be running (db/app.json): the server registers with it and sends a
  heartbeat every few seconds (the green MCP pill). Started without the app, every
  tool call is refused. Once registered, a failed heartbeat or re-register (app closed,
  app.json gone) ends the process, so it never outlives the app by more than one beat. When the user presses "Restart server", the next heartbeat tells the
  server to exit so Claude Desktop starts it again with the new tool set.
- Every call is written to the activity log ("Claude ran backtest r-0142").
stdout belongs to the protocol: nothing else is printed there.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from stm import __version__
from stm import config as cfgmod
from stm.mcp.tools import TOOL_NAMES
from stm.workspace.store import Store

log = logging.getLogger("stm.mcp")
HEARTBEAT_EVERY = 5.0

INSTRUCTIONS = (
    "StrategyTestMockUp: test trading strategies on generated (synthetic) markets. "
    "Typical flow: list_markets → read_strategy → edit_strategy (saves a new version) → run_backtest → "
    "get_results / get_blocked_trades; risk limits live in risk profiles (list_risk_profiles, get_risk_profile, "
    "set_risk_profile). Strategies are Python (strategy.py, `from stm import Strategy, Int, Float, Long, Close`) or "
    "YAML rules (strategy.yaml). Judge results across several markets, never one."
)


class Workspace:
    """The workspace the tools operate on (shared with the app)."""

    def __init__(self, home: Path | None):
        self.cfg = cfgmod.load(home)
        self.store = Store.from_config(self.cfg)
        self.store.init()
        from stm.marketdata import build
        build.set_root(self.cfg.root)

    def log(self, message: str) -> None:
        try:
            self.store.log_activity(message, source="claude")
        except OSError:
            pass


class AppLink:
    """Register / heartbeat with the running app; exits the process on a restart request."""

    def __init__(self, ws: Workspace, tools: list[str]):
        self.ws = ws
        self.tools = tools
        self.session = uuid.uuid4().hex[:12]
        self.url: str | None = None
        self.registered = False
        self._stop = threading.Event()

    def _app_url(self) -> str | None:
        f = self.ws.store.db_dir / "app.json"
        try:
            return json.loads(f.read_text(encoding="utf-8"))["url"]
        except (OSError, ValueError, KeyError):
            return None

    def _post(self, path: str, body: dict) -> dict | None:
        if not self.url:
            return None
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=3) as r:
                return json.loads(r.read() or b"null")
        except (urllib.error.URLError, OSError, ValueError):
            return None

    def _register(self) -> None:
        self.url = self._app_url()
        res = self._post("/api/mcp/register", {"session": self.session, "pid": os.getpid(), "tools": self.tools,
                                                "client": "Claude Desktop"})
        self.registered = bool(res and res.get("ok"))

    def start(self) -> None:
        self._register()
        threading.Thread(target=self._loop, name="stm-mcp-heartbeat", daemon=True).start()

    def _loop(self) -> None:
        while not self._stop.wait(HEARTBEAT_EVERY):
            if not self.registered:             # never reached the app so far: keep trying
                self._register()
                continue
            res = self._post("/api/mcp/heartbeat", {"session": self.session})
            if res is not None and res.get("register"):
                self._register()
                if not self.registered:
                    res = None
            if res is None:                     # app closed (or app.json gone): exit with it
                log.info("app closed: exiting")
                self.stop()
                os._exit(0)
            elif res.get("restart"):
                log.info("restart requested by the app: exiting so the client restarts the server")
                self.stop()
                os._exit(0)

    def stop(self) -> None:
        self._stop.set()
        if self.registered:
            self._post("/api/mcp/unregister", {"session": self.session})
            self.registered = False


class StmServer(MCPServer):
    """MCPServer that refuses tools switched off in the app (instead of 'unknown tool')."""

    def __init__(self, *a, enabled: list[str], **kw):
        super().__init__(*a, **kw)
        self.enabled = set(enabled)
        self.link: AppLink | None = None

    async def call_tool(self, name, arguments, context=None):
        if self.link is None or not self.link.registered:
            raise ToolError("StrategyTestMockUp is not running. Open the app, then reconnect the stm server "
                            "in Claude Desktop.")
        if name in TOOL_NAMES and name not in self.enabled:
            raise ToolError("tool disabled in StrategyTestMockUp (turn it on in the app's MCP panel; "
                            "it applies on the next connection)")
        return await super().call_tool(name, arguments, context)


def build_server(home: Path | None = None) -> tuple[StmServer, Workspace, list[str]]:
    from stm.mcp import handlers

    ws = Workspace(home)
    enabled = ws.cfg.enabled_tools          # read once: changes apply on the next connection
    server = StmServer("stm", title="StrategyTestMockUp", version=__version__, instructions=INSTRUCTIONS,
                       enabled=enabled)
    for name in enabled:
        fn = handlers.make(name, ws)
        server.add_tool(fn, name=name, description=handlers.DESCRIPTIONS[name])
    return server, ws, enabled


def serve(home: Path | None = None) -> None:
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="stm-mcp %(levelname)s %(message)s")
    server, ws, enabled = build_server(home)
    link = server.link = AppLink(ws, enabled)
    link.start()
    ws.log(f"MCP server started ({len(enabled)} of {len(TOOL_NAMES)} tools)")
    try:
        server.run("stdio")
    finally:
        link.stop()
