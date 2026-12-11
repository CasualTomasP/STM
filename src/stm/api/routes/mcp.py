"""MCP connection panel: status (register + heartbeat from the stdio servers; several
may be registered at once, one session each), tool selection (applies on the next
connection), restart (flags every session), config snippet, activity log."""

from __future__ import annotations

import shutil
import sys
import time

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from stm.api.deps import guard, state
from stm.api.state import AppState, McpSession

router = APIRouter(prefix="/api/mcp", tags=["mcp"])


class RegisterIn(BaseModel):
    session: str
    pid: int | None = None
    tools: list[str] = Field(default_factory=list)
    client: str = ""


class SessionIn(BaseModel):
    session: str


class ToolsIn(BaseModel):
    enabled: list[str] | None = None
    enable: list[str] = Field(default_factory=list)
    disable: list[str] = Field(default_factory=list)
    read_only: bool = False
    all: bool = False


class ActivityIn(BaseModel):
    message: str
    source: str = "claude"


def config_snippet(s: AppState) -> dict:
    """The claude_desktop_config.json entry. Full paths, so Claude Desktop finds the app."""
    root = s.home
    if getattr(sys, "frozen", False):
        from stm.config import cli_executable
        entry = {"command": cli_executable(), "args": ["mcp", "serve", "--home", root]}
    elif shutil.which("stm"):
        entry = {"command": "stm", "args": ["mcp", "serve", "--home", root]}
    else:
        entry = {"command": sys.executable, "args": ["-m", "stm", "mcp", "serve", "--home", root]}
    return {"mcpServers": {"stm": entry}}


@router.get("/status")
@guard
async def status(s: AppState = Depends(state)):
    from stm.mcp.tools import TOOL_NAMES

    s.reload_config()
    m = s.mcp
    enabled = s.cfg.enabled_tools
    live = m.live()
    v = max(live, key=lambda x: x.last_seen, default=None)    # most recently seen session
    pending = v is not None and sorted(enabled) != sorted(v.tools)
    return {
        "connected": v is not None, "session": v.session if v else None, "client": v.client if v else "",
        "since": v.started if v else None, "last_seen": v.last_seen if v else None,
        "tools_registered": v.tools if v else [], "sessions": len(live),
        "tools": [{"name": t, "enabled": t in enabled} for t in TOOL_NAMES],
        "enabled_count": len(enabled), "total": len(TOOL_NAMES), "pending_change": pending,
        "restart_requested": any(x.restart_requested for x in live), "config": config_snippet(s),
        "activity": [{"time": e.time.isoformat(), "short": e.short(), "source": e.source, "message": e.message}
                     for e in s.store.recent_activity(20)],
    }


@router.post("/register")
@guard
async def register(body: RegisterIn, s: AppState = Depends(state)):
    m = s.mcp
    with m.lock:
        new = body.session not in m.sessions
        m.sessions[body.session] = McpSession(body.session, body.pid, body.client, list(body.tools))
    if new:
        s.store.log_activity(f"MCP connected ({len(body.tools)} tools)", source="mcp")
    return {"ok": True}


@router.post("/heartbeat")
@guard
async def heartbeat(body: SessionIn, s: AppState = Depends(state)):
    m = s.mcp
    with m.lock:
        v = m.sessions.get(body.session)
        if v is None:                          # unknown to the app (restarted or timed out): re-register
            return {"ok": False, "register": True, "restart": False}
        v.last_seen = time.time()
        restart = v.restart_requested
    return {"ok": True, "restart": restart}


@router.post("/unregister")
@guard
async def unregister(body: SessionIn, s: AppState = Depends(state)):
    m = s.mcp
    with m.lock:
        known = m.sessions.pop(body.session, None) is not None
    if known:
        s.store.log_activity("MCP disconnected", source="mcp")
    return {"ok": True}


@router.post("/restart")
@guard
async def restart(s: AppState = Depends(state)):
    """Ask every running server to exit; Claude Desktop then starts it again with the new tool set."""
    with s.mcp.lock:
        for v in s.mcp.sessions.values():
            v.restart_requested = True
    s.store.log_activity("Restart of the MCP server requested", source="user")
    return {"ok": True, "connected": s.mcp.connected()}


@router.get("/tools")
@guard
async def get_tools(s: AppState = Depends(state)):
    from stm.mcp.tools import TOOL_NAMES
    s.reload_config()
    return {"enabled": s.cfg.enabled_tools, "all": list(TOOL_NAMES)}


@router.put("/tools")
@guard
async def set_tools(body: ToolsIn, s: AppState = Depends(state)):
    from stm.mcp import tools as mt

    s.reload_config()
    before = s.cfg.enabled_tools
    if body.enabled is not None:
        after = mt.validate(body.enabled)
    else:
        after = mt.apply_changes(before, body.enable, body.disable, all_on=body.all, read_only=body.read_only)
    change = mt.describe_change(before, after)
    if change:
        from stm import config as cfgmod
        if not s.cfg.path.is_file():
            cfgmod.write_default(s.cfg.root)
            s.reload_config()
        s.cfg.set_enabled_tools(after)
        s.store.log_activity(f"Tools changed: {change}", source="user")
    s.reload_config()
    pending = s.mcp.connected() and sorted(s.cfg.enabled_tools) != sorted(s.mcp.tools)
    return {"enabled": s.cfg.enabled_tools, "change": change, "pending_change": pending,
            "note": "Changes apply on next connection" if pending else ""}


@router.get("/activity")
@guard
async def activity(n: int = 20, s: AppState = Depends(state)):
    return [{"time": e.time.isoformat(), "short": e.short(), "source": e.source, "message": e.message}
            for e in s.store.recent_activity(max(1, min(n, 500)))]


@router.post("/activity")
@guard
async def add_activity(body: ActivityIn, s: AppState = Depends(state)):
    e = s.store.log_activity(body.message, source=body.source)
    return {"short": e.short()}
