"""Application state shared by the API routes: config, store, jobs, MCP connection."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from stm import config as cfgmod
from stm.api.jobs import JobManager
from stm.workspace.store import Store

HEARTBEAT_TIMEOUT = 20.0     # seconds without a heartbeat -> MCP shown as disconnected


@dataclass
class McpSession:
    session: str
    pid: int | None = None
    client: str = ""
    tools: list[str] = field(default_factory=list)     # tools the server registered
    started: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    restart_requested: bool = False


@dataclass
class McpState:
    """All MCP server processes registered with the app (Claude Desktop may run several)."""
    sessions: dict[str, McpSession] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def live(self) -> list[McpSession]:
        """Sessions seen within the timeout; drops the older ones. Caller need not hold the lock."""
        now = time.time()
        with self.lock:
            for k in [k for k, v in self.sessions.items() if now - v.last_seen >= HEARTBEAT_TIMEOUT]:
                del self.sessions[k]
            return list(self.sessions.values())

    def latest(self) -> McpSession | None:
        return max(self.live(), key=lambda v: v.last_seen, default=None)

    def connected(self) -> bool:
        return bool(self.live())

    @property
    def tools(self) -> list[str]:
        v = self.latest()
        return v.tools if v else []


class AppState:
    def __init__(self, home: Path | None = None):
        self.cfg = cfgmod.load(home)
        self.store = Store.from_config(self.cfg)
        self.store.init()
        from stm.marketdata import build
        build.set_root(self.cfg.root)          # the user's stock list lives in the workspace
        try:                                   # first start of a fresh workspace: example strategies
            from stm.strategies import examples
            examples.install(self.store)       # no-op when db/strategies already has strategies
        except Exception:
            pass
        self.jobs = JobManager(workers=2)
        self.mcp = McpState()
        self.started = time.time()
        self.show_window = None                # set by the app window: bring it to the front
        self.close_window = None               # set by the app window: close it (quits the app)

    def reload_config(self) -> None:
        self.cfg = cfgmod.load(self.cfg.root)

    @property
    def home(self) -> str:
        return str(self.cfg.root)
