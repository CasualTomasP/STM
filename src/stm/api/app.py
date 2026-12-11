"""FastAPI app (local only, 127.0.0.1): JSON API for the UI, the CLI and the MCP server,
plus the UI pages and static files."""

from __future__ import annotations

import contextlib
import socket
from importlib import resources
from pathlib import Path

from urllib.parse import urlsplit

import jinja2
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from stm import __version__
from stm.api.routes import core, markets, mcp, risk, robustness, runs, strategies
from stm.api.state import AppState

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def _hostname(value: str) -> str | None:
    """Host name of a Host header ('127.0.0.1:8765') or an Origin ('http://localhost:8765')."""
    try:
        return urlsplit(value if "://" in value else f"//{value}").hostname
    except ValueError:
        return None


def _ui_path(*parts) -> Path:
    return Path(str(resources.files("stm").joinpath("ui", *parts)))


def create_app(home: Path | None = None) -> FastAPI:
    st = AppState(home)

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        yield
        st.jobs.shutdown()

    app = FastAPI(title="StrategyTestMockUp", version=__version__, docs_url="/api/docs", redoc_url=None,
                  openapi_url="/api/openapi.json", lifespan=lifespan)
    app.state.stm = st
    app.state.templates = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(_ui_path("templates"))), autoescape=True,
        trim_blocks=True, lstrip_blocks=True)
    for r in (core.router, markets.router, strategies.router, runs.router, risk.router, robustness.router, mcp.router):
        app.include_router(r)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        # The API saves and runs Python code: refuse DNS-rebinding hosts and cross-site writes.
        if (_hostname(request.headers.get("host", "")) not in LOCAL_HOSTS
                or (request.method not in SAFE_METHODS and "origin" in request.headers
                    and _hostname(request.headers["origin"]) not in LOCAL_HOSTS)):
            return JSONResponse({"detail": "forbidden: the API only accepts requests from this app"}, status_code=403)
        return await call_next(request)
    app.mount("/static", StaticFiles(directory=str(_ui_path("static"))), name="static")

    return app


def free_port(host: str, preferred: int, tries: int = 20) -> int:
    """The configured port, or the next free one."""
    for port in range(preferred, preferred + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"no free port in {preferred}..{preferred + tries - 1}")


def port_file(store) -> Path:
    """Where the running app publishes its port (the MCP server reads it)."""
    return store.db_dir / "app.json"
