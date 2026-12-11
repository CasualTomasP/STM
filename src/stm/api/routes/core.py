"""Status, jobs (poll + Server-Sent Events) and the UI pages."""

from __future__ import annotations

import asyncio
import json
import threading

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse

from stm import __version__
from stm.api.deps import clean, guard, state
from stm.api.state import AppState

router = APIRouter(tags=["core"])

SCREENS = {
    "market": ("Market", "market.html"),
    "strategy": ("Strategy", "strategy.html"),
    "backtest": ("Backtest", "backtest.html"),
    "robustness": ("Robustness", "robustness.html"),
    "risk": ("Robustness", "risk.html"),          # 4b, a sub-screen of the Robustness tab
    "runs": ("Runs", "runs.html"),
}
TABS = [("market", "Market"), ("strategy", "Strategy"), ("backtest", "Backtest"), ("robustness", "Robustness"),
        ("runs", "Runs")]


@router.get("/api/status")
@guard
async def status(s: AppState = Depends(state)):
    return {"app": "StrategyTestMockUp", "version": __version__, "home": s.home,
            "db": str(s.store.db_dir), "exports": str(s.store.exports_dir),
            "account": {"starting_capital": s.cfg.starting_capital, "currency": s.cfg.currency},
            "mcp_connected": s.mcp.connected(), "jobs_running": sum(j.status == "running" for j in s.jobs.list())}


@router.post("/api/app/show")
async def app_show(s: AppState = Depends(state)):
    """Bring the app window to the front (a second launch of the app calls this, then exits)."""
    if s.show_window is None:
        raise HTTPException(409, "this server has no app window")
    # the window calls block on the UI thread (slow on CI); answer now so the caller's short timeout holds
    threading.Thread(target=s.show_window, daemon=True).start()
    return {"shown": True}


@router.get("/api/jobs")
async def jobs(s: AppState = Depends(state)):
    return [j.to_dict(with_result=False) for j in s.jobs.list()[:50]]


@router.get("/api/jobs/{job_id}")
async def job(job_id: str, s: AppState = Depends(state)):
    j = s.jobs.get(job_id)
    if j is None:
        raise HTTPException(404, "job not found")
    return clean(j.to_dict())


@router.delete("/api/jobs/{job_id}")
async def cancel(job_id: str, s: AppState = Depends(state)):
    return {"cancelled": s.jobs.cancel(job_id)}


@router.get("/api/jobs/{job_id}/events")
async def events(job_id: str, request: Request, s: AppState = Depends(state)):
    """Server-Sent Events: one `progress` event per change, a final `done` / `error` event."""
    j = s.jobs.get(job_id)
    if j is None:
        raise HTTPException(404, "job not found")

    async def stream():
        version = -1
        while True:
            if await request.is_disconnected():
                return
            version = await asyncio.to_thread(s.jobs.wait_change, j, version, 10.0)
            d = clean(j.to_dict(with_result=j.status == "done"))
            kind = j.status if j.status in ("done", "error", "cancelled") else "progress"
            yield f"event: {kind}\ndata: {json.dumps(d)}\n\n"
            if kind != "progress":
                return

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _render(request: Request, screen: str, **ctx):
    tpl = request.app.state.templates.get_template(SCREENS[screen][1])
    html = tpl.render(screen=screen, active_tab=SCREENS[screen][0], tabs=TABS, version=__version__, **ctx)
    return HTMLResponse(html)


@router.get("/", include_in_schema=False)
async def root():
    return RedirectResponse("/market")


@router.get("/market", include_in_schema=False)
async def ui_market(request: Request):
    return _render(request, "market")


@router.get("/strategy", include_in_schema=False)
async def ui_strategy(request: Request):
    return _render(request, "strategy")


@router.get("/backtest", include_in_schema=False)
async def ui_backtest(request: Request):
    return _render(request, "backtest")


@router.get("/robustness", include_in_schema=False)
async def ui_robustness(request: Request):
    return _render(request, "robustness")


@router.get("/robustness/risk", include_in_schema=False)
async def ui_risk(request: Request):
    return _render(request, "risk")


@router.get("/runs", include_in_schema=False)
async def ui_runs(request: Request):
    return _render(request, "runs")
