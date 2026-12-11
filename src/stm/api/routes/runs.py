"""Backtest screen and Runs screen: run a backtest, run log, run details, report, exports."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from stm.api.deps import clean, guard, job_ref, state
from stm.api.state import AppState

router = APIRouter(prefix="/api", tags=["runs"])


class BacktestIn(BaseModel):
    strategy: str
    market_id: str
    params: dict = Field(default_factory=dict)
    profile: str = "Normal"
    overrides: dict = Field(default_factory=dict)     # sizing_method, risk_per_trade, commission, slippage
    shorts: bool = True
    on_close: bool = False
    symbols: list[str] | None = None
    intrabar: bool = False                             # decide on the forming bar (sub-bar replay)
    decision_mode: str = "per_second"                  # per_second | fast (only differs on days with tick data)
    instrument: str = "shares"                         # shares | cfd (forex markets always use fx)
    save: bool = True
    baseline: bool = True
    notes: str = ""
    source: str = "user"                               # user | claude (activity log)


class FineTuneIn(BaseModel):
    decision_mode: str = "per_second"


class LogFilter(BaseModel):
    filter: str = ""


class CompareIn(BaseModel):
    run_ids: list[str]


@router.post("/backtest")
@guard
def backtest(body: BacktestIn, s: AppState = Depends(state)):
    from stm.workspace.runs import run_backtest_job

    work = run_backtest_job(s.store, s.cfg, strategy=body.strategy, market_id=body.market_id, params=body.params,
                            profile=body.profile, overrides=body.overrides, shorts=body.shorts,
                            on_close=body.on_close, symbols=body.symbols,
                            intrabar=body.intrabar, decision_mode=body.decision_mode, instrument=body.instrument, baseline=body.baseline, save=body.save, notes=body.notes, activity_source=body.source)
    return job_ref(s.jobs.submit("backtest", f"Backtest {body.strategy}", work, body.strategy))


@router.get("/runs")
@guard
def run_log(filter: str = "", s: AppState = Depends(state)):
    from stm.workspace import runs as runstore
    return runstore.list_runs(s.store, filter)


class RunIdsIn(BaseModel):
    ids: list[str]


@router.post("/runs/delete")
@guard
def delete_runs(body: RunIdsIn, s: AppState = Depends(state)):
    from stm.workspace import delete as dl

    out = dl.delete_runs(s.store, body.ids)
    n = len(out["deleted"])
    if n:
        s.store.log_activity(f"You deleted {n} run{'' if n == 1 else 's'}", source="user")
    return out


@router.get("/runs/{run_id}")
@guard
def run_detail(run_id: str, trades: int = 200, s: AppState = Depends(state)):
    import pandas as pd

    from stm.workspace import runs as runstore

    d = runstore.run_dir(s.store, run_id)
    out = {"run_id": run_id, "summary": runstore.load_summary(s.store, run_id),
           "config": runstore.load_config(s.store, run_id)}
    chart = d / "chart.json"
    out["chart"] = json.loads(chart.read_text(encoding="utf-8")) if chart.is_file() else None
    if (d / "trades.csv").is_file():
        out["trades"] = pd.read_csv(d / "trades.csv").head(trades).to_dict("records")
    out["has_report"] = (d / "report.html").is_file()
    return clean(out)


@router.post("/runs/{run_id}/fine-tune")
@guard
def fine_tune(run_id: str, body: FineTuneIn | None = None, s: AppState = Depends(state)):
    from stm.workspace import finetune

    from stm.workspace import runs as runstore

    work = finetune.prepare(s.store, s.cfg, run_id, body.decision_mode if body else "per_second")
    return job_ref(s.jobs.submit("fine_tune", f"Fine-tune {run_id}", lambda ctx: clean(work(ctx)),
                                 runstore.load_config(s.store, run_id)["strategy"]))


@router.get("/runs/{run_id}/fine-tune")
@guard
def fine_tune_result(run_id: str, s: AppState = Depends(state)):
    from stm.workspace import finetune
    return finetune.load(s.store, run_id)


@router.get("/runs/{run_id}/fine-tune/trades.csv")
@guard
def fine_tune_csv(run_id: str, s: AppState = Depends(state)):
    from stm.workspace import finetune

    finetune.load(s.store, run_id)
    return FileResponse(finetune.out_dir(s.store, run_id) / "trades.csv", media_type="text/csv",
                        filename=f"{run_id}_fine_tune_trades.csv")


@router.get("/runs/{run_id}/fine-tune/chart.html")
@guard
def fine_tune_chart(run_id: str, s: AppState = Depends(state)):
    from stm.workspace import finetune

    finetune.load(s.store, run_id)
    return FileResponse(finetune.out_dir(s.store, run_id) / "chart.html", media_type="text/html")


@router.get("/runs/{run_id}/blocked")
@guard
def blocked(run_id: str, s: AppState = Depends(state)):
    import pandas as pd

    from stm.workspace import runs as runstore

    f = runstore.run_dir(s.store, run_id) / "risk_log.csv"
    return clean(pd.read_csv(f).to_dict("records")) if f.is_file() and f.stat().st_size > 0 else []


@router.get("/runs/{run_id}/report")
@guard
def report(run_id: str, s: AppState = Depends(state)):
    from stm.workspace import runs as runstore

    f = runstore.run_dir(s.store, run_id) / "report.html"
    if not f.is_file():
        raise HTTPException(404, "this run has no report")
    return FileResponse(f, media_type="text/html")


@router.post("/runs/{run_id}/export")
@guard
def export_run(run_id: str, s: AppState = Depends(state)):
    from stm.workspace import runs as runstore
    return {"folder": str(runstore.export_run(s.store, run_id))}


@router.post("/runs/export-log")
@guard
def export_log(body: LogFilter | None = None, s: AppState = Depends(state)):
    from stm.workspace import runs as runstore
    return {"file": str(runstore.export_log(s.store, body.filter if body else ""))}


@router.post("/runs/compare")
@guard
def compare(body: CompareIn, s: AppState = Depends(state)):
    from stm.analytics import compare as cmp
    path = cmp.write(s.store, body.run_ids)
    return {"file": path.name, "url": f"/api/compare/{path.name}"}


@router.get("/compare/{name}")
@guard
def compare_report(name: str, s: AppState = Depends(state)):
    f = s.store.db_dir / "compare" / name
    if "/" in name or "\\" in name or not name.endswith(".html") or not f.is_file():
        raise HTTPException(404, "comparison report not found")
    return FileResponse(f, media_type="text/html")


@router.get("/exports")
@guard
def exports(s: AppState = Depends(state)):
    out = []
    for kind in ("strategy", "market", "runs"):
        d = s.store.export_dir(kind)
        if d.is_dir():
            for f in sorted(d.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)[:50]:
                out.append({"kind": kind, "name": f.name, "path": str(f), "size": f.stat().st_size if f.is_file() else None})
    return out


class VerifyIn(BaseModel):
    path: str


@router.post("/exports/verify")
@guard
def verify_export(body: VerifyIn, s: AppState = Depends(state)):
    from pathlib import Path as _P

    from stm.workspace import export as ex

    def work(ctx):
        ctx.progress(0.2, "re-running the reference backtest")
        return clean(ex.verify(s.store, _P(body.path)))

    return job_ref(s.jobs.submit("verify", f"Verify {_P(body.path).name}", work))
