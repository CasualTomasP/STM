"""Run persistence: db/runs/<run_id>/ + one row in db/run_log.csv; run exports.

db/runs/<run_id>/
  trades.csv equity.csv summary.json report.html
  risk_log.csv decisions.csv shadow_trades.csv halts.csv
  config.json   strategy + exact params, risk profile (full) + overrides, market, run config
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

from stm.workspace import runlog
from stm.workspace.fileio import clean
from stm.workspace.store import Store, StoreError

RUN_FILES = ("trades.csv", "equity.csv", "summary.json", "report.html", "risk_log.csv",
             "decisions.csv", "shadow_trades.csv", "halts.csv", "config.json", "chart.json")


class RunNotFound(LookupError):
    pass


def dump_json(obj, path: Path) -> None:
    path.write_text(json.dumps(clean(obj), indent=2), encoding="utf-8")


def _fmt(v, d=2):
    return "" if v is None else f"{v:.{d}f}"


def save_run(store: Store, result, summary: dict, *, market=None, report_html: str | None = None,
             overrides: dict | None = None, notes: str = "", strategy_label: str | None = None,
             chart: dict | None = None) -> str:
    run_id, d = store.new_run_dir()
    summary.setdefault("meta", {})["run_id"] = run_id
    result.trades.to_csv(d / "trades.csv", index=False, lineterminator="\n")
    result.equity.to_csv(d / "equity.csv", index=False, lineterminator="\n")
    result.risk_log.to_csv(d / "risk_log.csv", index=False, lineterminator="\n")
    result.decisions.to_csv(d / "decisions.csv", index=False, lineterminator="\n")
    result.shadow_trades.to_csv(d / "shadow_trades.csv", index=False, lineterminator="\n")
    result.halts.to_csv(d / "halts.csv", index=False, lineterminator="\n")
    dump_json(summary, d / "summary.json")
    spec = (getattr(market, "meta", {}) or {}).get("spec", {}) if market is not None else {}
    dump_json({
        "run_id": run_id,
        "strategy": result.strategy, "strategy_label": strategy_label or result.strategy,
        "params": result.params,
        "risk_profile": result.profile.to_dict(), "overrides": overrides or {},
        "market_id": result.market_id, "market_spec": spec,
        "run_config": result.config, "symbols": result.symbols,
    }, d / "config.json")
    if report_html is not None:
        (d / "report.html").write_text(report_html, encoding="utf-8")
    if chart is None and market is not None:
        try:
            from stm.analytics.chartdata import run_chart
            chart = run_chart(result, market)
        except Exception:
            chart = None
    if chart is not None:
        dump_json(chart, d / "chart.json")
    k = summary["kpi"]
    first = summary["meta"].get("first_bar") or ""
    last = summary["meta"].get("last_bar") or ""
    run_notes = notes or ("; ".join(summary["meta"].get("notes") or []))
    if overrides:
        run_notes = (run_notes + "; " if run_notes else "") + "modified: " + ", ".join(f"{a}={b}" for a, b in overrides.items())
    runlog.append_row(store.run_log_path, {
        "run_id": run_id,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "strategy": strategy_label or result.strategy,
        "market": (f"{spec.get('preset', '?')} · {spec.get('seed', '?')}" if spec else result.market_id)
                  + (f" · {result.config['instrument'].upper()}" if result.config.get("instrument", "shares") != "shares" else ""),
        "period": f"{first[:10]}..{last[:10]}",
        "net_profit": _fmt(k["net_profit"]),
        "cagr": _fmt(k["cagr_pct"]),
        "max_dd": _fmt(k["max_drawdown_pct"]),
        "sharpe": _fmt(k["sharpe"]),
        "trades": str(k["trades"]),
        "win_rate": _fmt(k["win_rate_pct"], 1),
        "verdict": "",
        "export_status": "",
        "notes": run_notes,
        "used_ticks": "true" if result.config.get("used_ticks") else "",
    })
    try:
        from stm.robustness.common import record_trials
        record_trials(store, strategy_label or result.strategy, 1, "run", run_id)
    except Exception:
        pass
    return run_id


def run_dir(store: Store, run_id: str) -> Path:
    try:
        d = store.run_dir(run_id)
    except StoreError as exc:
        raise RunNotFound(str(exc)) from exc
    if not (d / "summary.json").is_file():
        raise RunNotFound(f"run {run_id!r} not found in {store.runs_dir}")
    return d


def load_summary(store: Store, run_id: str) -> dict:
    return json.loads((run_dir(store, run_id) / "summary.json").read_text(encoding="utf-8"))


def load_config(store: Store, run_id: str) -> dict:
    return json.loads((run_dir(store, run_id) / "config.json").read_text(encoding="utf-8"))


def list_runs(store: Store, text_filter: str = "") -> list[dict]:
    rows = runlog.read_rows(store.run_log_path)
    if text_filter:
        f = text_filter.lower()
        rows = [r for r in rows if any(f in str(v).lower() for v in r.values())]
    return rows


def export_run(store: Store, run_id: str) -> Path:
    """Copy a run's files to exports/runs/<run_id>/ and mark it in the run log."""
    src = run_dir(store, run_id)
    dst = store.export_dir("runs") / run_id
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for name in RUN_FILES:
        if (src / name).is_file():
            shutil.copy2(src / name, dst / name)
    try:
        runlog.update_row(store.run_log_path, run_id, export_status="run exported")
    except runlog.RunLogError:
        pass
    return dst


def export_log(store: Store, text_filter: str = "") -> Path:
    """Export the (filtered) run log as CSV to exports/runs/."""
    import csv

    rows = list_runs(store, text_filter)
    out = store.export_dir("runs") / f"run_log_{datetime.now():%Y%m%d_%H%M%S}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=runlog.COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in runlog.COLUMNS})
    return out


def prepare_backtest(store: Store, cfg, *, strategy: str, market_id: str, params: dict | None = None,
                     profile: str = "Normal", overrides: dict | None = None, capital: float | None = None,
                     shorts: bool = True, on_close: bool = False, symbols: list[str] | None = None,
                     baseline: bool = True,
                     save: bool = True, notes: str = "", activity_source: str | None = None,
                     intrabar: bool = False, decision_mode: str = "per_second", instrument: str = "shares"):
    """Validate the inputs now, return `execute(ctx=None)` that runs, analyses and (optionally) saves.

    The one backtest pipeline for the CLI, the API and MCP. `activity_source` set = log the run to the activity feed."""
    from types import SimpleNamespace

    from stm.analytics import analyze, chartdata
    from stm.analytics.report import render
    from stm.engine.risk import store as rstore
    from stm.engine.risk.profile import with_overrides
    from stm.engine.runner import RunConfig, run_backtest
    from stm.generator import storage
    from stm.strategies import registry

    strat = registry.create(strategy, params or None, store)
    prof, applied = with_overrides(rstore.load(store, profile), overrides or None)
    meta = storage.load_meta(store, market_id)           # 404 early
    if instrument not in ("shares", "cfd", "fx"):
        raise ValueError(f"instrument must be shares, cfd or fx, got {instrument!r}")
    if meta.get("asset") == "forex":
        instrument = "fx"                                # forex always uses spread and swap
    commission = (overrides or {}).get("commission") if instrument == "cfd" else None   # the slider wins over the profile
    if decision_mode not in ("per_second", "fast"):
        raise ValueError(f"decision_mode must be per_second or fast, got {decision_mode!r}")

    def execute(ctx=None):
        progress = ctx.progress if ctx else (lambda *a, **k: None)
        progress(0.05, "loading market")
        mkt = storage.load(store, market_id)
        progress(0.15, "running backtest")
        rc = RunConfig(capital=capital or cfg.starting_capital, short_selling=shorts,
                       process_orders_on_close=on_close, symbols=symbols or None, intrabar=intrabar, decision_mode=decision_mode,
                       trades_root=str(store.market_data_dir) if intrabar else None, instrument=instrument,
                       commission_pct=commission)
        res = run_backtest(mkt, strat, prof, rc)
        progress(0.6, "analysing (random-entry baseline)" if baseline else "analysing")
        summary = analyze(res, mkt, baseline=baseline, overrides=applied)
        chart = chartdata.run_chart(res, mkt)
        run_id = None
        if save:
            progress(0.85, "saving")
            run_id = save_run(store, res, summary, market=mkt, overrides=applied, notes=notes, chart=chart)
            (run_dir(store, run_id) / "report.html").write_text(render(res, summary, mkt, run_id), encoding="utf-8")
            if activity_source:
                who = "Claude" if activity_source == "claude" else "You"
                store.log_activity(f"{who} ran backtest {run_id}", source=activity_source)
        return SimpleNamespace(res=res, mkt=mkt, prof=prof, applied=applied, summary=summary, chart=chart,
                               run_id=run_id)

    return execute


def run_backtest_job(store: Store, cfg, **kw):
    """`work(ctx)` for the job queue (API) and MCP: the pipeline's result as a JSON-ready dict."""
    execute = prepare_backtest(store, cfg, **kw)

    def work(ctx):
        o = execute(ctx)
        return clean({"run_id": o.run_id, "summary": o.summary, "chart": o.chart,
                      "trades": o.res.trades.head(200).to_dict("records"),
                      "blocked": o.res.risk_log.head(500).to_dict("records")})

    return work
