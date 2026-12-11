"""Comparison report of saved runs (Runs screen → Compare N selected, `stm compare`)."""

from __future__ import annotations

import math
from datetime import datetime
from importlib import resources
from pathlib import Path

import jinja2
import numpy as np
import pandas as pd

from stm import __version__
from stm.analytics import svg

COLOURS = ["#60a5fa", "#f472b6", "#4ade80", "#fbbf24", "#a78bfa", "#2dd4bf", "#fb923c", "#e879f9"]

ROWS = [
    # (section, label, getter, format, better: 'hi' | 'lo' | None)
    ("Performance", "Net profit", lambda s: s["kpi"]["net_profit"], "money", "hi"),
    ("Performance", "Return", lambda s: s["kpi"]["net_profit_pct"], "pct", "hi"),
    ("Performance", "CAGR", lambda s: s["kpi"]["cagr_pct"], "pct", "hi"),
    ("Performance", "Max drawdown", lambda s: s["kpi"]["max_drawdown_pct"], "pct", "hi"),
    ("Performance", "Sharpe", lambda s: s["kpi"]["sharpe"], "num", "hi"),
    ("Performance", "Sortino", lambda s: s["equity"]["sortino"], "num", "hi"),
    ("Performance", "Volatility", lambda s: s["equity"]["volatility_pct"], "upct", "lo"),
    ("Performance", "Trades", lambda s: s["kpi"]["trades"], "int", None),
    ("Performance", "Win rate", lambda s: s["kpi"]["win_rate_pct"], "upct", "hi"),
    ("Performance", "Profit factor", lambda s: s["performance"]["all"].get("profit_factor"), "num", "hi"),
    ("Performance", "Expectancy", lambda s: s["performance"]["all"].get("expectancy_r"), "r", "hi"),
    ("Performance", "Avg bars in trade", lambda s: s["performance"]["all"].get("avg_bars"), "num1", None),
    ("Performance", "Fees paid", lambda s: s["performance"]["all"].get("commission_paid"), "money0", "lo"),
    ("Risk", "Calmar", lambda s: s["risk_metrics"]["calmar"], "num", "hi"),
    ("Risk", "Ulcer index", lambda s: s["risk_metrics"]["ulcer"], "num1", "lo"),
    ("Risk", "CVaR 95 %", lambda s: s["risk_metrics"]["cvar95_pct"], "pct", "hi"),
    ("Risk", "Longest drawdown (bars)", lambda s: s["risk_metrics"]["longest_dd_bars"], "int", "lo"),
    ("Risk", "Risk of ruin", lambda s: s["risk_metrics"]["risk_of_ruin_pct"], "upct", "lo"),
    ("Risk", "Avg / max heat", lambda s: (s["risk_metrics"]["avg_heat_pct"], s["risk_metrics"]["max_heat_pct"]), "pair", None),
    ("Risk", "Time in market", lambda s: s["risk_metrics"]["time_in_market_pct"], "upct", None),
    ("Risk", "Blocked / shrunk", lambda s: (s["risk_metrics"]["blocked"], s["risk_metrics"]["shrunk"]), "pairi", None),
    ("Benchmarks", "Buy & hold", lambda s: s["benchmarks"]["buy_hold_return_pct"], "pct", None),
    ("Benchmarks", "Edge vs buy & hold", lambda s: s["benchmarks"]["edge_vs_buy_hold_pct"], "pct", "hi"),
    ("Benchmarks", "Random entry", lambda s: (s["benchmarks"].get("random_entry") or {}).get("return_pct"), "pct", None),
    ("Benchmarks", "Edge vs random entry", lambda s: s["benchmarks"].get("edge_vs_random_pct"), "pct", "hi"),
]


def _fmt(v, kind: str) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    if kind == "money":
        return f"{v:+,.0f}"
    if kind == "money0":
        return f"{v:,.0f}"
    if kind == "pct":
        return f"{v:+.1f} %" if v else "0.0 %"
    if kind == "upct":
        return f"{v:.1f} %"
    if kind == "int":
        return f"{int(v):,}"
    if kind == "num1":
        return f"{v:.1f}"
    if kind == "r":
        return f"{v:+.2f} R"
    if kind == "pair":
        a, b = v
        return f"{_fmt(a, 'num1')} / {_fmt(b, 'num1')} %"
    if kind == "pairi":
        return f"{v[0]} / {v[1]}"
    return f"{v:.2f}"


def _load(store, run_id: str) -> dict:
    from stm.workspace import runs as runstore

    d = runstore.run_dir(store, run_id)
    eq = pd.read_csv(d / "equity.csv")
    return {"id": run_id, "summary": runstore.load_summary(store, run_id), "config": runstore.load_config(store, run_id),
            "equity": eq["equity"].to_numpy(float), "dd": eq["drawdown"].to_numpy(float) * 100.0}


def build(store, run_ids: list[str]) -> dict:
    if len(run_ids) < 2:
        raise ValueError("select at least two runs to compare")
    if len(run_ids) > len(COLOURS):
        raise ValueError(f"compare at most {len(COLOURS)} runs at a time")
    runs = [_load(store, r) for r in run_ids]
    rows, section = [], None
    for sec, label, get, kind, better in ROWS:
        vals = []
        for r in runs:
            try:
                vals.append(get(r["summary"]))
            except (KeyError, TypeError):
                vals.append(None)
        best = None
        nums = [v for v in vals if isinstance(v, (int, float)) and v is not None and math.isfinite(v)]
        if better and len(nums) == len(vals) and len(set(nums)) > 1:
            target = max(nums) if better == "hi" else min(nums)
            best = [isinstance(v, (int, float)) and v == target for v in vals]
        rows.append({"section": sec if sec != section else "", "label": label,
                     "cells": [_fmt(v, kind) for v in vals], "best": best})
        section = sec
    # parameters (union; differing values highlighted)
    keys = []
    for r in runs:
        for k in r["summary"]["meta"]["params"]:
            if k not in keys:
                keys.append(k)
    params = []
    for k in keys:
        vals = [r["summary"]["meta"]["params"].get(k, "–") for r in runs]
        params.append({"name": k, "cells": [str(v) for v in vals], "diff": len({str(v) for v in vals}) > 1})
    # risk-profile differences against the first run
    base = runs[0]["config"]["risk_profile"]["rules"]
    profile_diff = []
    for i, r in enumerate(runs[1:], 1):
        rules = r["config"]["risk_profile"]["rules"]
        for rule, vals in rules.items():
            for name, v in vals.items():
                b = base.get(rule, {}).get(name)
                if b != v:
                    profile_diff.append({"run": r["id"], "setting": f"{rule}.{name}", "base": b, "value": v})
    # regimes and exits
    regimes = ["bull", "range", "bear", "crash"]
    by_regime = []
    for g in regimes:
        cells = []
        for r in runs:
            hit = next((x for x in r["summary"]["detailed"]["by_true_regime"] if x["key"] == g), None)
            cells.append(f"{hit['trades']} · {_fmt(hit['avg_r'], 'r')}" if hit else "–")
        by_regime.append({"regime": g, "cells": cells})
    exits = sorted({x["key"] for r in runs for x in r["summary"]["detailed"]["exits_by_reason"]})
    by_exit = [{"reason": e, "cells": [str(next((x["trades"] for x in r["summary"]["detailed"]["exits_by_reason"]
                                                 if x["key"] == e), 0)) for r in runs]} for e in exits]
    # charts: equity normalised to 100 at the start, plotted over the fraction of each run's period
    pts = 400
    def resample(a):
        if len(a) < 2:
            return a
        x = np.linspace(0, len(a) - 1, pts)
        return np.interp(x, np.arange(len(a)), a)
    eq_series = [{"y": resample(r["equity"] / r["equity"][0] * 100.0), "color": COLOURS[i], "width": 2}
                 for i, r in enumerate(runs)]
    dd_series = [{"y": resample(r["dd"]), "color": COLOURS[i], "width": 1.5} for i, r in enumerate(runs)]
    from stm.workspace import runlog
    log = {row["run_id"]: row for row in runlog.read_rows(store.run_log_path)}
    heads = []
    for i, r in enumerate(runs):
        m = r["summary"]["meta"]
        spec = r["config"].get("market_spec") or {}
        heads.append({"id": r["id"], "colour": COLOURS[i], "strategy": m["strategy"], "profile": m["profile"],
                      "market": f"{spec.get('preset', '?')} · {spec.get('seed', '?')}" if spec else m["market_id"],
                      "period": f"{(m.get('first_bar') or '')[:10]} → {(m.get('last_bar') or '')[:10]}",
                      "overrides": m.get("overrides") or {}, "verdict": log.get(r["id"], {}).get("verdict", "")})
    same_market = len({r["summary"]["meta"]["market_id"] for r in runs}) == 1
    return {"created": datetime.now().replace(microsecond=0).isoformat(sep=" "), "app": f"stm {__version__}",
            "runs": heads, "rows": rows, "params": params, "profile_diff": profile_diff, "by_regime": by_regime,
            "by_exit": by_exit, "same_market": same_market,
            "equity_svg": svg.line_chart(eq_series, baseline=100.0, label="Equity, start = 100", height_px=240,
                                         y_fmt="{:,.0f}"),
            "dd_svg": svg.line_chart(dd_series, baseline=0.0, h=120, height_px=130, label="Drawdown %", y_fmt="{:.0f} %")}


def render(data: dict) -> str:
    src = resources.files("stm").joinpath("analytics", "templates", "compare.html.j2").read_text(encoding="utf-8")
    env = jinja2.Environment(autoescape=True, trim_blocks=True, lstrip_blocks=True)
    return env.from_string(src).render(d=data)


def write(store, run_ids: list[str]) -> Path:
    data = build(store, run_ids)
    out = store.db_dir / "compare"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"compare_{'_'.join(run_ids)[:80]}_{datetime.now():%Y%m%d_%H%M%S}.html"
    path.write_text(render(data), encoding="utf-8")
    return path

