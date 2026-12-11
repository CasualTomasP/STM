"""Self-contained HTML report of a robustness run (scorecard + one section per test)."""

from __future__ import annotations

import math
from importlib import resources

import jinja2

from stm.analytics import svg


def _num(v, d=2):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    if isinstance(v, int):
        return f"{v:,}"
    return f"{v:,.{d}f}"


def _charts(summary: dict) -> dict:
    out = {}
    for r in summary["results"]:
        d = r.get("details") or {}
        k = r["key"]
        if k == "multiverse" and d.get("per_market"):
            vals = [x.get("cagr_pct") or 0.0 for x in d["per_market"]]
            out[k] = svg.bar_chart(sorted(vals), [f"#{i + 1}" for i in range(len(vals))],
                                   colors=[svg.POS if v > 0 else svg.NEG for v in sorted(vals)],
                                   label="CAGR per market (sorted)")
        elif k == "montecarlo" and d.get("hist"):
            labels = [f"{a:.0f}%" for a in d["edges"][:-1]]
            cols = [svg.NEG if a > d["limit"] else svg.ACCENT for a in d["edges"][:-1]]
            out[k] = svg.bar_chart(d["hist"], labels, colors=cols, label="Max drawdown distribution")
        elif k == "costs" and d.get("curve"):
            out[k] = svg.bar_chart([c["return_pct"] for c in d["curve"]], [f"{c['bps']:g} bps" for c in d["curve"]],
                                   colors=[svg.POS if c["return_pct"] > 0 else svg.NEG for c in d["curve"]],
                                   label="Return by slippage")
        elif k == "period_split" and d.get("periods"):
            out[k] = svg.bar_chart(d["periods"], ["P1", "P2", "P3 (hold-out)", "P4 (hold-out)"],
                                   colors=[svg.POS if v > 0 else svg.NEG for v in d["periods"]], label="Annual return per period")
        elif k == "adversarial" and d.get("distribution"):
            vals = sorted(v for v in d["distribution"] if v is not None)
            out[k] = svg.bar_chart(vals, [str(i + 1) for i in range(len(vals))],
                                   colors=[svg.POS if v > 0 else svg.NEG for v in vals], label="CAGR of candidate markets")
    return out


def _sweep_grid(summary: dict):
    """2-parameter heatmap of the sweep metric (if the sweep had exactly two axes)."""
    r = next((x for x in summary["results"] if x["key"] == "sweep"), None)
    if not r:
        return None
    d = r.get("details") or {}
    names = d.get("names") or []
    if len(names) < 2:
        return None
    a, b = names[:2]
    rows = [x for x in d.get("rows", []) if x.get("ok")]
    av = sorted({x["params"][a] for x in rows})
    bv = sorted({x["params"][b] for x in rows})
    m = d.get("metric", "sharpe")
    cell = {}
    for x in rows:
        key = (x["params"][a], x["params"][b])
        cell.setdefault(key, []).append(x.get(m))
    grid = [[(sum(v for v in cell.get((i, j), []) if v is not None) / max(1, len([v for v in cell.get((i, j), []) if v is not None]))
              if cell.get((i, j)) else None) for j in bv] for i in av]
    return {"a": a, "b": b, "av": av, "bv": bv, "grid": grid, "metric": m}


def render(summary: dict) -> str:
    src = resources.files("stm").joinpath("analytics", "templates", "robustness.html.j2").read_text(encoding="utf-8")
    env = jinja2.Environment(autoescape=True, trim_blocks=True, lstrip_blocks=True)
    env.filters["num"] = _num
    env.globals["heat"] = lambda v, s=1.0: svg.heat_colour(v, s)
    tpl = env.from_string(src)
    return tpl.render(s=summary, charts=_charts(summary), sweep=_sweep_grid(summary),
                      by_key={r["key"]: r for r in summary["results"]})
