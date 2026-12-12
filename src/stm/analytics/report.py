"""Self-contained HTML report (jinja2 + inline SVG, no network, no JS)."""

from __future__ import annotations

import math
from importlib import resources

import jinja2
import numpy as np
import pandas as pd

from stm.analytics import benchmarks, svg
from stm.analytics.metrics import drawdown_series

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _env() -> jinja2.Environment:
    src = resources.files("stm").joinpath("analytics", "templates", "report.html.j2").read_text(encoding="utf-8")
    env = jinja2.Environment(autoescape=True, undefined=jinja2.StrictUndefined, trim_blocks=True, lstrip_blocks=True)
    env.filters["num"] = _num
    env.filters["pct"] = lambda v, d=1: "–" if v is None else f"{v:+.{d}f} %" if v != 0 else f"{0:.{d}f} %"
    env.filters["upct"] = lambda v, d=1: "–" if v is None else f"{v:.{d}f} %"
    env.filters["money"] = lambda v: "–" if v is None else f"{v:+,.2f}"
    env.filters["r"] = lambda v: "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:+.2f} R"
    env.filters["sign"] = lambda v: "" if v is None else ("pos" if v > 0 else "neg" if v < 0 else "")
    env.globals["heat"] = svg.heat_colour
    env.globals["REGIME_COLOURS"] = svg.REGIME_COLOURS
    env.globals["MONTHS"] = MONTHS
    return env, env.from_string(src)


def _num(v, d: int = 2) -> str:
    if v is None:
        return "–"
    if isinstance(v, float) and not math.isfinite(v):
        return "–"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return f"{v:,.{d}f}"


def _charts(result, market, summary) -> dict:
    eq = result.equity
    capital = result.config["capital"]
    out = {}
    series = [{"y": eq["equity"].to_numpy(float), "color": svg.ACCENT, "width": 2}]
    short = (((summary.get("market") or {}).get("regimes")) or {}).get("too_short")
    if market is not None:
        sb, eb = result.config.get("start_bar", 0), result.config.get("end_bar")
        bh = benchmarks.buy_and_hold_curve(market, result.symbols, capital, sb, eb).to_numpy(float)
        series.insert(0, {"y": bh, "color": "#71717a", "width": 1.5})
        ref = "INDEX" if "INDEX" in getattr(market, "regimes", {}) else result.symbols[0]
        true = market.regimes[ref]["regime"].iloc[sb:eb].astype(str).tolist()
        out["true_label"] = "Index regime" if ref == "INDEX" else f"{ref} regime"
        out["true_strip"] = "" if short else svg.regime_strip(true, label=f"{out['true_label']} strip")
    else:
        out["true_strip"] = ""
    out["equity"] = svg.line_chart(series, baseline=capital, label="Equity vs buy and hold", height_px=240)
    out["drawdown"] = svg.area_chart(drawdown_series(eq["equity"].to_numpy(float)) * 100.0, label="Underwater")
    exposure = (eq["gross"] / eq["equity"]).replace([np.inf, -np.inf], np.nan).to_numpy(float) * 100.0
    out["exposure"] = svg.line_chart([{"y": exposure, "color": "#a78bfa", "width": 1.5}], h=120, height_px=110,
                                     label="Exposure % of equity", y_fmt="{:.0f} %")
    hist = summary["detailed"]["r_histogram"]
    out["r_hist"] = svg.bar_chart([b["count"] for b in hist], [f"{b['from']:+g}R" for b in hist],
                                  colors=[svg.POS if b["from"] >= 0 else svg.NEG for b in hist],
                                  label="R distribution")
    tr = result.trades
    if len(tr):
        cols = [svg.POS if p > 0 else svg.NEG for p in tr["pnl"]]
        out["mae_mfe"] = svg.scatter(tr["mae_r"].to_numpy(float), tr["mfe_r"].to_numpy(float), cols,
                                     label="MAE vs MFE in R", x_label="MAE R", y_label="MFE R")
    else:
        out["mae_mfe"] = '<p class="muted">No trades.</p>'
    return out


def _monthly_grid(summary) -> list[dict]:
    rows: dict[int, dict] = {}
    for m in summary["detailed"]["monthly"]:
        rows.setdefault(m["year"], {"year": m["year"], "months": [None] * 12})["months"][m["month"] - 1] = m["return_pct"]
    yearly = {y["year"]: y for y in summary["detailed"]["yearly"]}
    out = []
    for y in sorted(rows):
        r = rows[y]
        r["total"] = yearly.get(y, {}).get("return_pct")
        r["bh"] = yearly.get(y, {}).get("buy_hold_pct")
        out.append(r)
    return out


def render(result, summary: dict, market=None, run_id: str = "") -> str:
    env, tpl = _env()
    trades = result.trades.copy()
    if len(trades):
        trades["entry_time"] = pd.to_datetime(trades["entry_time"]).dt.strftime("%Y-%m-%d %H:%M").str.replace(" 00:00", "")
        trades["exit_time"] = pd.to_datetime(trades["exit_time"]).dt.strftime("%Y-%m-%d %H:%M").str.replace(" 00:00", "")
    risk_log = result.risk_log.copy()
    if len(risk_log):
        risk_log["time"] = pd.to_datetime(risk_log["time"]).dt.strftime("%Y-%m-%d %H:%M").str.replace(" 00:00", "")
    return tpl.render(
        run_id=run_id, s=summary, charts=_charts(result, market, summary),
        monthly=_monthly_grid(summary),
        trades=trades.head(500).to_dict("records"), n_trades=len(trades),
        risk_log=risk_log.head(300).to_dict("records"), n_risk_log=len(risk_log),
        profile=result.profile,
        regime_rows=_regime_rows(summary),
    )


def _regime_rows(summary: dict) -> list[dict]:
    from stm.generator.labels import table

    return table(((summary or {}).get("market") or {}).get("regimes"))
