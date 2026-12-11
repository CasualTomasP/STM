"""Cost sensitivity, scenario matrix, noise injection and risk sweep."""

from __future__ import annotations

import time

import numpy as np

from stm.robustness.common import FAIL, PASS, WATCH, TestResult, max_drawdown
from stm.robustness.context import SuiteInput


def cost_sensitivity(si: SuiteInput, *, bps=(0, 5, 10, 15, 20, 30)) -> TestResult:
    t0 = time.perf_counter()
    jobs = []
    for b in bps:
        prof = si.profile.copy()
        prof.set("slippage", "on", True)
        prof.set("slippage", "bps", float(b))
        jobs.append(si.job(profile=prof.to_dict(), tag=b))
    res = si.run(jobs, "cost sensitivity")
    curve = [(r.tag, r.metrics.get("return_pct")) for r in res if r.ok]
    if not curve:
        return TestResult("costs", "Cost sensitivity", FAIL, "runs failed", {})
    xs = np.array([c[0] for c in curve], float)
    ys = np.array([c[1] for c in curve], float)
    current = si.profile.get("slippage", "bps") if si.profile.on("slippage") else 0.0
    if ys[0] <= 0:
        be = 0.0
    elif (ys > 0).all():
        be = None
    else:
        i = int(np.argmax(ys <= 0))
        be = float(xs[i - 1] + (xs[i] - xs[i - 1]) * ys[i - 1] / (ys[i - 1] - ys[i]))
    if be is None:
        status, line = PASS, f"Still profitable at {xs[-1]:g} bps slippage"
    else:
        status = PASS if be >= max(2 * current, 10) else WATCH if be > current else FAIL
        line = f"Break-even at {be:.0f} bps slippage (profile: {current:g} bps)"
    return TestResult("costs", "Cost sensitivity", status, line,
                      {"curve": [{"bps": float(x), "return_pct": float(y)} for x, y in zip(xs, ys)], "break_even": be},
                      time.perf_counter() - t0)


def scenario_matrix(si: SuiteInput, *, presets=None, seeds: int = 2) -> TestResult:
    from stm.generator.scenarios import PRESETS

    t0 = time.perf_counter()
    presets = presets or [p for p in PRESETS]
    jobs = [si.job(market={**si.market_spec(preset=p, options={}), "seed": si.seed_base + k}, tag=(p, k))
            for p in presets for k in range(seeds)]
    res = si.run(jobs, "scenario matrix")
    rows = []
    for p in presets:
        rr = [r for r in res if r.ok and r.tag[0] == p]
        if rr:
            rows.append({"preset": p, "cagr_pct": float(np.mean([r.metrics["cagr_pct"] or 0 for r in rr])),
                         "max_dd_pct": float(np.mean([r.metrics["max_dd_pct"] for r in rr]))})
    worst = min(rows, key=lambda r: r["cagr_pct"]) if rows else None
    status = PASS if worst and worst["cagr_pct"] > -5 else WATCH if worst and worst["cagr_pct"] > -15 else FAIL
    line = f"Worst scenario {worst['preset']}: CAGR {worst['cagr_pct']:+.1f} %, max DD {worst['max_dd_pct']:.1f} %" \
        if worst else "no results"
    return TestResult("scenarios", "Scenario matrix", status, line, {"rows": rows}, time.perf_counter() - t0)


def noise_injection(si: SuiteInput, *, noise: float = 0.15, runs: int = 3) -> TestResult:
    t0 = time.perf_counter()
    base = si.base_run()
    jobs = [si.job(altered={"noise": noise, "seed": k}, tag=("noise", k)) for k in range(runs)]
    jobs.append(si.job(altered={"delay": 1}, tag=("delay", 0)))
    res = si.run(jobs, "noise injection")
    b = base.metrics.get("return_pct", 0.0)
    noisy = [r.metrics["return_pct"] for r in res if r.ok and r.tag[0] == "noise"]
    delayed = next((r.metrics["return_pct"] for r in res if r.ok and r.tag[0] == "delay"), None)
    worst = min(noisy + ([delayed] if delayed is not None else [])) if noisy else b
    drop = (b - worst) / abs(b) if b else 0.0
    status = PASS if drop < 0.3 else WATCH if drop < 0.6 else FAIL
    line = (f"Return {b:+.1f} % → {np.mean(noisy):+.1f} % with OHLC noise, "
            f"{delayed:+.1f} % with entries 1 bar late") if noisy and delayed is not None else "runs failed"
    return TestResult("noise", "Noise injection", status, line,
                      {"base": b, "noisy": noisy, "delayed": delayed, "drop": drop}, time.perf_counter() - t0)


def risk_sweep(si: SuiteInput, *, paths: int = 2000) -> TestResult:
    from stm.engine.risk import store as rstore

    t0 = time.perf_counter()
    profiles = [rstore.load(si.store, n) for n in rstore.names(si.store)]
    res = si.run([si.job(profile=p.to_dict(), keep=("trades",), tag=p.label) for p in profiles], "risk sweep")
    rows = []
    rng = np.random.default_rng(0)
    for p, r in zip(profiles, res):
        if not r.ok:
            rows.append({"profile": p.label, "error": r.error})
            continue
        tr = np.asarray(r.trade_returns, float)
        mc95 = None
        if len(tr) >= 10:
            dd = -max_drawdown(np.maximum(tr[rng.integers(0, len(tr), size=(paths, len(tr)))], -0.99)) * 100
            mc95 = float(np.percentile(dd, 95))
        rows.append({"profile": p.label, "cagr_pct": r.metrics.get("cagr_pct"), "max_dd_pct": r.metrics["max_dd_pct"],
                     "mc95_dd_pct": mc95, "calmar": r.metrics.get("calmar"), "trades": r.metrics["trades"]})
    ok = [x for x in rows if x.get("mc95_dd_pct") is not None and x["mc95_dd_pct"] <= si.mc_dd_limit
          and x.get("cagr_pct") is not None]
    if ok:
        best = max(ok, key=lambda x: x["cagr_pct"])
        status, line = PASS, f"Best within the {si.mc_dd_limit:g} % DD limit: {best['profile']} (CAGR {best['cagr_pct']:+.1f} %)"
    else:
        best, status, line = None, FAIL, f"No profile keeps the 95th-pct DD within {si.mc_dd_limit:g} %"
    return TestResult("risk_sweep", "Risk sweep", status, line, {"rows": rows, "best": best and best["profile"]},
                      time.perf_counter() - t0)
