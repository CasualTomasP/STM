"""Adversarial market search: let the generator hunt for the markets that break a strategy.

Cross-entropy search over generator knobs (volatility level, bull / bear drift and
length, crash frequency, GARCH reaction, correlation, jump rates, shocks) and seeds,
minimising the strategy's Calmar (or CAGR). Every candidate must stay realistic:
the INDEX must pass the realism checks and its decade must look like a real one
(annual return -15 % .. +25 %, max drawdown better than -70 %). The worst markets
found are saved as custom presets (adv_<strategy>_<n>) and generated into db/markets,
so they can be opened on the Market screen.
"""

from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np

from stm.generator.stylized import NA
from stm.robustness.common import FAIL, PASS, WATCH, TestResult
from stm.robustness.context import SuiteInput

# knob: (low, high) in natural units
KNOBS = {
    "vol_level": (0.6, 2.0),
    "bull_drift": (-0.05, 0.30),
    "bear_drift": (-0.45, -0.02),
    "bull_len": (0.3, 2.0),
    "bear_len": (0.5, 3.0),
    "crash_weight": (0.5, 4.0),
    "garch_alpha": (0.03, 0.20),
    "corr_shift": (-0.20, 0.20),
    "jump_mult": (0.5, 4.0),
}


def _scenario(base, x: dict, name: str):
    regs = dict(base.regimes)
    v = x["vol_level"]
    for k, rs in regs.items():
        regs[k] = replace(rs, vol=max(rs.vol * v, 0.01), jump_intensity=rs.jump_intensity * x["jump_mult"])
    if "bull" in regs:
        regs["bull"] = replace(regs["bull"], drift=x["bull_drift"],
                               mean_len=max(regs["bull"].mean_len * x["bull_len"], regs["bull"].min_len))
    if "bear" in regs:
        regs["bear"] = replace(regs["bear"], drift=x["bear_drift"],
                               mean_len=max(regs["bear"].mean_len * x["bear_len"], regs["bear"].min_len))
    trans = {}
    for src, row in base.transitions.items():
        r = {d: (w * x["crash_weight"] if d == "crash" else w) for d, w in row.items()}
        trans[src] = r
    pr = base.process
    persist = pr.garch_alpha + pr.garch_beta
    a = x["garch_alpha"]
    lo, hi = pr.market_corr
    cap = math.sqrt(max(1 - pr.sector_corr[1] ** 2, 0)) - 0.02
    mc = (float(np.clip(lo + x["corr_shift"], 0.05, cap)), float(np.clip(hi + x["corr_shift"], 0.05, cap)))
    proc = replace(pr, garch_alpha=round(a, 4), garch_beta=round(max(min(persist, 0.985) - a, 0.5), 4),
                   market_corr=(min(mc), max(mc)), randomize=0.0).validate()
    return replace(base, name=name, regimes=regs, transitions=trans, process=proc,
                   description=f"Adversarial market found for a strategy (from {base.name})")


def _realistic(job_result) -> bool:
    rl = job_result.realism or {}
    idx = rl.get("index")
    if not idx:
        return False
    checks = {c["key"]: c for c in idx["checks"]}
    # N/A (< MIN_REALISM_DAYS returns) means not verified: reject
    if any(checks[k]["status"] in ("Fail", NA) for k in ("kurtosis", "autocorr", "hurst", "annual_vol")):
        return False
    st = idx["stats"]
    ar, mdd = st.get("annual_return"), st.get("max_drawdown")
    return ar is not None and -0.15 <= ar <= 0.25 and mdd is not None and mdd > -0.70


def search(si: SuiteInput, *, base_preset: str = "realistic", iterations: int = 4, population: int = 12,
           elite: int = 3, metric: str = "calmar", symbols: int | None = None, years: float | None = None,
           save_worst: int = 3, seed: int = 7) -> TestResult:
    from stm.generator import scenarios

    t0 = time.perf_counter()
    base = scenarios.get(base_preset, si.store)
    rng = np.random.default_rng(seed)
    keys = list(KNOBS)
    lo = np.array([KNOBS[k][0] for k in keys])
    hi = np.array([KNOBS[k][1] for k in keys])
    mu, sd = np.full(len(keys), 0.5), np.full(len(keys), 0.3)
    spec = si.market_spec(preset=base_preset)
    if symbols:
        spec["symbols"] = symbols
    if years:
        spec["years"] = years
    spec.pop("options", None)
    evaluated = []
    rejected = 0
    for it in range(iterations):
        z = np.clip(mu + sd * rng.standard_normal((population, len(keys))), 0.0, 1.0)
        cands = []
        for i, zi in enumerate(z):
            x = {k: round(float(v), 4) for k, v in zip(keys, lo + zi * (hi - lo))}
            mseed = int(rng.integers(1, 2 ** 31 - 1))
            scen = _scenario(base, x, f"adv_candidate_{it}_{i}")
            cands.append((zi, x, mseed, scen))
        jobs = [si.job(market={**spec, "seed": c[2]}, scenario=c[3].to_dict(), keep=("realism",), tag=k)
                for k, c in enumerate(cands)]
        res = si.run(jobs, f"adversarial search {it + 1}/{iterations}")
        scored = []
        for r in res:
            zi, x, mseed, scen = cands[r.tag]
            if not r.ok:
                continue
            if not _realistic(r):
                rejected += 1
                continue
            val = r.metrics.get(metric)
            if val is None or not math.isfinite(val):
                val = r.metrics.get("cagr_pct", 0.0) / 10.0
            scored.append((val, zi, x, mseed, scen, r.metrics))
            evaluated.append({"value": val, "knobs": x, "seed": mseed, "metrics": r.metrics, "scenario": scen})
        if len(scored) >= elite:
            scored.sort(key=lambda s: s[0])
            el = np.array([s[1] for s in scored[:elite]])
            mu = 0.7 * el.mean(axis=0) + 0.3 * mu
            sd = np.maximum(0.7 * el.std(axis=0) + 0.3 * sd, 0.05)
    if not evaluated:
        return TestResult("adversarial", "Adversarial search", WATCH,
                          f"no realistic candidate found ({rejected} rejected)", {"rejected": rejected})
    evaluated.sort(key=lambda e: e["value"])
    worst = evaluated[:save_worst]
    saved = []
    from stm.generator import MarketSpec, generate, storage
    sid = "".join(ch if ch.isalnum() else "_" for ch in si.strategy.split("@")[0].replace("+", "_"))[:30]
    for n, w in enumerate(worst, 1):
        name = f"adv_{sid}_{n}"
        scen = replace(w["scenario"], name=name)
        try:
            scenarios.save_custom(si.store, scen)
            mspec = MarketSpec(**{**spec, "preset": name, "seed": w["seed"]})
            mkt = generate(mspec, si.store)
            storage.save(si.store, mkt)
            saved.append({"preset": name, "market_id": mkt.id, "seed": w["seed"], **{k: w["metrics"].get(k) for k in
                          ("cagr_pct", "max_dd_pct", "calmar", "sharpe", "trades")}, "knobs": w["knobs"]})
        except Exception as exc:  # keep the result even if saving fails
            saved.append({"preset": name, "error": str(exc), **{k: w["metrics"].get(k) for k in ("cagr_pct", "max_dd_pct")}})
    wc = worst[0]["metrics"]
    cagr, dd = wc.get("cagr_pct") or 0.0, wc.get("max_dd_pct") or 0.0
    status = PASS if cagr > -10 and dd > -40 else WATCH if cagr > -20 and dd > -55 else FAIL
    line = (f"Worst realistic market: CAGR {cagr:+.1f} %, max DD {dd:.1f} % "
            f"({len(evaluated)} candidates, {rejected} unrealistic rejected)")
    det = {"worst": saved, "evaluated": len(evaluated), "rejected": rejected, "metric": metric,
           "distribution": [e["metrics"].get("cagr_pct") for e in evaluated]}
    return TestResult("adversarial", "Adversarial search", status, line, det, time.perf_counter() - t0)
