"""Multiverse (many generated markets) and the null test (random-walk markets)."""

from __future__ import annotations

import math
import time

import numpy as np

from stm.robustness.common import FAIL, PASS, WATCH, TestResult, pct
from stm.robustness.context import SuiteInput


def _seeds(si: SuiteInput, n: int, offset: int = 0) -> list[int]:
    from stm.robustness.vault import locked_seeds
    locked = locked_seeds(si.store)
    out, s = [], si.seed_base + offset
    while len(out) < n:
        if s not in locked:
            out.append(s)
        s += 1
    return out


def summarize(results) -> dict:
    ok = [r for r in results if r.ok]
    keys = ("cagr_pct", "max_dd_pct", "sharpe", "calmar", "return_pct", "trades")
    pcts = {k: {"p5": pct([r.metrics.get(k) for r in ok], 5), "p50": pct([r.metrics.get(k) for r in ok], 50),
                "p95": pct([r.metrics.get(k) for r in ok], 95)} for k in keys}
    rets = [r.metrics["return_pct"] for r in ok]
    return {"markets": len(results), "ok": len(ok), "errors": [r.error for r in results if not r.ok][:3],
            "profitable_share": float(np.mean([x > 0 for x in rets])) if rets else 0.0,
            "percentiles": pcts,
            "per_market": [{"seed": r.tag, **{k: r.metrics.get(k) for k in keys}} for r in ok]}


def multiverse(si: SuiteInput, *, n: int | None = None, preset: str | None = None) -> TestResult:
    t0 = time.perf_counter()
    n = n or si.n_markets
    spec = si.market_spec(**({"preset": preset} if preset else {}))
    seeds = _seeds(si, n)
    res = si.run([si.job(market={**spec, "seed": s}, tag=s) for s in seeds], "multiverse")
    s = summarize(res)
    if not s["ok"]:
        return TestResult("multiverse", "Multiverse", FAIL, f"all runs failed: {s['errors'][:1]}", s)
    med = s["percentiles"]["cagr_pct"]["p50"] or 0.0
    share = s["profitable_share"]
    status = PASS if med > 0 and share >= 0.70 else WATCH if med > 0 or share >= 0.5 else FAIL
    line = f"Median CAGR {med:+.1f} % · {share * 100:.0f} % of {s['ok']} markets profitable"
    return TestResult("multiverse", "Multiverse", status, line, s, time.perf_counter() - t0)


def null_test(si: SuiteInput, *, n: int = 10) -> TestResult:
    """On zero-drift random walks a strategy should lose about its costs; a
    significant profit points to lookahead or a bug."""
    t0 = time.perf_counter()
    spec = si.market_spec(preset="random_walk", options={})
    seeds = _seeds(si, n, offset=500_000)
    res = si.run([si.job(market={**spec, "seed": s}, tag=s) for s in seeds], "null test")
    ok = [r for r in res if r.ok]
    if not ok:
        return TestResult("null", "Null test", FAIL, "runs failed", {"errors": [r.error for r in res][:3]})
    rets = np.array([r.metrics["return_pct"] for r in ok])
    fees = np.array([r.metrics["fees_pct"] for r in ok])
    mean = float(rets.mean())
    se = float(rets.std(ddof=1) / math.sqrt(len(rets))) if len(rets) > 1 else float("inf")
    t = mean / se if se > 0 else 0.0
    status = FAIL if t > 2.0 else WATCH if t > 1.0 else PASS
    line = (f"Mean return {mean:+.1f} % vs costs −{fees.mean():.1f} % (t = {t:+.1f})"
            + (" → suspicious profit: lookahead or bug?" if status == FAIL else ""))
    det = {"returns": rets.tolist(), "fees_pct": fees.tolist(), "mean": mean, "t": t, "n": len(rets)}
    return TestResult("null", "Null test", status, line, det, time.perf_counter() - t0)
