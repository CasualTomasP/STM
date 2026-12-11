"""Parameter sweep over the declared ranges, with a stability (plateau) score."""

from __future__ import annotations

import itertools
import math
import time

import numpy as np

from stm.robustness.common import FAIL, PASS, WATCH, TestResult
from stm.robustness.context import SuiteInput


def _values_for(p, rng=None, k: int = 5) -> list:
    """Grid values for one param: explicit range [lo, hi, step] or the spec's min / max."""
    from stm.strategies.params import Bool, Choice, Float, Int

    if isinstance(p, Bool):
        return [False, True]
    if isinstance(p, Choice):
        return list(p.options)
    lo, hi, step = (rng + [None])[:3] if rng else (p.min, p.max, p.step)
    if lo is None or hi is None:
        return [p.default]
    if step:
        vals = list(np.arange(lo, hi + step * 0.5, step))
        if len(vals) > k:
            idx = np.unique(np.round(np.linspace(0, len(vals) - 1, k)).astype(int))
            vals = [vals[i] for i in idx]
    else:
        vals = list(np.linspace(lo, hi, k))
    if isinstance(p, Int):
        vals = sorted({int(round(v)) for v in vals})
    elif isinstance(p, Float):
        vals = sorted({round(float(v), 6) for v in vals})
    return vals


def build_grid(cls, ranges: dict | None = None, base: dict | None = None, max_combos: int = 60,
               only: list[str] | None = None) -> tuple[list[str], list[dict]]:
    """Parameter grid (numeric params first, at most max_combos valid combinations)."""
    from stm.strategies.params import Bool, Choice, check_constraints, resolve

    ranges = ranges or {}
    base = dict(base or {})
    specs = [p for p in cls.params if (only is None or p.name in only)]
    numeric = [p for p in specs if not isinstance(p, (Bool, Choice)) or p.name in ranges]
    # explicit ranges first, then declaration order (strategies list their main params first)
    order = {p.name: i for i, p in enumerate(cls.params)}
    numeric.sort(key=lambda p: (p.name not in ranges, order[p.name]))
    numeric = numeric[:max(len(ranges), 3)] if ranges else numeric[:3]
    if not numeric:
        return [], [base]
    k = max(2, int(round(max_combos ** (1.0 / len(numeric)))))
    axes = {}
    for p in numeric:
        r = ranges.get(p.name)
        if isinstance(r, str):
            r = [float(x) for x in r.split(":")]
        axes[p.name] = _values_for(p, list(r) if r else None, k)
    names = list(axes)
    combos = []
    for vals in itertools.product(*axes.values()):
        cand = {**base, **dict(zip(names, vals))}
        try:
            full = resolve(cls.params, cand)
        except ValueError:
            continue
        if check_constraints(cls.constraints, full):
            continue
        combos.append(cand)
    if len(combos) > max_combos:
        idx = np.unique(np.round(np.linspace(0, len(combos) - 1, max_combos)).astype(int))
        combos = [combos[i] for i in idx]
    return names, combos


def run_grid(si: SuiteInput, combos: list[dict], *, market: dict | None = None, config: dict | None = None,
             label: str = "sweep") -> list[dict]:
    jobs = [si.job(params=c, tag=i, **({"market": market} if market else {}),
                   **({"config": {**si.config, **config}} if config else {})) for i, c in enumerate(combos)]
    res = si.run(jobs, label)
    out = []
    for r in res:
        row = {"params": combos[r.tag], "ok": r.ok, "error": r.error}
        row.update(r.metrics)
        out.append(row)
    return out


def stability(rows: list[dict], names: list[str], metric: str, tolerance: float = 0.2) -> tuple[float, dict | None]:
    """Share of the best point's grid neighbours whose metric is within `tolerance` of the best."""
    ok = [r for r in rows if r["ok"] and r.get(metric) is not None and math.isfinite(r[metric])]
    if not ok:
        return 0.0, None
    best = max(ok, key=lambda r: r[metric])
    axes = {n: sorted({r["params"][n] for r in ok if n in r["params"]}, key=lambda v: (str(type(v)), v))
            for n in names}

    def pos(r):
        return tuple(axes[n].index(r["params"][n]) if r["params"].get(n) in axes[n] else -9 for n in names)

    bp = pos(best)
    neigh = [r for r in ok if r is not best and max(abs(a - b) for a, b in zip(pos(r), bp)) <= 1]
    if not neigh:
        return 0.0, best
    bv = best[metric]
    thr = bv - abs(bv) * tolerance
    return float(np.mean([r[metric] >= thr for r in neigh])), best


def parameter_sweep(si: SuiteInput, *, max_combos: int = 60, metric: str = "sharpe", ranges: dict | None = None) -> TestResult:
    from stm.strategies import registry, userstore

    t0 = time.perf_counter()
    cls = registry.get_class(si.strategy.split("+")[0], si.store)
    base = si.strategy.split("@", 1)[0]
    if ranges is None and userstore.kind(si.store, base):
        ranges = userstore.params_file(si.store, base)["ranges"]
    names, combos = build_grid(cls, ranges, si.params, max_combos)
    if not names:
        return TestResult("sweep", "Parameter sweep", WATCH, "no tunable numeric parameters", {})
    rows = run_grid(si, combos)
    score, best = stability(rows, names, metric)
    if best is None:
        return TestResult("sweep", "Parameter sweep", FAIL, "all variants failed",
                          {"errors": [r["error"] for r in rows][:3]})
    status = PASS if score >= 0.6 else WATCH if score >= 0.3 else FAIL
    shape = "Plateau" if score >= 0.6 else "Narrow peak" if score < 0.3 else "Partial plateau"
    best_txt = ", ".join(f"{k}={best['params'][k]}" for k in names)
    line = f"{shape}: {score * 100:.0f} % of neighbours within 20 % of the best ({best_txt})"
    det = {"metric": metric, "names": names, "rows": rows, "stability": score, "best": best["params"],
           "variants": len(rows)}
    return TestResult("sweep", "Parameter sweep", status, line, det, time.perf_counter() - t0)
