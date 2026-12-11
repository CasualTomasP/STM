"""Walk-forward optimisation and the period split (dev = P1+P2, hold-out = P3+P4)."""

from __future__ import annotations

import time

import numpy as np

from stm.robustness.common import FAIL, PASS, WATCH, TestResult
from stm.robustness.context import SuiteInput
from stm.robustness.sweep import build_grid, run_grid


def _n_bars(si: SuiteInput) -> tuple[int, int]:
    """Bars and bars per year of the development market."""
    from stm.generator import MarketSpec, storage
    from stm.generator.candles import TRADING_DAYS, session_layout

    if "market_id" in si.dev_market:
        meta = storage.load_meta(si.store, si.dev_market["market_id"])
        return int(meta["n_bars"]), int(meta["bars_per_year"])
    spec = MarketSpec(**si.dev_market)
    return spec.n_bars, TRADING_DAYS * session_layout(spec.timeframe).bars_per_day


def _ann(ret_pct: float, years: float) -> float:
    if years <= 0:
        return 0.0
    g = 1.0 + ret_pct / 100.0
    return (g ** (1.0 / years) - 1.0) * 100.0 if g > 0 else -100.0


def walk_forward(si: SuiteInput, *, train_years: float = 3.0, test_years: float = 1.0, max_combos: int = 16,
                 metric: str = "sharpe") -> TestResult:
    from stm.strategies import registry

    t0 = time.perf_counter()
    n, bpy = _n_bars(si)
    train, test = int(train_years * bpy), int(test_years * bpy)
    if n < train + test:
        return TestResult("walkforward", "Walk-forward", WATCH,
                          f"market too short ({n / bpy:.1f} y) for {train_years:g} y train + {test_years:g} y test", {})
    cls = registry.get_class(si.strategy.split("+")[0], si.store)
    names, combos = build_grid(cls, None, si.params, max_combos)
    folds = []
    start = 0
    while start + train + test <= n:
        folds.append((start, start + train, start + train + test))
        start += test
    rows = []
    for i, (a, b, c) in enumerate(folds):
        if names:
            res = run_grid(si, combos, config={"start_bar": a, "end_bar": b}, label=f"walk-forward fold {i + 1}")
            ok = [r for r in res if r["ok"] and r.get(metric) is not None]
            best = max(ok, key=lambda r: r[metric]) if ok else None
            params = best["params"] if best else si.params
            is_ret = best["return_pct"] if best else 0.0
        else:
            params = si.params
            r0 = run_grid(si, [params], config={"start_bar": a, "end_bar": b}, label="walk-forward")[0]
            is_ret = r0.get("return_pct", 0.0)
        oos = run_grid(si, [params], config={"start_bar": b, "end_bar": c}, label=f"walk-forward test {i + 1}")[0]
        rows.append({"fold": i + 1, "train": [a, b], "test": [b, c], "params": params,
                     "is_ann_pct": _ann(is_ret, train / bpy), "oos_ann_pct": _ann(oos.get("return_pct", 0.0), test / bpy),
                     "oos_dd_pct": oos.get("max_dd_pct")})
    is_mean = float(np.mean([r["is_ann_pct"] for r in rows]))
    oos_mean = float(np.mean([r["oos_ann_pct"] for r in rows]))
    eff = oos_mean / is_mean if is_mean > 0 else (1.0 if oos_mean > 0 else 0.0)
    status = PASS if eff > 0.5 and oos_mean > 0 else WATCH if eff > 0.25 or oos_mean > 0 else FAIL
    line = f"OOS / IS efficiency {eff:.2f} ({len(rows)} folds: in-sample {is_mean:+.1f} %/y, out-of-sample {oos_mean:+.1f} %/y)"
    trials = len(rows) * max(1, len(combos)) + len(rows)
    return TestResult("walkforward", "Walk-forward", status, line,
                      {"folds": rows, "efficiency": eff, "trials": trials}, time.perf_counter() - t0)


def period_split(si: SuiteInput, *, tolerance: float = 0.5) -> TestResult:
    t0 = time.perf_counter()
    n, bpy = _n_bars(si)
    q = n // 4
    if q < bpy // 2:
        return TestResult("period_split", "Period split", WATCH, "market too short for 4 periods", {})
    edges = [(i * q, (i + 1) * q if i < 3 else n) for i in range(4)]
    res = [run_grid(si, [si.params], config={"start_bar": a, "end_bar": b}, label=f"period {i + 1}")[0]
           for i, (a, b) in enumerate(edges)]
    ann = [_ann(r.get("return_pct", 0.0), (b - a) / bpy) for r, (a, b) in zip(res, edges)]
    dev, hold = float(np.mean(ann[:2])), float(np.mean(ann[2:]))
    if dev > 0:
        status = PASS if hold >= dev * tolerance else WATCH if hold > 0 else FAIL
    else:
        status = WATCH if hold > 0 else FAIL
    line = f"Hold-out {hold:+.1f} %/y vs development {dev:+.1f} %/y (P1..P4: " + ", ".join(f"{a:+.1f}" for a in ann) + ")"
    return TestResult("period_split", "Period split", status, line, {"periods": ann, "dev": dev, "holdout": hold},
                      time.perf_counter() - t0)
