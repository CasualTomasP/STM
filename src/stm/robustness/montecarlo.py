"""Trade Monte Carlo and the statistical tests (Probabilistic / Deflated Sharpe, t-stat)."""

from __future__ import annotations

import math
import time
from statistics import NormalDist

import numpy as np

from stm.robustness.common import FAIL, PASS, WATCH, TestResult, max_drawdown, trials
from stm.robustness.context import SuiteInput

_N = NormalDist()
EULER = 0.5772156649


def trade_mc(si: SuiteInput, *, paths: int = 5000, seed: int = 0) -> TestResult:
    """Bootstrap the trade sequence; the 95th-percentile max drawdown must stay within the limit."""
    t0 = time.perf_counter()
    base = si.base_run()
    r = np.asarray(base.trade_returns, dtype=float)
    if len(r) < 10:
        return TestResult("montecarlo", "Trade Monte Carlo", WATCH, f"only {len(r)} trades: too few to resample",
                          {"trades": len(r)})
    rng = np.random.default_rng(seed)
    draws = r[rng.integers(0, len(r), size=(paths, len(r)))]
    dd = -max_drawdown(np.maximum(draws, -0.99)) * 100.0
    p50, p95, p99 = (float(np.percentile(dd, q)) for q in (50, 95, 99))
    lim = si.mc_dd_limit
    status = PASS if p95 <= lim else WATCH if p95 <= lim * 1.5 else FAIL
    hist, edges = np.histogram(dd, bins=20)
    line = f"95th-pct max DD {p95:.1f} % (limit {lim:g} %); median {p50:.1f} %"
    return TestResult("montecarlo", "Trade Monte Carlo", status, line,
                      {"p50": p50, "p95": p95, "p99": p99, "limit": lim, "trades": len(r),
                       "hist": hist.tolist(), "edges": edges.tolist()}, time.perf_counter() - t0)


def _moments(r: np.ndarray):
    sd = r.std(ddof=1)
    sr = r.mean() / sd if sd > 0 else 0.0
    c = r - r.mean()
    skew = float(np.mean(c ** 3) / np.mean(c ** 2) ** 1.5) if sd > 0 else 0.0
    kurt = float(np.mean(c ** 4) / np.mean(c ** 2) ** 2) if sd > 0 else 3.0
    return float(sr), skew, kurt


def psr(r: np.ndarray, sr_star: float = 0.0) -> float:
    """Probabilistic Sharpe ratio (Bailey & López de Prado), per-period Sharpe."""
    n = len(r)
    if n < 10:
        return float("nan")
    sr, g3, g4 = _moments(r)
    den = math.sqrt(max(1e-12, 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr))
    return _N.cdf((sr - sr_star) * math.sqrt(n - 1) / den)


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Expected maximum per-period Sharpe of n_trials unskilled variants."""
    if n_trials <= 1 or var_sr <= 0:
        return 0.0
    return math.sqrt(var_sr) * ((1 - EULER) * _N.inv_cdf(1 - 1.0 / n_trials)
                                + EULER * _N.inv_cdf(1 - 1.0 / (n_trials * math.e)))


def statistical(si: SuiteInput, *, n_trials: int | None = None, trial_sharpes: list[float] | None = None) -> TestResult:
    t0 = time.perf_counter()
    base = si.base_run()
    ann = math.sqrt(base.days_per_year)
    r = np.asarray(base.daily_returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 60:
        return TestResult("stats", "Deflated Sharpe", WATCH, "too little history", {})
    n_trials = max(1, n_trials if n_trials is not None else trials(si.store, si.strategy)["count"])
    sr, _, _ = _moments(r)
    if trial_sharpes and len(trial_sharpes) > 2:
        per = np.asarray(trial_sharpes, dtype=float) / ann
        var_sr = float(np.var(per[np.isfinite(per)], ddof=1))
    else:
        var_sr = 1.0 / (len(r) - 1)
    sr0 = expected_max_sharpe(n_trials, var_sr)
    p = psr(r, 0.0)
    d = psr(r, sr0)
    tr = np.asarray(base.metrics.get("trade_r") or [], dtype=float)
    t_stat = float(tr.mean() / (tr.std(ddof=1) / math.sqrt(len(tr)))) if len(tr) > 2 and tr.std() > 0 else float("nan")
    status = PASS if d > 0.95 else WATCH if p > 0.95 else FAIL
    line = (f"DSR {d:.2f} after {n_trials} attempts (PSR {p:.2f}, annual Sharpe {sr * ann:.2f}"
            + (f", trade t-stat {t_stat:.1f}" if t_stat == t_stat else "") + ")")
    return TestResult("stats", "Deflated Sharpe", status, line,
                      {"psr": p, "dsr": d, "trials": n_trials, "sharpe_annual": sr * ann,
                       "sr_threshold_annual": sr0 * ann, "t_stat_trades": t_stat},
                      time.perf_counter() - t0)
