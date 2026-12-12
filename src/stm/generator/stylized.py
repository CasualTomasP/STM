"""Realism checks (stylized facts) for a generated series.

Targets follow the Market screen design:
  Return kurtosis > 3 · Return autocorr. ~ 0 · |r| autocorr. lag 1 > 0 ·
  Hurst exponent 0.45-0.55 · Annual vol 12-45 % (single US large caps: median 29 %)
Each check gets Pass / Watch / Fail.
"""

from __future__ import annotations

import math

import numpy as np

PASS, WATCH, FAIL, NA = "Pass", "Watch", "Fail", "N/A"
MIN_REALISM_DAYS = 60     # fewer daily returns: the statistics are noise
CONFIDENT_DAYS = 250      # fewer: shown, but with a low-confidence note
HINTS = {
    "kurtosis": "Fat tails: real returns have more big moves than a bell curve (normal = 3). Below 3 the market is too calm and backtests understate tail risk.",
    "autocorr": "Does one day's return predict the next? In real markets barely (≈ 0). A large value is a built-in trend or reversal that strategies could exploit unrealistically.",
    "abs_autocorr": "Volatility clustering: big moves follow big moves. Should be positive; near 0 means calm and wild days are mixed at random, unlike real markets.",
    "hurst": "Memory of the price path: 0.5 = random walk, above 0.55 trending, below 0.45 mean-reverting. Outside the band, trend or mean-reversion strategies get an unrealistic edge.",
    "annual_vol": "Yearly size of price swings. Real large caps: 12–45 % (median 29 %). Outside it, stops, sizing and costs behave unrealistically.",
}


def log_returns(close: np.ndarray) -> np.ndarray:
    close = np.asarray(close, dtype=float)
    return np.diff(np.log(close))


def kurtosis(r: np.ndarray) -> float:
    """Pearson kurtosis (normal = 3)."""
    r = r - r.mean()
    var = np.mean(r**2)
    return float(np.mean(r**4) / var**2) if var > 0 else float("nan")


def skew(r: np.ndarray) -> float:
    r = r - r.mean()
    var = np.mean(r**2)
    return float(np.mean(r**3) / var**1.5) if var > 0 else float("nan")


def autocorr(x: np.ndarray, lag: int = 1) -> float:
    x = np.asarray(x, dtype=float)
    if len(x) <= lag + 1:
        return float("nan")
    x = x - x.mean()
    den = np.dot(x, x)
    return float(np.dot(x[:-lag], x[lag:]) / den) if den > 0 else float("nan")


def hurst(r: np.ndarray, max_lag: int = 64) -> float:
    """Hurst exponent from the scaling of k-bar return dispersion: sd(k) ~ k^H.

    Returns are demeaned first so drift does not read as persistence.
    iid returns give ~0.5; trending > 0.5; mean-reverting < 0.5.
    """
    r = np.asarray(r, dtype=float)
    r = r - r.mean()
    n = len(r)
    if n < 32:
        return float("nan")
    walk = np.concatenate(([0.0], np.cumsum(r)))
    max_lag = min(max_lag, n // 8)
    lags = np.unique(np.round(np.geomspace(1, max_lag, 12)).astype(int))
    sds = np.array([np.std(walk[k:] - walk[:-k]) for k in lags])
    ok = sds > 0
    if ok.sum() < 3:
        return float("nan")
    slope = np.polyfit(np.log(lags[ok]), np.log(sds[ok]), 1)[0]
    return float(slope)


def max_drawdown(close: np.ndarray) -> float:
    close = np.asarray(close, dtype=float)
    peak = np.maximum.accumulate(close)
    return float((close / peak - 1.0).min())


def _status(value: float, pass_ok: bool, watch_ok: bool) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return FAIL
    return PASS if pass_ok else WATCH if watch_ok else FAIL


def realism_checks(close: np.ndarray, bars_per_year: float) -> dict:
    """Stats + the five Market-screen checks for one series of DAILY closes."""
    r = log_returns(close)
    kurt = kurtosis(r)
    ac = autocorr(r, 1)
    abs_ac = autocorr(np.abs(r), 1)
    h = hurst(r)
    ann_vol = float(np.std(r) * math.sqrt(bars_per_year))
    years = len(r) / bars_per_year
    total = float(close[-1] / close[0])
    ann_ret = total ** (1.0 / years) - 1.0 if years > 0 and total > 0 else float("nan")

    checks = [
        {"name": "Return kurtosis", "key": "kurtosis", "value": kurt, "target": "> 3",
         "status": _status(kurt, kurt > 3, kurt > 2.5)},
        {"name": "Return autocorr.", "key": "autocorr", "value": ac, "target": "≈ 0",
         "status": _status(ac, abs(ac) < 0.05, abs(ac) < 0.1)},
        {"name": "|r| autocorr. lag 1", "key": "abs_autocorr", "value": abs_ac, "target": "> 0",
         "status": _status(abs_ac, abs_ac > 0.05, abs_ac > 0)},
        {"name": "Hurst exponent", "key": "hurst", "value": h, "target": "0.45–0.55",
         "status": _status(h, 0.45 <= h <= 0.55, 0.40 <= h <= 0.60)},
        {"name": "Annual vol", "key": "annual_vol", "value": ann_vol, "target": "12–45 %",
         "status": _status(ann_vol, 0.12 <= ann_vol <= 0.45, 0.08 <= ann_vol <= 0.65)},
    ]
    n = len(r)
    for c in checks:
        c["hint"] = HINTS[c["key"]]
        if n < MIN_REALISM_DAYS:
            c.update(status=NA, value=None, note=f"Needs {MIN_REALISM_DAYS}+ trading days of data (has {n}).")
        elif n < CONFIDENT_DAYS:
            c["note"] = "Low confidence: less than a year of data."
    return {
        "stats": {
            "kurtosis": kurt,
            "skew": skew(r),
            "autocorr": ac,
            "abs_autocorr": abs_ac,
            "hurst": h,
            "annual_vol": ann_vol,
            "annual_return": ann_ret,
            "max_drawdown": max_drawdown(close),
            "bars": int(len(close)),
        },
        "checks": checks,
    }
