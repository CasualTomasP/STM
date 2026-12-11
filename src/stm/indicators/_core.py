"""Shared numeric helpers for indicators.

Conventions for every indicator:
- inputs are 1-D array-likes aligned by bar; outputs are float arrays of the
  same length (or NamedTuples of them);
- strictly causal: the value at bar t uses only bars <= t;
- NaN during warmup (and wherever an input window contains NaN).
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def as_f(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 1:
        raise ValueError("indicator inputs must be 1-D")
    return a


def check_len(n: int, name: str = "length", minimum: int = 1) -> int:
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(n)


def nans(n: int) -> np.ndarray:
    return np.full(n, np.nan)


def windows(x: np.ndarray, n: int) -> np.ndarray:
    """Read-only view (len-n+1, n) of trailing windows."""
    return sliding_window_view(x, n)


def rolling(x, n: int, func) -> np.ndarray:
    """Apply a reducer func(windows, axis=1) over trailing windows; NaN warmup."""
    x = as_f(x)
    n = check_len(n)
    out = nans(len(x))
    if len(x) >= n:
        out[n - 1:] = func(windows(x, n), axis=1)
    return out


def rolling_sum(x, n: int) -> np.ndarray:
    return rolling(x, n, np.sum)


def sma(x, n: int) -> np.ndarray:
    return rolling(x, n, np.mean)


def rolling_std(x, n: int, ddof: int = 0) -> np.ndarray:
    return rolling(x, n, lambda w, axis: np.std(w, axis=axis, ddof=ddof))


def highest(x, n: int) -> np.ndarray:
    return rolling(x, n, np.max)


def lowest(x, n: int) -> np.ndarray:
    return rolling(x, n, np.min)


def shift(x, k: int = 1) -> np.ndarray:
    """Value k bars ago (k >= 0)."""
    x = as_f(x)
    if k < 0:
        raise ValueError("shift must be >= 0 (no lookahead)")
    out = nans(len(x))
    if k == 0:
        return x.copy()
    if k < len(x):
        out[k:] = x[:-k]
    return out


def diff(x, k: int = 1) -> np.ndarray:
    x = as_f(x)
    return x - shift(x, k)


def _first_valid_run(x: np.ndarray, n: int) -> int:
    """Index where the first run of n consecutive non-NaN values starts, or -1."""
    valid = ~np.isnan(x)
    run = 0
    for i, v in enumerate(valid):
        run = run + 1 if v else 0
        if run == n:
            return i - n + 1
    return -1


def recursive_smooth(x, n: int, alpha: float) -> np.ndarray:
    """y_t = y_{t-1} + alpha * (x_t - y_{t-1}), seeded with the SMA of the first
    n valid values (TradingView convention). NaN after the seed holds the value."""
    x = as_f(x)
    n = check_len(n)
    out = nans(len(x))
    start = _first_valid_run(x, n)
    if start < 0:
        return out
    seed_i = start + n - 1
    y = float(np.mean(x[start:seed_i + 1]))
    out[seed_i] = y
    for i in range(seed_i + 1, len(x)):
        v = x[i]
        if v == v:  # not NaN
            y += alpha * (v - y)
        out[i] = y
    return out


def ema(x, n: int) -> np.ndarray:
    return recursive_smooth(x, n, 2.0 / (n + 1.0))


def rma(x, n: int) -> np.ndarray:
    """Wilder's moving average (alpha = 1/n), used by RSI, ATR, ADX."""
    return recursive_smooth(x, n, 1.0 / n)


def wma(x, n: int) -> np.ndarray:
    n = check_len(n)
    w = np.arange(1, n + 1, dtype=float)
    w /= w.sum()
    return rolling(x, n, lambda win, axis: win @ w)


def linreg(x, n: int):
    """Rolling OLS of x on bar index over n bars.

    Returns (value_at_last_bar, slope_per_bar, r2)."""
    x = as_f(x)
    n = check_len(n, minimum=2)
    value, slope, r2 = nans(len(x)), nans(len(x)), nans(len(x))
    if len(x) < n:
        return value, slope, r2
    w = windows(x, n)
    t = np.arange(n, dtype=float)
    t_mean = t.mean()
    t_c = t - t_mean
    sxx = np.sum(t_c ** 2)
    y_mean = w.mean(axis=1)
    b = (w @ t_c) / sxx
    a = y_mean - b * t_mean
    resid = w - (a[:, None] + b[:, None] * t[None, :])
    ss_res = np.sum(resid ** 2, axis=1)
    ss_tot = np.sum((w - y_mean[:, None]) ** 2, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rr = np.where(ss_tot > 0, 1.0 - ss_res / ss_tot, np.nan)
    value[n - 1:] = a + b * (n - 1)
    slope[n - 1:] = b
    r2[n - 1:] = rr
    return value, slope, r2


def bars_since_extreme(x, n: int, kind: str) -> np.ndarray:
    """Bars since the highest ('max') / lowest ('min') value in the last n+1 bars."""
    x = as_f(x)
    n = check_len(n)
    out = nans(len(x))
    if len(x) >= n + 1:
        w = windows(x, n + 1)
        # last occurrence of the extreme -> reverse, argmax/argmin gives distance
        rev = w[:, ::-1]
        idx = np.argmax(rev, axis=1) if kind == "max" else np.argmin(rev, axis=1)
        bad = np.isnan(w).any(axis=1)
        res = idx.astype(float)
        res[bad] = np.nan
        out[n:] = res
    return out


def safe_div(a, b) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b != 0, a / b, np.nan)
