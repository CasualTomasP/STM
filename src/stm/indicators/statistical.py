"""Statistical indicators: z-score, percent rank, rolling Hurst, rolling beta /
correlation, regression momentum (Clenow-style)."""

from __future__ import annotations

import numpy as np

from stm.indicators._core import (
    as_f, check_len, linreg, nans, rolling_std, safe_div, shift, sma, windows,
)
from stm.indicators.momentum import percent_rank

__all__ = ["zscore", "percent_rank", "hurst", "beta", "correlation",
           "regression_momentum", "log_returns"]


def log_returns(close) -> np.ndarray:
    c = as_f(close)
    return np.log(c) - np.log(shift(c))


def zscore(x, n: int = 20) -> np.ndarray:
    x = as_f(x)
    return safe_div(x - sma(x, n), rolling_std(x, n))


def hurst(close, n: int = 100, max_lag: int = 20) -> np.ndarray:
    """Rolling Hurst exponent of log price over n bars (dispersion scaling
    sd(k-bar change) ~ k^H, drift removed). 0.5 random walk, >0.5 trending."""
    n = check_len(n, minimum=16)
    lp = np.log(as_f(close))
    out = nans(len(lp))
    if len(lp) < n:
        return out
    w = windows(lp, n)                        # (m, n)
    steps = np.diff(w, axis=1)
    steps = steps - steps.mean(axis=1, keepdims=True)
    walk = np.concatenate((np.zeros((w.shape[0], 1)), np.cumsum(steps, axis=1)), axis=1)
    max_lag = max(2, min(max_lag, (n - 1) // 4))
    lags = np.unique(np.round(np.geomspace(1, max_lag, 6)).astype(int))
    logsd = np.stack([np.log(np.std(walk[:, k:] - walk[:, :-k], axis=1)) for k in lags], axis=1)
    x = np.log(lags.astype(float))
    xc = x - x.mean()
    slope = (logsd - logsd.mean(axis=1, keepdims=True)) @ xc / np.sum(xc ** 2)
    out[n - 1:] = slope
    return out


def beta(asset_close, market_close, n: int = 60) -> np.ndarray:
    """Rolling beta of the asset's log returns on the market's."""
    ra, rm = log_returns(asset_close), log_returns(market_close)
    cov = sma(ra * rm, n) - sma(ra, n) * sma(rm, n)
    var = sma(rm * rm, n) - sma(rm, n) ** 2
    return safe_div(cov, var)


def correlation(a_close, b_close, n: int = 60) -> np.ndarray:
    ra, rb = log_returns(a_close), log_returns(b_close)
    cov = sma(ra * rb, n) - sma(ra, n) * sma(rb, n)
    va = sma(ra * ra, n) - sma(ra, n) ** 2
    vb = sma(rb * rb, n) - sma(rb, n) ** 2
    with np.errstate(invalid="ignore"):
        return safe_div(cov, np.sqrt(va * vb))


def regression_momentum(close, n: int = 90, periods_per_year: float = 252.0) -> np.ndarray:
    """Clenow: annualised exponential regression slope x R^2 over n bars."""
    _, slope, r2 = linreg(np.log(as_f(close)), n)
    with np.errstate(over="ignore"):
        ann = np.exp(slope * periods_per_year) - 1.0
    return ann * r2
