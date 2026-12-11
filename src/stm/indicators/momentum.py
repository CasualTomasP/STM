"""Momentum / oscillators: RSI, Stochastic, Stoch RSI, Williams %R, CCI, ROC,
momentum, TSI, MFI, Connors RSI, IBS."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from stm.indicators._core import (
    as_f, check_len, ema, highest, lowest, nans, rma, rolling, rolling_sum, safe_div,
    shift, sma, windows,
)


def rsi(x, n: int = 14) -> np.ndarray:
    """Wilder RSI. 100 when there are no losses in the window (also when flat), as TradingView."""
    x = as_f(x)
    d = x - shift(x)
    gain = rma(np.where(d > 0, d, np.where(np.isnan(d), np.nan, 0.0)), n)
    loss = rma(np.where(d < 0, -d, np.where(np.isnan(d), np.nan, 0.0)), n)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = 100.0 - 100.0 / (1.0 + gain / loss)
    out = np.where(loss == 0, 100.0, out)
    return np.where(np.isnan(gain) | np.isnan(loss), np.nan, out)


class Stoch(NamedTuple):
    k: np.ndarray
    d: np.ndarray


def _stoch_raw(c, h, lo, n):
    hh, ll = highest(h, n), lowest(lo, n)
    return 100.0 * safe_div(as_f(c) - ll, hh - ll)


def stochastic(high, low, close, k: int = 14, smooth_k: int = 3, d: int = 3) -> Stoch:
    """Slow stochastic: %K = SMA(raw, smooth_k), %D = SMA(%K, d)."""
    kk = sma(_stoch_raw(close, high, low, k), smooth_k)
    return Stoch(kk, sma(kk, d))


def stoch_rsi(close, rsi_n: int = 14, stoch_n: int = 14, k: int = 3, d: int = 3) -> Stoch:
    r = rsi(close, rsi_n)
    kk = sma(_stoch_raw(r, r, r, stoch_n), k)
    return Stoch(kk, sma(kk, d))


def williams_r(high, low, close, n: int = 14) -> np.ndarray:
    hh, ll = highest(high, n), lowest(low, n)
    return -100.0 * safe_div(hh - as_f(close), hh - ll)


def cci(high, low, close, n: int = 20) -> np.ndarray:
    tp = (as_f(high) + as_f(low) + as_f(close)) / 3.0
    mean = sma(tp, n)
    md = rolling(tp, n, lambda w, axis: np.mean(np.abs(w - w.mean(axis=axis, keepdims=True)), axis=axis))
    return safe_div(tp - mean, 0.015 * md)


def roc(x, n: int = 10) -> np.ndarray:
    """Rate of change in percent."""
    x = as_f(x)
    return 100.0 * (safe_div(x, shift(x, check_len(n))) - 1.0)


def momentum(x, n: int = 10) -> np.ndarray:
    x = as_f(x)
    return x - shift(x, check_len(n))


class TSI(NamedTuple):
    tsi: np.ndarray
    signal: np.ndarray


def tsi(close, long: int = 25, short: int = 13, signal: int = 13) -> TSI:
    c = as_f(close)
    m = c - shift(c)
    num = ema(ema(m, long), short)
    den = ema(ema(np.abs(m), long), short)
    t = 100.0 * safe_div(num, den)
    return TSI(t, ema(t, signal))


def mfi(high, low, close, volume, n: int = 14) -> np.ndarray:
    tp = (as_f(high) + as_f(low) + as_f(close)) / 3.0
    flow = tp * as_f(volume)
    d = tp - shift(tp)
    pos = np.where(d > 0, flow, 0.0)
    neg = np.where(d < 0, flow, 0.0)
    pos[0] = neg[0] = np.nan
    ps, ns = rolling_sum(pos, n), rolling_sum(neg, n)
    out = 100.0 - 100.0 / (1.0 + safe_div(ps, ns))
    out = np.where((ns == 0) & (ps > 0), 100.0, out)
    out = np.where((ns == 0) & (ps == 0), 50.0, out)
    return np.where(np.isnan(ps) | np.isnan(ns), np.nan, out)


def streak(x) -> np.ndarray:
    """Consecutive up (+) / down (-) closes; 0 on an unchanged close."""
    x = as_f(x)
    out = nans(len(x))
    s = 0.0
    for i in range(1, len(x)):
        if x[i] > x[i - 1]:
            s = s + 1 if s > 0 else 1
        elif x[i] < x[i - 1]:
            s = s - 1 if s < 0 else -1
        else:
            s = 0
        out[i] = s
    return out


def percent_rank(x, n: int) -> np.ndarray:
    """Share (0-100) of the previous n values that are <= the current value (as ta.percentrank)."""
    x = as_f(x)
    n = check_len(n)
    out = nans(len(x))
    if len(x) > n:
        w = windows(x, n + 1)
        cur = w[:, -1:]
        below = np.sum(w[:, :-1] <= cur, axis=1).astype(float)
        bad = np.isnan(w).any(axis=1)
        res = 100.0 * below / n
        res[bad] = np.nan
        out[n:] = res
    return out


def connors_rsi(close, rsi_n: int = 3, streak_n: int = 2, rank_n: int = 100) -> np.ndarray:
    c = as_f(close)
    return (rsi(c, rsi_n) + rsi(streak(c), streak_n) + percent_rank(roc(c, 1), rank_n)) / 3.0


def ibs(high, low, close) -> np.ndarray:
    """Internal bar strength (C - L) / (H - L); 0.5 on a zero-range bar."""
    h, lo, c = as_f(high), as_f(low), as_f(close)
    out = safe_div(c - lo, h - lo)
    return np.where((h - lo) == 0, 0.5, out)
