"""Volatility indicators: true range, ATR, Bollinger, Keltner, Donchian,
TTM Squeeze, realised volatility, Chandelier exit."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from stm.indicators._core import (
    as_f, ema, highest, linreg, lowest, rma, rolling_std, safe_div, shift, sma,
)


def true_range(high, low, close) -> np.ndarray:
    h, lo, c = as_f(high), as_f(low), as_f(close)
    pc = shift(c)
    tr = np.maximum(h - lo, np.maximum(np.abs(h - pc), np.abs(lo - pc)))
    tr[0] = h[0] - lo[0] if len(h) else np.nan
    return tr


def atr(high, low, close, n: int = 14) -> np.ndarray:
    """Average true range, Wilder smoothing."""
    return rma(true_range(high, low, close), n)


class Bollinger(NamedTuple):
    mid: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    bandwidth: np.ndarray   # (upper - lower) / mid
    percent_b: np.ndarray   # (x - lower) / (upper - lower)


def bollinger(x, n: int = 20, k: float = 2.0) -> Bollinger:
    x = as_f(x)
    mid = sma(x, n)
    sd = rolling_std(x, n)
    up, dn = mid + k * sd, mid - k * sd
    return Bollinger(mid, up, dn, safe_div(up - dn, mid), safe_div(x - dn, up - dn))


class Channel(NamedTuple):
    mid: np.ndarray
    upper: np.ndarray
    lower: np.ndarray


def keltner(high, low, close, n: int = 20, mult: float = 2.0, atr_n: int = 10) -> Channel:
    mid = ema(close, n)
    a = atr(high, low, close, atr_n)
    return Channel(mid, mid + mult * a, mid - mult * a)


def donchian(high, low, n: int = 20) -> Channel:
    up, dn = highest(high, n), lowest(low, n)
    return Channel((up + dn) / 2.0, up, dn)


class Squeeze(NamedTuple):
    on: np.ndarray        # 1.0 when Bollinger bands are inside Keltner channels
    momentum: np.ndarray  # linreg value of close minus the channel midline average


def ttm_squeeze(high, low, close, n: int = 20, bb_k: float = 2.0, kc_mult: float = 1.5) -> Squeeze:
    c = as_f(close)
    bb = bollinger(c, n, bb_k)
    kc_mid = sma(c, n)
    kc_rng = sma(true_range(high, low, close), n)
    kc_up, kc_dn = kc_mid + kc_mult * kc_rng, kc_mid - kc_mult * kc_rng
    on = np.where(np.isnan(bb.upper) | np.isnan(kc_up), np.nan,
                  ((bb.lower > kc_dn) & (bb.upper < kc_up)).astype(float))
    donch_mid = (highest(high, n) + lowest(low, n)) / 2.0
    delta = c - (donch_mid + kc_mid) / 2.0
    return Squeeze(on, linreg(delta, n)[0])


def realized_vol(close, n: int = 20, periods_per_year: float = 252.0) -> np.ndarray:
    """Annualised standard deviation of log returns over n bars."""
    c = as_f(close)
    r = np.log(c) - np.log(shift(c))
    return rolling_std(r, n, ddof=1) * np.sqrt(periods_per_year)


class Chandelier(NamedTuple):
    long_stop: np.ndarray
    short_stop: np.ndarray


def chandelier_exit(high, low, close, n: int = 22, mult: float = 3.0) -> Chandelier:
    a = atr(high, low, close, n)
    return Chandelier(highest(high, n) - mult * a, lowest(low, n) + mult * a)
