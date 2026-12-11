"""Trend indicators: moving averages, MACD, ADX/DI, Parabolic SAR, Supertrend,
Ichimoku, Aroon, linear-regression slope."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from stm.indicators._core import (
    as_f, bars_since_extreme, check_len, ema, highest, linreg, lowest, nans, rma,
    safe_div, shift, sma, wma,
)
from stm.indicators.volatility import atr, true_range

__all__ = [
    "sma", "ema", "wma", "hma", "kama", "ma", "macd", "adx", "psar", "supertrend",
    "ichimoku", "aroon", "linreg_slope",
]


def hma(x, n: int) -> np.ndarray:
    """Hull MA: WMA(2*WMA(n/2) - WMA(n), sqrt(n))."""
    n = check_len(n, minimum=2)
    half = max(1, n // 2)
    root = max(1, int(np.sqrt(n)))
    return wma(2.0 * wma(x, half) - wma(x, n), root)


def kama(x, n: int = 10, fast: int = 2, slow: int = 30) -> np.ndarray:
    """Kaufman adaptive MA (efficiency ratio over n bars)."""
    x = as_f(x)
    n = check_len(n)
    fast_sc = 2.0 / (check_len(fast) + 1.0)
    slow_sc = 2.0 / (check_len(slow) + 1.0)
    out = nans(len(x))
    if len(x) <= n:
        return out
    change = np.abs(x - shift(x, n))
    vol = np.convolve(np.abs(np.diff(x, prepend=np.nan)), np.ones(n), "full")[: len(x)]
    er = safe_div(change, vol)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
    y = x[n - 1]
    out[n - 1] = y
    for i in range(n, len(x)):
        s = sc[i]
        if s == s and x[i] == x[i]:
            y = y + s * (x[i] - y)
        out[i] = y
    return out


_MA = {"sma": sma, "ema": ema, "wma": wma, "hma": hma, "kama": kama}


def ma(x, n: int, kind: str = "ema") -> np.ndarray:
    """Moving average by name: sma, ema, wma, hma, kama."""
    try:
        return _MA[kind](x, n)
    except KeyError:
        raise ValueError(f"unknown MA type {kind!r}; use one of {', '.join(_MA)}") from None


class MACD(NamedTuple):
    macd: np.ndarray
    signal: np.ndarray
    hist: np.ndarray


def macd(close, fast: int = 12, slow: int = 26, signal: int = 9) -> MACD:
    if fast >= slow:
        raise ValueError("MACD fast must be < slow")
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return MACD(line, sig, line - sig)


class ADX(NamedTuple):
    adx: np.ndarray
    plus_di: np.ndarray
    minus_di: np.ndarray


def adx(high, low, close, n: int = 14) -> ADX:
    """Wilder's ADX with +DI / -DI."""
    h, lo = as_f(high), as_f(low)
    up = h - shift(h)
    down = shift(lo) - lo
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_dm[0] = minus_dm[0] = np.nan
    tr = true_range(high, low, close)
    tr[0] = np.nan
    atr_ = rma(tr, n)
    pdi = 100.0 * safe_div(rma(plus_dm, n), atr_)
    mdi = 100.0 * safe_div(rma(minus_dm, n), atr_)
    dx = 100.0 * safe_div(np.abs(pdi - mdi), pdi + mdi)
    return ADX(rma(dx, n), pdi, mdi)


class PSAR(NamedTuple):
    sar: np.ndarray
    trend: np.ndarray  # +1 long, -1 short


def psar(high, low, close, af_start: float = 0.02, af_step: float = 0.02, af_max: float = 0.2) -> PSAR:
    """Parabolic SAR, a 1:1 port of Pine's ta.sar reference loop. The SAR at bar t is
    the stop level for bar t. Starts on bar 1 (direction from close vs previous close)."""
    h, lo, c = as_f(high), as_f(low), as_f(close)
    m = len(h)
    sar, trend = nans(m), nans(m)
    if m < 2:
        return PSAR(sar, trend)
    below = c[1] > c[0]
    ep = h[1] if below else lo[1]
    s = lo[0] if below else h[0]
    af = af_start
    for i in range(1, m):
        first = i == 1
        s = s + af * (ep - s)
        if below:
            if s > lo[i]:
                first, below, s, ep, af = True, False, max(h[i], ep), lo[i], af_start
        elif s < h[i]:
            first, below, s, ep, af = True, True, min(lo[i], ep), h[i], af_start
        if not first:
            if below and h[i] > ep:
                ep, af = h[i], min(af + af_step, af_max)
            elif not below and lo[i] < ep:
                ep, af = lo[i], min(af + af_step, af_max)
        if below:
            s = min(s, lo[i - 1], lo[i - 2]) if i > 1 else min(s, lo[i - 1])
        else:
            s = max(s, h[i - 1], h[i - 2]) if i > 1 else max(s, h[i - 1])
        sar[i], trend[i] = s, 1.0 if below else -1.0
    return PSAR(sar, trend)


class Supertrend(NamedTuple):
    line: np.ndarray
    direction: np.ndarray  # +1 up (line below price), -1 down


def supertrend(high, low, close, n: int = 10, mult: float = 3.0) -> Supertrend:
    h, lo, c = as_f(high), as_f(low), as_f(close)
    a = atr(h, lo, c, n)
    mid = (h + lo) / 2.0
    upper_basic = mid + mult * a
    lower_basic = mid - mult * a
    m = len(c)
    line, direction = nans(m), nans(m)
    upper = lower = np.nan
    d = 1.0
    for i in range(m):
        if np.isnan(a[i]):
            continue
        if np.isnan(upper):
            upper, lower = upper_basic[i], lower_basic[i]
            d = 1.0 if c[i] >= mid[i] else -1.0
        else:
            prev_c = c[i - 1]
            upper = upper_basic[i] if (upper_basic[i] < upper or prev_c > upper) else upper
            lower = lower_basic[i] if (lower_basic[i] > lower or prev_c < lower) else lower
            if d < 0 and c[i] > upper:
                d = 1.0
            elif d > 0 and c[i] < lower:
                d = -1.0
        line[i] = lower if d > 0 else upper
        direction[i] = d
    return Supertrend(line, direction)


class Ichimoku(NamedTuple):
    tenkan: np.ndarray
    kijun: np.ndarray
    span_a: np.ndarray   # cloud value applying to bar t (computed displacement bars ago)
    span_b: np.ndarray


def ichimoku(high, low, conversion: int = 9, base: int = 26, span_b_len: int = 52,
             displacement: int = 26) -> Ichimoku:
    """Ichimoku without the Chikou span (it plots past price and is not usable
    causally). Span A/B are shifted forward by displacement - 1 (as TradingView
    plots them), so at bar t they are the cloud that the chart shows at t."""
    tenkan = (highest(high, conversion) + lowest(low, conversion)) / 2.0
    kijun = (highest(high, base) + lowest(low, base)) / 2.0
    a = (tenkan + kijun) / 2.0
    b = (highest(high, span_b_len) + lowest(low, span_b_len)) / 2.0
    return Ichimoku(tenkan, kijun, shift(a, displacement - 1), shift(b, displacement - 1))


class Aroon(NamedTuple):
    up: np.ndarray
    down: np.ndarray
    osc: np.ndarray


def aroon(high, low, n: int = 25) -> Aroon:
    up = 100.0 * (n - bars_since_extreme(high, n, "max")) / n
    down = 100.0 * (n - bars_since_extreme(low, n, "min")) / n
    return Aroon(up, down, up - down)


def linreg_slope(x, n: int) -> np.ndarray:
    """Slope per bar of the rolling OLS line over n bars."""
    return linreg(x, n)[1]
