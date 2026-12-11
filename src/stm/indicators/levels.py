"""Price levels: highest / lowest, pivot points, Fibonacci retracements,
confirmed pivot highs / lows and ATR zig-zag swing points."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from stm.indicators._core import as_f, check_len, highest, lowest, nans, shift
from stm.indicators.volatility import atr

__all__ = ["highest", "lowest", "pivots", "fibonacci", "pivot_high", "pivot_low", "swings"]


class Pivots(NamedTuple):
    p: np.ndarray
    r1: np.ndarray
    r2: np.ndarray
    r3: np.ndarray
    s1: np.ndarray
    s2: np.ndarray
    s3: np.ndarray


def _prev_period_hlc(high, low, close, session):
    """High / low / close of the previous bar (session=None) or previous session."""
    h, lo, c = as_f(high), as_f(low), as_f(close)
    if session is None:
        return shift(h), shift(lo), shift(c)
    s = np.asarray(session)
    if s.ndim != 1 or len(s) != len(h):
        raise ValueError("session must be aligned with the bars")
    new = np.ones(len(s), dtype=bool)
    new[1:] = s[1:] != s[:-1]
    grp = np.cumsum(new) - 1
    n_grp = grp[-1] + 1 if len(grp) else 0
    gh = np.full(n_grp, -np.inf)
    gl = np.full(n_grp, np.inf)
    np.maximum.at(gh, grp, h)
    np.minimum.at(gl, grp, lo)
    ends = np.concatenate((np.flatnonzero(new)[1:] - 1, [len(s) - 1]))
    gc = c[ends]
    ph = np.concatenate(([np.nan], gh[:-1]))[grp]
    pl = np.concatenate(([np.nan], gl[:-1]))[grp]
    pc = np.concatenate(([np.nan], gc[:-1]))[grp]
    return ph, pl, pc


def pivots(high, low, close, kind: str = "classic", session=None) -> Pivots:
    """Floor-trader pivots from the previous bar / session: classic, fibonacci, camarilla."""
    ph, pl, pc = _prev_period_hlc(high, low, close, session)
    p = (ph + pl + pc) / 3.0
    rng = ph - pl
    if kind == "classic":
        r1, s1 = 2 * p - pl, 2 * p - ph
        r2, s2 = p + rng, p - rng
        r3, s3 = ph + 2 * (p - pl), pl - 2 * (ph - p)
    elif kind == "fibonacci":
        r1, s1 = p + 0.382 * rng, p - 0.382 * rng
        r2, s2 = p + 0.618 * rng, p - 0.618 * rng
        r3, s3 = p + rng, p - rng
    elif kind == "camarilla":
        r1, s1 = pc + rng * 1.1 / 12, pc - rng * 1.1 / 12
        r2, s2 = pc + rng * 1.1 / 6, pc - rng * 1.1 / 6
        r3, s3 = pc + rng * 1.1 / 4, pc - rng * 1.1 / 4
    else:
        raise ValueError("pivot kind must be classic, fibonacci or camarilla")
    return Pivots(p, r1, r2, r3, s1, s2, s3)


FIB_RATIOS = (0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0)


def fibonacci(high, low, n: int = 100) -> dict[float, np.ndarray]:
    """Retracement levels of the n-bar range, measured down from the high:
    level(r) = highest - r * (highest - lowest)."""
    hh, ll = highest(high, n), lowest(low, n)
    return {r: hh - r * (hh - ll) for r in FIB_RATIOS}


def pivot_high(high, left: int = 5, right: int = 5) -> np.ndarray:
    """Confirmed pivot high: at bar t, the value of bar t-right if it was the
    strict maximum of [t-right-left, t]. Known only `right` bars later (causal)."""
    h = as_f(high)
    return _pivot(h, check_len(left), check_len(right), np.greater)


def pivot_low(low, left: int = 5, right: int = 5) -> np.ndarray:
    lo = as_f(low)
    return _pivot(lo, check_len(left), check_len(right), np.less)


def _pivot(x, left, right, cmp):
    out = nans(len(x))
    span = left + right + 1
    for t in range(span - 1, len(x)):
        c = t - right
        v = x[c]
        if v != v:
            continue
        others = np.concatenate((x[c - left:c], x[c + 1:t + 1]))
        if np.all(cmp(v, others)):
            out[t] = v
    return out


class Swings(NamedTuple):
    swing_high: np.ndarray   # last confirmed swing high as known at bar t
    swing_low: np.ndarray    # last confirmed swing low as known at bar t
    direction: np.ndarray    # +1 leg up in progress, -1 leg down


def swings(high, low, close, atr_mult: float = 2.0, atr_n: int = 14) -> Swings:
    """ATR zig-zag. A high is confirmed once price falls atr_mult * ATR below
    it (and vice versa), so swing values are known only after confirmation."""
    h, lo = as_f(high), as_f(low)
    a = atr(high, low, close, atr_n)
    m = len(h)
    sh, sl, dr = nans(m), nans(m), nans(m)
    last_h = last_l = np.nan
    direction = 0
    ext_h, ext_l = -np.inf, np.inf
    for i in range(m):
        if np.isnan(a[i]):
            continue
        thr = atr_mult * a[i]
        if direction == 0:
            ext_h, ext_l = max(ext_h, h[i]), min(ext_l, lo[i])
            if h[i] - ext_l >= thr:
                direction, last_l, ext_h = 1, ext_l, h[i]
            elif ext_h - lo[i] >= thr:
                direction, last_h, ext_l = -1, ext_h, lo[i]
        elif direction > 0:
            if h[i] > ext_h:
                ext_h = h[i]
            elif ext_h - lo[i] >= thr:
                direction, last_h, ext_l = -1, ext_h, lo[i]
        else:
            if lo[i] < ext_l:
                ext_l = lo[i]
            elif h[i] - ext_l >= thr:
                direction, last_l, ext_h = 1, ext_l, h[i]
        sh[i], sl[i] = last_h, last_l
        dr[i] = float(direction) if direction else np.nan
    return Swings(sh, sl, dr)
