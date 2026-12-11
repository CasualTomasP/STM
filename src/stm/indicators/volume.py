"""Volume indicators: OBV, VWAP (session / rolling), A/D line, Chaikin money flow."""

from __future__ import annotations

import numpy as np

from stm.indicators._core import as_f, rolling_sum, safe_div, shift


def obv(close, volume) -> np.ndarray:
    c, v = as_f(close), as_f(volume)
    sign = np.sign(c - shift(c))
    sign[0] = 0.0
    return np.cumsum(np.nan_to_num(sign) * v)


def vwap(high, low, close, volume, session=None) -> np.ndarray:
    """VWAP of typical price, reset at each new session id (e.g. trading date).

    session=None: anchored at the first bar (no reset)."""
    tp = (as_f(high) + as_f(low) + as_f(close)) / 3.0
    v = as_f(volume)
    pv = tp * v
    if session is None:
        return safe_div(np.cumsum(pv), np.cumsum(v))
    s = np.asarray(session)
    if s.ndim != 1 or len(s) != len(tp):
        raise ValueError("session must be aligned with the bars")
    new = np.ones(len(s), dtype=bool)
    new[1:] = s[1:] != s[:-1]
    grp = np.cumsum(new) - 1
    cpv, cv = np.cumsum(pv), np.cumsum(v)
    starts = np.flatnonzero(new)
    base_pv = np.concatenate(([0.0], cpv[starts[1:] - 1]))[grp]
    base_v = np.concatenate(([0.0], cv[starts[1:] - 1]))[grp]
    return safe_div(cpv - base_pv, cv - base_v)


def rolling_vwap(high, low, close, volume, n: int = 20) -> np.ndarray:
    tp = (as_f(high) + as_f(low) + as_f(close)) / 3.0
    v = as_f(volume)
    return safe_div(rolling_sum(tp * v, n), rolling_sum(v, n))


def _money_flow_multiplier(high, low, close) -> np.ndarray:
    h, lo, c = as_f(high), as_f(low), as_f(close)
    mfm = safe_div((c - lo) - (h - c), h - lo)
    return np.where((h - lo) == 0, 0.0, mfm)


def ad_line(high, low, close, volume) -> np.ndarray:
    """Accumulation / distribution line."""
    return np.cumsum(_money_flow_multiplier(high, low, close) * as_f(volume))


def cmf(high, low, close, volume, n: int = 20) -> np.ndarray:
    """Chaikin money flow."""
    v = as_f(volume)
    return safe_div(rolling_sum(_money_flow_multiplier(high, low, close) * v, n), rolling_sum(v, n))
