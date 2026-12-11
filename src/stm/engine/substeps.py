"""Steps inside a bar for the intrabar engine.

A step is one sub-bar (o, h, l, c, v) per symbol: what happened since the previous step. Sources:
  * stored sub-bars (market.subbars) or, for bars without them, the 4-point path O -> H -> L -> C (K = 4);
  * tick replay: one step per second with trades (`per_second`) or per last-price change (`fast`),
    plus a closing step; a symbol is only asked for a decision at its own steps (`active`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NS = 1_000_000_000


@dataclass
class Steps:
    K: int
    o: dict
    h: dict
    l: dict
    c: dict
    v: dict
    nxt: dict | None = None           # tick replay: price of the next trade (the MKT fill price), per symbol and step
    active: dict | None = None        # tick replay: symbol -> bool per step (None = every symbol, every step)


@dataclass
class Table:
    """Sub-bars of all bars of one symbol, flat; bar i = rows off[i]:off[i+1]."""
    off: np.ndarray
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    v: np.ndarray


def four_point(o, h, l, c, v):
    """K = 4 sub-bars per bar (arrays n x 4): O -> H -> L -> C, or O -> L -> H -> C when the open is nearer the low."""
    low_first = (o - l) < (h - o)
    e1 = np.where(low_first, l, h)
    e2 = np.where(low_first, h, l)
    ends = np.stack([o, e1, e2, c], axis=1)
    starts = np.stack([o, o, e1, e2], axis=1)
    return starts, np.maximum(starts, ends), np.minimum(starts, ends), ends, np.repeat((v / 4.0)[:, None], 4, axis=1)


def build_table(o, h, l, c, v, sub: pd.DataFrame | None, lo: int) -> tuple[Table, int]:
    """Table of the bars [lo, lo + n) from the stored sub-bars; bars without rows get the 4-point path.
    Returns (table, number of bars on the 4-point path)."""
    n = len(o)
    cnt = np.zeros(n, dtype=np.int64)
    if sub is not None and len(sub):
        b = sub["bar"].to_numpy() - lo
        m = (b >= 0) & (b < n)
        b, kk = b[m], sub["k"].to_numpy()[m]
        cnt = np.bincount(b, minlength=n)
    miss = cnt == 0
    off = np.concatenate(([0], np.cumsum(np.where(miss, 4, cnt))))
    f = [np.empty(off[-1]) for _ in range(5)]
    if (~miss).any():
        dest = off[b] + kk
        for arr, col in zip(f, ("open", "high", "low", "close", "volume")):
            arr[dest] = sub[col].to_numpy(float)[m]
    if miss.any():
        i = np.flatnonzero(miss)
        pts = four_point(o[i], h[i], l[i], c[i], v[i])
        dest = off[i][:, None] + np.arange(4)
        for arr, p in zip(f, pts):
            arr[dest] = p
    return Table(off, *f), int(miss.sum())


def table_steps(tables: dict[str, Table], t: int) -> Steps:
    first = next(iter(tables.values()))
    a, b = first.off[t], first.off[t + 1]
    return Steps(int(b - a), {s: x.o[a:b] for s, x in tables.items()}, {s: x.h[a:b] for s, x in tables.items()},
                 {s: x.l[a:b] for s, x in tables.items()}, {s: x.c[a:b] for s, x in tables.items()},
                 {s: x.v[a:b] for s, x in tables.items()})


def _events(tns, px, sz, w0: int, w1: int, open_px: float, mode: str):
    """Steps of one symbol inside the bar window [w0, w1): (time since w0, o, h, l, c, v, next price) or None."""
    i0, i1 = np.searchsorted(tns, [w0, w1], "left")
    if i1 <= i0:
        return None
    t, p, z = tns[i0:i1], px[i0:i1], sz[i0:i1]
    m = len(p)
    if mode == "fast":                       # one step per last-price change; same-price trades only add volume
        prev = np.concatenate(([open_px], p[:-1]))
        e = np.flatnonzero(p != prev)
        if not len(e):
            return None
        o, c = prev[e], p[e]
        ve = np.diff(np.concatenate(([0.0], np.cumsum(z)[e])))
        # shortcut: price changes with the same nanosecond stamp collapse into one step (the last one wins)
        return t[e] - w0, o, np.maximum(o, c), np.minimum(o, c), c, ve, np.where(e + 1 < m, p[np.minimum(e + 1, m - 1)], c)
    sec = (t - w0) // NS                     # per_second: the decision comes at the end of each second with trades
    first = np.concatenate(([0], np.flatnonzero(sec[1:] != sec[:-1]) + 1))
    last = np.concatenate((first[1:] - 1, [m - 1]))
    c = p[last]
    return ((sec[first] + 1) * NS, p[first], np.maximum.reduceat(p, first), np.minimum.reduceat(p, first), c,
            np.add.reduceat(z, first), np.where(last + 1 < m, p[np.minimum(last + 1, m - 1)], c))


def tick_steps(ticks: dict, open_px: dict, w0: int, w1: int, mode: str) -> Steps:
    """Union of every symbol's steps on one time axis, plus a closing step. `ticks`: key -> (ts ns, price, size) or None."""
    ev = {k: (None if d is None else _events(d[0], d[1], d[2], w0, w1, open_px[k], mode)) for k, d in ticks.items()}
    got = [e[0] for e in ev.values() if e is not None]
    T = np.unique(np.concatenate(got)) if got else np.empty(0, dtype=np.int64)
    K = len(T) + 1
    arange = np.arange(K)
    out = Steps(K, {}, {}, {}, {}, {}, {}, {})
    for k, e in ev.items():
        cf = np.full(K, np.nan)
        if e is not None:
            pos = np.searchsorted(T, e[0])
            cf[pos] = e[4]
        idx = np.maximum.accumulate(np.where(np.isnan(cf), -1, arange))
        c = np.where(idx >= 0, cf[np.maximum(idx, 0)], open_px[k])      # flat at the last price (the bar open before any trade)
        o, h, l, nx, v, a = c.copy(), c.copy(), c.copy(), c.copy(), np.zeros(K), np.zeros(K, dtype=bool)
        if e is not None:
            o[pos], h[pos], l[pos], v[pos], nx[pos], a[pos] = e[1], e[2], e[3], e[5], e[6], True
        a[-1] = True
        out.o[k], out.h[k], out.l[k], out.c[k], out.v[k], out.nxt[k], out.active[k] = o, h, l, c, v, nx, a
    return out
