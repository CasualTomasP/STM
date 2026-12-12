"""Shared pieces for the built-in library: ATR stops, entry helpers, cross-sectional ranking."""

from __future__ import annotations

import math

import numpy as np

from stm.strategies.base import Strategy
from stm.strategies.params import Bool, Float, Int
from stm.strategies.signals import Close, Long, Short


def stop_params(atr_mult: float | None = 2.5, atr_n: int = 14, allow_short: bool = False, short: bool = True):
    """ATR stop params + allow_short. atr_mult=None: the strategy always passes its own stop, so
    declare only allow_short (an ATR param there would change nothing). short=False: long-only strategy,
    no allow_short param (it would be inert)."""
    out = [Bool("allow_short", allow_short, label="Also trade the short side",
                  help="Also open shorts on the opposite signal. On adds profit in falling markets but shorts can lose without limit in a squeeze; off only exits longs and stays flat.")] if short else []
    if atr_mult is not None:
        out = [Float("atr_mult", atr_mult, min=0.5, max=10.0, step=0.25, label="ATR stop ×",
                     help="Stop distance in ATRs from entry. Larger gives the trade more room and fewer stop-outs, but each loss is bigger and position size shrinks."),
               Int("atr_n", atr_n, min=2, max=100, label="ATR length",
                   help="Bars in the ATR that measures typical bar range for the stop. Shorter follows volatility quickly but jumps around; longer is smoother and slower."), *out]
    return out


class Simple(Strategy):
    """Helpers for long / short strategies with an ATR stop."""

    def atr_value(self, ctx) -> float:
        return ctx.atr(self.atr_n)[0]

    def go_long(self, ctx, tag: str, stop: float | None = None, target: float | None = None, **kw):
        if ctx.position.is_long:
            return []
        if stop is None:
            a = self.atr_value(ctx)
            if not math.isfinite(a):
                return []
            stop = ctx.close[0] - self.atr_mult * a
        return [Long(stop=stop, target=target, tag=tag, **kw)]

    def go_short(self, ctx, tag: str, stop: float | None = None, target: float | None = None, **kw):
        if ctx.position.is_short or not getattr(self, "allow_short", False):
            return []
        if stop is None:
            a = self.atr_value(ctx)
            if not math.isfinite(a):
                return []
            stop = ctx.close[0] + self.atr_mult * a
        return [Short(stop=stop, target=target, tag=tag, **kw)]

    def flip(self, ctx, long_signal: bool, short_signal: bool, tag_long: str, tag_short: str):
        """Long on long_signal, short (if allowed) or exit on short_signal."""
        if long_signal and not ctx.position.is_long:
            return self.go_long(ctx, tag_long)
        if short_signal:
            if getattr(self, "allow_short", False) and not ctx.position.is_short:
                return self.go_short(ctx, tag_short)
            if ctx.position.is_long:
                return [Close(tag=tag_short)]
        return []


def rank_once(strategy, ctx, key: str, score_fn):
    """Score every symbol once per bar (shared across the per-symbol on_bar calls).
    Returns {symbol: score} for symbols with a finite score."""
    cache = strategy.__dict__.setdefault("_rank_cache", {})
    stamp = (key, ctx.t, ctx.time)  # t alone repeats once a rolling live window is full
    if cache.get("stamp") != stamp:
        scores = {}
        for c in ctx.universe:
            s = score_fn(c)
            if s is not None and math.isfinite(s):
                scores[c.symbol] = s
        cache.clear()
        cache["stamp"] = stamp
        cache["scores"] = scores
    return cache["scores"]


def top_n(scores: dict, n: int, reverse: bool = True) -> list[str]:
    return [s for s, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=reverse)[:n]]


def ret_over(ctx, lookback: int, skip: int = 0) -> float:
    """Simple return from `lookback` bars ago to `skip` bars ago."""
    a, b = ctx.close[lookback], ctx.close[skip]
    return b / a - 1.0 if a and a == a and b == b and a > 0 else math.nan


def realized(ctx, n: int = 20) -> float:
    w = ctx.close.window(n + 1)
    if len(w) < n + 1 or np.any(w <= 0):
        return math.nan
    r = np.diff(np.log(w))
    return float(np.std(r, ddof=1) * math.sqrt(ctx.periods_per_year))
