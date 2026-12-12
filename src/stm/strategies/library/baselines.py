"""Baseline strategies every result is compared against."""

from __future__ import annotations

import zlib

import numpy as np

from stm.strategies.base import Strategy
from stm.strategies.params import Bool, Choice, Float, Int
from stm.strategies.signals import Close, Long, Short


class BuyAndHold(Strategy):
    family = "baseline"
    id = "buy_and_hold"
    version = "1.0"
    description = "Buy every symbol on the first bar with an equal weight and hold to the end. No stop."
    params = [Float("weight_pct", 0.0, min=0.0, max=100.0,
                    label="Weight per symbol % (0 = 100 % / number of symbols)",
                    help="Share of equity bought per symbol. 0 splits equity equally across symbols; a smaller value keeps cash idle (less risk and return), a larger one levers up.")]

    def on_bar(self, ctx):
        # first bar this strategy sees while flat (bar_index 0 never occurs in a rolling live window); once per symbol
        if ctx.position.is_flat and not ctx.state.get("bought"):
            ctx.state["bought"] = True
            w = self.weight_pct or 100.0 / max(1, getattr(ctx, "n_symbols", 1))
            return [Long(size_pct=w, tag="buy_and_hold")]
        return []


class MovingAvgCross(Strategy):
    family = "trend"
    id = "ma_cross"
    version = "1.0"
    description = "MovingAvg2Line Cross: long when the fast MA crosses above the slow MA, exit (or short) on the cross back. ATR stop."
    params = [
        Int("fast", 20, min=2, max=100, label="Fast MA", help="Bars in the fast average. Lower reacts sooner but gives more false crosses."),
        Int("slow", 50, min=5, max=300, step=5, label="Slow MA", help="Bars in the slow average; must stay above fast. Higher follows only big trends, entering later with fewer trades."),
        Choice("ma_type", "ema", options=("sma", "ema", "wma", "hma", "kama"), label="MA type",
               help="Averaging method. SMA is smooth and slow; EMA, WMA and HMA react faster (earlier signals, more false ones); KAMA slows down in choppy markets."),
        Float("atr_mult", 2.0, min=0.5, max=10.0, step=0.25, label="ATR stop ×",
              help="Stop distance in ATRs from entry. Larger gives the trade more room and fewer stop-outs, but each loss is bigger."),
        Int("atr_n", 14, min=2, max=100, label="ATR length", help="Bars in the ATR for the stop. Shorter follows volatility quickly but jumps around; longer is smoother."),
        Bool("allow_short", False, label="Also trade the short side",
             help="Also short on the cross down. On adds profit in falling markets but shorts can lose without limit; off only exits the long."),
    ]
    constraints = ["fast < slow"]

    def on_bar(self, ctx):
        fast = ctx.ma(self.fast, self.ma_type)
        slow = ctx.ma(self.slow, self.ma_type)
        a = ctx.atr(self.atr_n)[0]
        c = ctx.close[0]
        if ctx.crosses_above(fast, slow) and not ctx.position.is_long:
            return [Long(stop=c - self.atr_mult * a, tag="cross_up")]
        if ctx.crosses_below(fast, slow):
            if self.allow_short and not ctx.position.is_short:
                return [Short(stop=c + self.atr_mult * a, tag="cross_down")]
            if ctx.position.is_long:
                return [Close(tag="cross_down")]
        return []


class RandomEntry(Strategy):
    family = "baseline"
    id = "random_entry"
    version = "1.0"
    description = ("Enters at random with a fixed probability per bar and exits after a fixed number of bars "
                   "(or at the ATR stop). Same seed = same entries. The 'no skill' baseline.")
    params = [
        Float("entry_prob", 0.02, min=0.0, max=1.0, label="Entry probability per bar",
              help="Chance of entering on each flat bar. Higher trades more often, so costs weigh more; lower gives fewer trades and noisier results."),
        Int("hold_bars", 20, min=1, max=1000, label="Bars held", help="Bars each random trade is held before closing. Shorter gives more trades and more cost drag; longer lets noise accumulate."),
        Float("atr_mult", 2.0, min=0.5, max=10.0, label="ATR stop ×", help="Stop distance in ATRs from entry. Tighter stops out more trades before the time exit; wider rarely triggers."),
        Int("seed", 1, min=0, max=2**31 - 1, label="Seed", help="Random seed. The same seed repeats the same entries; change it to draw a different random baseline."),
        Bool("allow_short", False, label="Random direction (long / short)",
             help="On: each entry is randomly long or short (a neutral baseline). Off: long only, so it follows the market drift."),
    ]

    def init(self, ctx):
        ctx.state["rng"] = np.random.default_rng([self.seed, zlib.crc32(ctx.symbol.encode())])

    def on_bar(self, ctx):
        rng = ctx.state["rng"]
        draw = rng.random()          # one draw per bar keeps the sequence stable
        side = rng.random()
        if not ctx.position.is_flat:
            if ctx.position.bars_held >= self.hold_bars:
                return [Close(tag="time_exit")]
            return []
        if draw < self.entry_prob:
            a = ctx.atr(14)[0]
            if not np.isfinite(a):
                return []
            c = ctx.close[0]
            if self.allow_short and side < 0.5:
                return [Short(stop=c + self.atr_mult * a, tag="random")]
            return [Long(stop=c - self.atr_mult * a, tag="random")]
        return []


class AlwaysFlat(Strategy):
    family = "baseline"
    id = "always_flat"
    version = "1.0"
    description = "Never trades. Equity stays at the starting capital."
    params = []

    def on_bar(self, ctx):
        return []
