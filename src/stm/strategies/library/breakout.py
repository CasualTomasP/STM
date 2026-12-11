"""Breakout strategies."""

from __future__ import annotations

from stm.strategies.library._common import Simple, stop_params
from stm.strategies.params import Bool, Float, Int
from stm.strategies.signals import Close, Long, Short


class DonchianBreakout(Simple):
    id, version, family = "donchian_breakout", "1.0", "breakout"
    description = "Channel BreakOut / Price Channel: long on a close above the prior N-bar high, exit below the M-bar low."
    params = [Int("entry_len", 20, min=5, max=200, label="Breakout length"),
              Int("exit_len", 10, min=2, max=100, label="Exit channel length"), *stop_params(2.5, 20)]

    def on_bar(self, ctx):
        hi = ctx.highest(self.entry_len, src="high")
        lo = ctx.lowest(self.entry_len, src="low")
        ex_lo = ctx.lowest(self.exit_len, src="low")
        ex_hi = ctx.highest(self.exit_len, src="high")
        c = ctx.close[0]
        if ctx.position.is_long and c < ex_lo[1]:
            return [Close(tag="exit_channel")]
        if ctx.position.is_short and c > ex_hi[1]:
            return [Close(tag="exit_channel")]
        if c > hi[1]:
            return self.go_long(ctx, "breakout_up")
        if c < lo[1]:
            return self.go_short(ctx, "breakout_down")
        return []


class Turtle(Simple):
    id, version, family = "turtle", "1.0", "breakout"
    description = "Turtle system 2: 55-bar breakout entry, 20-bar opposite exit, 2N (ATR) stop."
    params = [Int("entry_len", 55, min=10, max=200), Int("exit_len", 20, min=5, max=100),
              Float("n_mult", 2.0, min=0.5, max=5.0, label="Stop in N (ATR)"),
              Int("atr_n", 20, min=2, max=100, label="ATR length (N)"), *stop_params(None)]
    constraints = ["exit_len < entry_len"]

    def on_bar(self, ctx):
        n = ctx.atr(self.atr_n)[0]
        c = ctx.close[0]
        hi, lo = ctx.highest(self.entry_len, src="high"), ctx.lowest(self.entry_len, src="low")
        xl, xh = ctx.lowest(self.exit_len, src="low"), ctx.highest(self.exit_len, src="high")
        if ctx.position.is_long and c < xl[1]:
            return [Close(tag="exit_20")]
        if ctx.position.is_short and c > xh[1]:
            return [Close(tag="exit_20")]
        if n != n:
            return []
        if c > hi[1]:
            return self.go_long(ctx, "breakout_55", stop=c - self.n_mult * n)
        if c < lo[1]:
            return self.go_short(ctx, "breakout_55", stop=c + self.n_mult * n)
        return []


class VoltyExpanClose(Simple):
    id, version, family = "volty_expan_close", "1.0", "breakout"
    description = "Volty Expan Close: stop orders at close ± k × ATR(n), refreshed every bar (volatility expansion)."
    params = [Int("length", 5, min=2, max=50, label="ATR length"),
              Float("k", 0.75, min=0.1, max=3.0, step=0.05, label="ATR ×"), *stop_params(2.0)]

    def on_bar(self, ctx):
        a = ctx.atr(self.length)[0]
        if a != a:
            return []
        c = ctx.close[0]
        out = []
        if not ctx.position.is_long:
            out.append(Long(trigger=c + self.k * a, stop=c + self.k * a - self.atr_mult * self.atr_value(ctx),
                            tag="expansion_up"))
        if self.allow_short and not ctx.position.is_short:
            out.append(Short(trigger=c - self.k * a, stop=c - self.k * a + self.atr_mult * self.atr_value(ctx),
                             tag="expansion_down"))
        elif ctx.position.is_long and c < ctx.close[1] - self.k * a:
            out = [Close(tag="expansion_down")]
        return out[:1] if ctx.position.is_flat else out


class TtmSqueezeBreakout(Simple):
    id, version, family = "ttm_squeeze", "1.0", "breakout"
    description = "TTM Squeeze: when the squeeze fires (bands leave the Keltner channel) trade in the momentum direction."
    params = [Int("length", 20, min=5, max=60), Float("bb_k", 2.0, min=1.0, max=3.0),
              Float("kc_mult", 1.5, min=0.5, max=3.0), Int("hold_bars", 15, min=2, max=100, label="Max bars held"),
              *stop_params(2.0)]

    def on_bar(self, ctx):
        sq = ctx.ttm_squeeze(self.length, self.bb_k, self.kc_mult)
        if ctx.position.bars_held >= self.hold_bars and not ctx.position.is_flat:
            return [Close(tag="time_exit")]
        if ctx.position.is_long and sq.momentum[0] < sq.momentum[1] < sq.momentum[2]:
            return [Close(tag="momentum_fading")]
        fired = sq.on[1] == 1 and sq.on[0] == 0
        if fired and sq.momentum[0] > 0:
            return self.go_long(ctx, "squeeze_up")
        if fired and sq.momentum[0] < 0:
            return self.go_short(ctx, "squeeze_down")
        return []


class OpeningRangeBreakout(Simple):
    id, version, family = "opening_range_breakout", "1.0", "breakout"
    needs_intraday = True
    description = "Intraday only: trade a break of the first N bars' range; flat at the close of the session."
    params = [Int("range_bars", 6, min=1, max=60, label="Opening range bars"),
              Float("target_r", 2.0, min=0.5, max=10.0, label="Target in R"), *stop_params(None)]

    def on_bar(self, ctx):
        if ctx.is_last_bar_of_day:
            return [Close(tag="session_end")] if not ctx.position.is_flat else []
        k = ctx.bar_of_day
        if k < self.range_bars or not ctx.position.is_flat:
            return []
        hi = max(ctx.high[k - b] for b in range(self.range_bars))   # bars 0..N-1 of today
        lo = min(ctx.low[k - b] for b in range(self.range_bars))
        st = ctx.state
        day = ctx._day_key[ctx.t]
        if st.get("traded") == day:
            return []
        c = ctx.close[0]
        if c > hi:
            st["traded"] = day
            return [Long(stop=lo, target=c + self.target_r * (c - lo), tag="orb_up")]
        if self.allow_short and c < lo:
            st["traded"] = day
            return [Short(stop=hi, target=c - self.target_r * (hi - c), tag="orb_down")]
        return []
