"""Researched candidates (portfolio / cross-sectional). Evidence noted in each description;
on generated data a strategy can only exploit structure the generator puts in."""

from __future__ import annotations

from stm.strategies.library._common import Simple, rank_once, realized, ret_over, stop_params, top_n
from stm.strategies.params import Bool, Float, Int
from stm.strategies.signals import Close


def _equal(ctx, n):
    return 100.0 / max(1, n)


class CrossSectionalMomentum(Simple):
    id, version, family = "xs_momentum", "1.0", "momentum"
    description = "Cross-sectional momentum (Jegadeesh & Titman 1993): monthly, hold the top N symbols by 12-1 return, equal weight."
    params = [Int("lookback", 252, min=60, max=504), Int("skip", 21, min=0, max=63), Int("top", 3, min=1, max=50)]

    def on_bar(self, ctx):
        if not ctx.is_new_month or ctx.bar_index < self.lookback:
            return []
        scores = rank_once(self, ctx, "xs", lambda c: ret_over(c, self.lookback, self.skip))
        keep = top_n(scores, self.top)
        return ctx.target_percent(_equal(ctx, self.top) if ctx.symbol in keep else 0.0, tag="xs_mom")


class High52Momentum(Simple):
    id, version, family = "high52_momentum", "1.0", "momentum"
    description = "52-week-high momentum (George & Hwang 2004): monthly, hold the N symbols closest to their 52-week high."
    params = [Int("window", 252, min=60, max=504), Int("top", 3, min=1, max=50)]

    def on_bar(self, ctx):
        if not ctx.is_new_month or ctx.bar_index < self.window:
            return []

        def score(c):
            hi = c.highest(self.window)[0]
            return c.close[0] / hi if hi and hi == hi else None

        keep = top_n(rank_once(self, ctx, "h52", score), self.top)
        return ctx.target_percent(_equal(ctx, self.top) if ctx.symbol in keep else 0.0, tag="near_high")


class ShortTermReversal(Simple):
    id, version, family = "short_term_reversal", "1.0", "mean_reversion"
    description = "Short-term reversal (Quantpedia): weekly, buy last week's N biggest losers, hold one week. Very cost-sensitive."
    params = [Int("lookback", 5, min=2, max=30), Int("bottom", 3, min=1, max=50)]

    def on_bar(self, ctx):
        if not ctx.is_new_week or ctx.bar_index < self.lookback + 1:
            return []
        keep = top_n(rank_once(self, ctx, "str", lambda c: ret_over(c, self.lookback)), self.bottom, reverse=False)
        return ctx.target_percent(_equal(ctx, self.bottom) if ctx.symbol in keep else 0.0, tag="reversal",
                                  tolerance=0.0)


class DualMomentum(Simple):
    id, version, family = "dual_momentum", "1.0", "momentum"
    description = ("Dual momentum (Antonacci): monthly, hold the symbol with the best 12-month return if that return "
                   "beats cash (> 0), else stay flat.")
    params = [Int("lookback", 252, min=60, max=504), Int("top", 1, min=1, max=10),
              Float("cash_return_pct", 0.0, min=-5.0, max=10.0, label="Hurdle (cash) % per lookback")]

    def on_bar(self, ctx):
        if not ctx.is_new_month or ctx.bar_index < self.lookback:
            return []
        scores = rank_once(self, ctx, "dual", lambda c: ret_over(c, self.lookback))
        keep = [s for s in top_n(scores, self.top) if scores[s] * 100.0 > self.cash_return_pct]
        return ctx.target_percent(_equal(ctx, self.top) if ctx.symbol in keep else 0.0, tag="dual_mom")


class RegressionMomentum(Simple):
    id, version, family = "regression_momentum", "1.0", "momentum"
    description = ("Clenow 'Stocks on the Move': weekly, rank by annualised exponential regression slope x R^2 over 90 "
                   "bars; only when the INDEX is above its 200-bar SMA; skip symbols below their 100-bar SMA or with a "
                   "gap > 15 %; positions sized by inverse ATR (risk parity).")
    params = [Int("reg_len", 90, min=20, max=250), Int("top", 3, min=1, max=50), Int("index_len", 200, min=50, max=300),
              Int("trend_len", 100, min=20, max=300), Float("max_gap_pct", 15.0, min=2.0, max=50.0),
              Float("risk_factor_bp", 10.0, min=1.0, max=100.0, label="Daily risk per position, bp of equity")]

    def on_bar(self, ctx):
        if not ctx.is_new_week or ctx.bar_index < max(self.reg_len, self.index_len):
            return []
        idx_ok = True
        if ctx.index is not None:
            ic = ctx.index.close
            w = ic.window(self.index_len)
            idx_ok = len(w) == self.index_len and ic[0] > w.mean()

        def score(c):
            if c.close[0] < c.sma(self.trend_len)[0]:
                return None
            w = c.close.window(self.reg_len)
            if len(w) < self.reg_len or (abs(w[1:] / w[:-1] - 1) > self.max_gap_pct / 100).any():
                return None
            return c.regression_momentum(self.reg_len)[0]

        keep = top_n(rank_once(self, ctx, "clenow", score), self.top) if idx_ok else []
        if ctx.symbol not in keep:
            return ctx.target_percent(0.0, tag="clenow") if not ctx.position.is_flat else []
        a = ctx.atr(20)[0]
        if not (a == a and a > 0):
            return []
        pct = min(100.0 / self.top, self.risk_factor_bp / 1e4 * ctx.close[0] / a * 100.0)
        return ctx.target_percent(pct, tag="clenow")


class SmaTiming10m(Simple):
    id, version, family = "sma_10m_timing", "1.0", "trend"
    description = "Faber 10-month SMA timing (2007): at each month start, long when the close is above its ~10-month SMA, else cash."
    params = [Int("length", 210, min=50, max=400, label="SMA bars (~10 months)"),
              Float("weight_pct", 0.0, min=0.0, max=100.0, label="Weight % (0 = 100 / symbols)")]

    def on_bar(self, ctx):
        if not ctx.is_new_month or ctx.bar_index < self.length:
            return []
        w = self.weight_pct or _equal(ctx, ctx.n_symbols)
        return ctx.target_percent(w if ctx.close[0] > ctx.sma(self.length)[0] else 0.0, tag="sma10m")


class VolManagedHold(Simple):
    id, version, family = "vol_managed_hold", "1.0", "momentum"
    description = ("Volatility-managed exposure (Moreira & Muir 2017; Barroso & Santa-Clara 2015): hold every symbol, "
                   "scaled monthly by target vol / realised vol (capped).")
    params = [Float("target_vol", 15.0, min=2.0, max=60.0), Int("vol_len", 21, min=5, max=126),
              Float("max_leverage", 1.0, min=0.2, max=3.0, label="Cap (x equal weight)")]

    def on_bar(self, ctx):
        if not ctx.is_new_month or ctx.bar_index < self.vol_len + 1:
            return []
        vol = realized(ctx, self.vol_len)
        if not (vol == vol and vol > 0):
            return []
        scale = min(self.max_leverage, self.target_vol / 100.0 / vol)
        return ctx.target_percent(_equal(ctx, ctx.n_symbols) * scale, tag="vol_managed")


class MomentumReversalCombo(Simple):
    id, version, family = "momentum_reversal_combo", "1.0", "momentum"
    description = ("Market-state switching (Huang): when the INDEX is below its 200-bar SMA use time-series momentum, "
                   "when above use short-term mean reversion (RSI-2).")
    params = [Int("state_len", 200, min=50, max=300), Int("mom_lookback", 126, min=20, max=300),
              Float("rsi_entry", 10.0, min=1.0, max=40.0), *stop_params(3.0, short=False)]

    def on_bar(self, ctx):
        ic = ctx.index.close if ctx.index is not None else ctx.close
        w = ic.window(self.state_len)
        if len(w) < self.state_len:
            return []
        up_market = ic[0] > w.mean()
        p = ctx.position
        c = ctx.close[0]
        if up_market:
            if p.is_long and p.tag == "mr" and c > ctx.sma(5)[0]:
                return [Close(tag="mr_exit")]
            if p.is_long and p.tag == "mom":
                return [Close(tag="state_change")]
            if p.is_flat and ctx.rsi(2)[0] < self.rsi_entry:
                return self.go_long(ctx, "mr")
            return []
        r = ret_over(ctx, self.mom_lookback)
        if p.is_long and p.tag == "mr":
            return [Close(tag="state_change")]
        if p.is_flat and r == r and r > 0:
            return self.go_long(ctx, "mom")
        if p.is_long and r == r and r < 0:
            return [Close(tag="mom_exit")]
        return []
