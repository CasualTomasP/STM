"""Pullback and mean-reversion strategies."""

from __future__ import annotations

from stm.strategies.library._common import Simple, stop_params
from stm.strategies.params import Bool, Float, Int
from stm.strategies.signals import Close


class EmaPullback(Simple):
    id, version, family = "ema_pullback", "1.0", "pullback"
    description = "In an uptrend (fast EMA above slow EMA, close above slow), buy when price dips to the fast EMA and closes back above it."
    params = [Int("fast", 20, min=5, max=50, help="Bars in the fast EMA the price must dip to. Lower makes shallower pullbacks count; higher waits for deeper ones."),
              Int("slow", 100, min=30, max=300, help="Bars in the slow EMA that defines the uptrend (fast above slow, price above slow). Higher trades only long, established trends."),
              Int("exit_len", 10, min=2, max=60, label="Exit: close below N-bar low",
                  help="Exit when the close falls below the lowest low of this many bars. Shorter exits fast on a small break; longer gives the trade room but gives back more."), *stop_params(2.0, short=False)]
    constraints = ["fast < slow"]

    def on_bar(self, ctx):
        f, s = ctx.ema(self.fast), ctx.ema(self.slow)
        c = ctx.close[0]
        if ctx.position.is_long:
            if c < ctx.lowest(self.exit_len, src="low")[1] or f[0] < s[0]:
                return [Close(tag="trend_break")]
            return []
        if f[0] > s[0] and c > s[0] and ctx.low[0] <= f[0] < c and ctx.close[1] > f[1]:
            return self.go_long(ctx, "pullback")
        return []


class RsiTurnUp(Simple):
    id, version, family = "rsi_turnup_sma200", "1.0", "pullback"
    description = "Above the 200-bar SMA, buy when RSI turns back up through the oversold level; exit when RSI is overbought."
    params = [Int("rsi_len", 14, min=2, max=30, help="Bars in the RSI. Shorter makes RSI swing more, so more dips and more noise; longer is smoother."),
              Float("oversold", 35.0, min=5.0, max=50.0, help="Buy when RSI turns up through this level. Lower waits for deeper dips (fewer, better-priced trades); higher buys earlier."),
              Float("overbought", 70.0, min=50.0, max=95.0, help="Exit when RSI is above this level. Lower takes profit sooner; higher holds for a bigger bounce but risks a reversal."),
              Int("trend_len", 200, min=50, max=300, help="Bars in the trend SMA; buy only while price is above it. Longer restricts trades to strong long-term uptrends; shorter allows more trades."), *stop_params(2.5, short=False)]

    def on_bar(self, ctx):
        r = ctx.rsi(self.rsi_len)
        if ctx.position.is_long:
            return [Close(tag="overbought")] if r[0] > self.overbought else []
        if ctx.close[0] > ctx.sma(self.trend_len)[0] and r[1] < self.oversold <= r[0]:
            return self.go_long(ctx, "rsi_turnup")
        return []


class RsiReversion(Simple):
    id, version, family = "rsi_reversion", "1.0", "mean_reversion"
    description = "RSI Strategy: long when RSI crosses up through the lower level, short / exit when it crosses down through the upper level."
    params = [Int("rsi_len", 14, min=2, max=50, help="Bars in the RSI. Shorter swings more and signals more often with more noise; longer is smoother."),
              Float("lower", 30.0, min=5.0, max=50.0, help="Go long when RSI crosses up through this level. Lower waits for deeper oversold (fewer trades); higher enters earlier."),
              Float("upper", 70.0, min=50.0, max=95.0, help="Exit (or short) when RSI crosses down through this level. Higher holds longer for a bigger bounce; lower exits sooner."), *stop_params(3.0)]

    def on_bar(self, ctx):
        r = ctx.rsi(self.rsi_len)
        up = r[1] < self.lower <= r[0]
        dn = r[1] > self.upper >= r[0]
        return self.flip(ctx, up, dn, "rsi_up", "rsi_down")


class StochasticSlow(Simple):
    id, version, family = "stochastic_slow", "1.0", "mean_reversion"
    description = "Stochastic Slow: %K crosses above %D in the oversold zone -> long; crosses below in the overbought zone -> exit / short."
    params = [Int("k", 14, min=3, max=50, help="Bars in the stochastic range (highest high to lowest low). Shorter reacts faster with more signals; longer is smoother."),
              Int("smooth_k", 3, min=1, max=10, help="Smoothing of %K. Higher removes noise but delays crosses."),
              Int("d", 3, min=1, max=10, help="Bars in the %D signal line. Higher gives fewer, later %K/%D crosses."),
              Float("oversold", 20.0, min=5.0, max=40.0, help="A cross up only counts while %K is below this level. Lower needs deeper oversold (fewer, stronger signals)."),
              Float("overbought", 80.0, min=60.0, max=95.0, help="A cross down only counts while %K is above this level. Higher needs deeper overbought (fewer exits, held longer)."),
              *stop_params(3.0)]

    def on_bar(self, ctx):
        st = ctx.stochastic(self.k, self.smooth_k, self.d)
        up = ctx.crosses_above(st.k, st.d) and st.k[0] < self.oversold
        dn = ctx.crosses_below(st.k, st.d) and st.k[0] > self.overbought
        return self.flip(ctx, up, dn, "stoch_up", "stoch_down")


class BollingerFade(Simple):
    id, version, family = "bollinger_fade", "1.0", "mean_reversion"
    description = "Bollinger Bands: buy a close back inside after a close below the lower band; take profit at the middle band."
    params = [Int("length", 20, min=5, max=100, help="Bars in the Bollinger average and deviation. Shorter bands hug price and fire more; longer is calmer."),
              Float("k", 2.0, min=1.0, max=4.0, step=0.1, help="Band width in standard deviations. Wider needs a bigger overshoot to buy (fewer, stronger trades); narrower trades often."), *stop_params(2.5)]

    def on_bar(self, ctx):
        bb = ctx.bollinger(self.length, self.k)
        c = ctx.close[0]
        if ctx.position.is_long and c >= bb.mid[0]:
            return [Close(tag="mid_band")]
        if ctx.position.is_short and c <= bb.mid[0]:
            return [Close(tag="mid_band")]
        if ctx.close[1] < bb.lower[1] and c > bb.lower[0]:
            return self.go_long(ctx, "lower_band")
        if ctx.close[1] > bb.upper[1] and c < bb.upper[0]:
            return self.go_short(ctx, "upper_band")
        return []


class KeltnerFade(Simple):
    id, version, family = "keltner_fade", "1.0", "mean_reversion"
    description = "Keltner Channels: buy below the lower channel, exit at the EMA midline."
    params = [Int("length", 20, min=5, max=100, help="Bars in the EMA midline of the channel. Longer is slower and exits later."),
              Float("mult", 2.0, min=0.5, max=4.0, help="Channel width in ATRs. Wider needs a bigger drop to buy (fewer, deeper trades); narrower trades more often."),
              Int("atr_len", 10, min=2, max=50, help="Bars in the ATR that sets the channel width. Shorter follows volatility faster but jumps around."), *stop_params(2.5)]

    def on_bar(self, ctx):
        kc = ctx.keltner(self.length, self.mult, self.atr_len)
        c = ctx.close[0]
        if ctx.position.is_long and c >= kc.mid[0]:
            return [Close(tag="midline")]
        if ctx.position.is_short and c <= kc.mid[0]:
            return [Close(tag="midline")]
        if c < kc.lower[0]:
            return self.go_long(ctx, "below_channel")
        if c > kc.upper[0]:
            return self.go_short(ctx, "above_channel")
        return []


class Rsi2(Simple):
    id, version, family = "rsi2", "1.0", "mean_reversion"
    description = "Connors RSI-2: above the 200-bar SMA buy when RSI(2) < 10, sell when the close is above the 5-bar SMA."
    params = [Int("rsi_len", 2, min=2, max=10, help="Bars in the RSI (2 is the Connors setting). Longer smooths RSI so extremes are rarer."),
              Float("entry_level", 10.0, min=1.0, max=40.0, help="Buy when RSI is below this level. Lower is a rarer, deeper washout; higher trades more with weaker edge."),
              Int("exit_len", 5, min=2, max=30, help="Exit when the close is above the SMA of this many bars. Shorter takes small quick profits; longer holds for more but exposes to reversals."),
              Int("trend_len", 200, min=50, max=300, help="Bars in the trend SMA; buy only while price is above it. Longer limits trades to long-term uptrends; shorter allows more."),
              Bool("use_connors", False, label="Use Connors RSI (3/2/100) instead",
                  help="On: use the Connors RSI (price streak and rank mixed into RSI) for the entry instead of plain RSI; a different, usually rarer signal. Off: plain RSI."), *stop_params(3.0, short=False)]

    def on_bar(self, ctx):
        r = ctx.connors_rsi(3, 2, 100) if self.use_connors else ctx.rsi(self.rsi_len)
        c = ctx.close[0]
        if ctx.position.is_long:
            return [Close(tag="above_sma5")] if c > ctx.sma(self.exit_len)[0] else []
        if c > ctx.sma(self.trend_len)[0] and r[0] < self.entry_level:
            return self.go_long(ctx, "rsi2_oversold")
        return []


class VwapReversion(Simple):
    id, version, family = "vwap_reversion", "1.0", "mean_reversion"
    description = "Buy when price is k ATRs below the rolling VWAP, exit back at the VWAP."
    params = [Int("vwap_len", 20, min=5, max=100, label="VWAP bars",
                  help="Bars in the rolling VWAP the price reverts to. Longer is a slower anchor with bigger deviations; shorter hugs price."),
              Float("k", 1.5, min=0.5, max=4.0, help="Buy when price is this many ATRs below the VWAP. Larger needs a bigger dip (fewer, stronger trades); smaller trades often."),
              *stop_params(2.0)]

    def on_bar(self, ctx):
        vw = ctx.rolling_vwap(self.vwap_len)[0]
        a = self.atr_value(ctx)
        c = ctx.close[0]
        if not (vw == vw and a == a):
            return []
        if ctx.position.is_long and c >= vw:
            return [Close(tag="at_vwap")]
        if ctx.position.is_short and c <= vw:
            return [Close(tag="at_vwap")]
        if c < vw - self.k * a:
            return self.go_long(ctx, "below_vwap")
        if c > vw + self.k * a:
            return self.go_short(ctx, "above_vwap")
        return []


class ZscoreFade(Simple):
    id, version, family = "zscore_fade", "1.0", "mean_reversion"
    description = "Fade z-score extremes of the close vs its moving average; exit when the z-score returns to the exit level."
    params = [Int("length", 20, min=5, max=200, help="Bars for the mean and deviation of the z-score. Longer measures extremes against a slower average, so fewer signals."),
              Float("entry_z", 2.0, min=0.5, max=4.0, help="Enter when the z-score passes this many deviations from the average. Higher means fewer, more extreme entries; lower trades often."),
              Float("exit_z", 0.0, min=-1.0, max=2.0, help="Exit when the z-score comes back to this level. 0 exits at the average; above 0 exits earlier with less profit; below 0 holds past the average."), *stop_params(3.0)]
    constraints = ["exit_z < entry_z", "exit_z > -entry_z"]

    def on_bar(self, ctx):
        z = ctx.zscore(self.length)[0]
        if z != z:
            return []
        if ctx.position.is_long and z >= self.exit_z:
            return [Close(tag="z_exit")]
        if ctx.position.is_short and z <= -self.exit_z:
            return [Close(tag="z_exit")]
        if z < -self.entry_z:
            return self.go_long(ctx, "z_low")
        if z > self.entry_z:
            return self.go_short(ctx, "z_high")
        return []


class IbsReversion(Simple):
    id, version, family = "ibs_reversion", "1.0", "mean_reversion"
    description = ("IBS: buy when (C-L)/(H-L) < 0.2 (optionally RSI(21) < 45), sell when IBS > 0.8 or the close is "
                   "above the prior high. Evidence: vendor backtests (Quantified Strategies), not peer-reviewed.")
    params = [Float("entry_ibs", 0.2, min=0.0, max=0.5, help="Buy when the close is in the bottom part of the day's range (IBS below this). Lower waits for a close nearer the low: fewer, more oversold trades."),
              Float("exit_ibs", 0.8, min=0.5, max=1.0, help="Exit when the close is in the top part of the range (IBS above this). Lower takes profit sooner; higher holds for a close near the high."),
              Bool("rsi_filter", True, label="RSI(21) < 45 filter",
                   help="On: buy only when the 21-bar RSI is also below 45 (a real dip, not just a weak bar); fewer trades, better quality. Off: trade every low-IBS close."), *stop_params(3.0, short=False)]

    def on_bar(self, ctx):
        v = ctx.ibs()[0]
        if ctx.position.is_long:
            if v > self.exit_ibs or ctx.close[0] > ctx.high[1]:
                return [Close(tag="ibs_exit")]
            return []
        if v < self.entry_ibs and (not self.rsi_filter or ctx.rsi(21)[0] < 45):
            return self.go_long(ctx, "ibs_low")
        return []
