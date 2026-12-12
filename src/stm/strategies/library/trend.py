"""Trend following (TradingView-inspired)."""

from __future__ import annotations

from stm.strategies.library._common import Simple, stop_params
from stm.strategies.params import Bool, Choice, Float, Int
from stm.strategies.signals import Close, UpdateStop

MA_TYPES = ("sma", "ema", "wma", "hma", "kama")


class PriceMaCross(Simple):
    id, version, family = "price_ma_cross", "1.0", "trend"
    description = "MovingAvg Cross: long when the close crosses above its moving average, exit / short on the cross down."
    params = [Int("length", 50, min=5, max=300, label="MA length",
                  help="Bars in the moving average the close is compared with. Shorter follows price closely with more crosses and whipsaws; longer trades less and later."),
              Choice("ma_type", "sma", options=MA_TYPES, label="MA type",
                     help="Averaging method. SMA is smooth and slow; EMA, WMA and HMA react faster to recent prices (earlier signals, more false ones); KAMA slows down in choppy markets."),
              Int("confirm", 1, min=1, max=10, label="Bars above / below to confirm",
                  help="Closes in a row on the new side of the average before a cross counts. Higher filters false crosses but enters later."),
              *stop_params(3.0)]

    def on_bar(self, ctx):
        m = ctx.ma(self.length, self.ma_type)
        above = all(ctx.close[i] > m[i] for i in range(self.confirm))
        below = all(ctx.close[i] < m[i] for i in range(self.confirm))
        was_above, was_below = ctx.close[self.confirm] > m[self.confirm], ctx.close[self.confirm] < m[self.confirm]
        return self.flip(ctx, above and not was_above, below and not was_below, "cross_up", "cross_down")


class MacdCross(Simple):
    id, version, family = "macd_cross", "1.0", "trend"
    description = "MACD: long when MACD crosses above its signal line (optionally only below zero), exit on the cross down."
    params = [Int("fast", 12, min=2, max=50, help="Bars in the fast EMA of MACD. Lower reacts sooner with more false crosses."),
              Int("slow", 26, min=5, max=100, help="Bars in the slow EMA of MACD. Must stay above fast; higher makes MACD slower and smoother."),
              Int("signal", 9, min=2, max=50, help="Bars in the signal-line average of MACD. Lower gives earlier crosses and more noise; higher fewer, later ones."),
              Bool("zero_filter", False, label="Long crosses only below zero",
                  help="On: take a long only when MACD crosses up while still below zero (a dip in a recovery); fewer trades, misses strong trends. Off: take every cross up."), *stop_params(2.5)]
    constraints = ["fast < slow"]

    def on_bar(self, ctx):
        m = ctx.macd(self.fast, self.slow, self.signal)
        up = ctx.crosses_above(m.macd, m.signal) and (not self.zero_filter or m.macd[0] < 0)
        dn = ctx.crosses_below(m.macd, m.signal) and (not self.zero_filter or m.macd[0] > 0)
        return self.flip(ctx, up, dn, "macd_up", "macd_down")


class SupertrendTrend(Simple):
    id, version, family = "supertrend", "1.0", "trend"
    description = "Supertrend: follow the direction flips; the Supertrend line is the trailing stop."
    params = [Int("length", 10, min=3, max=50, label="ATR length",
                  help="Bars in the ATR that sizes the Supertrend bands. Shorter flips sooner with more whipsaws; longer is steadier."),
              Float("mult", 3.0, min=1.0, max=6.0, step=0.25, label="Band ×",
                    help="Band width in ATRs around the price. Wider flips less often and gives trades room; narrower reverses sooner but whipsaws more."), *stop_params(None)]

    def on_bar(self, ctx):
        st = ctx.supertrend(self.length, self.mult)
        d0, d1 = st.direction[0], st.direction[1]
        if not (d0 == d0 and d1 == d1):
            return []
        if d0 > 0 and d1 < 0:
            return self.go_long(ctx, "st_up", stop=st.line[0])
        if d0 < 0 and d1 > 0:
            if self.allow_short:
                return self.go_short(ctx, "st_down", stop=st.line[0])
            return [Close(tag="st_down")] if ctx.position.is_long else []
        if not ctx.position.is_flat and st.line[0] == st.line[0]:
            return [UpdateStop(stop=st.line[0], tag="st_trail")]
        return []


class PsarTrend(Simple):
    id, version, family = "psar", "1.0", "trend"
    description = "Parabolic SAR: enter on a SAR flip, the SAR is the trailing stop."
    params = [Float("af_start", 0.02, min=0.005, max=0.1, help="Starting acceleration of the Parabolic SAR. Higher makes the stop catch up with price at once: tighter, more flips."),
              Float("af_step", 0.02, min=0.005, max=0.1, help="How much the acceleration grows with each new extreme. Higher tightens the stop faster in a trend, cutting profit short."),
              Float("af_max", 0.2, min=0.05, max=0.5, help="Cap on the acceleration. Lower keeps the stop loose in long trends; higher lets it hug price."), *stop_params(3.0)]
    constraints = ["af_start <= af_max"]

    def on_bar(self, ctx):
        ps = ctx.psar(self.af_start, self.af_step, self.af_max)
        t0, t1 = ps.trend[0], ps.trend[1]
        if not (t0 == t0 and t1 == t1):
            return []
        if t0 > 0 > t1:
            return self.go_long(ctx, "sar_up")
        if t0 < 0 < t1:
            return self.flip(ctx, False, True, "sar_up", "sar_down")
        if not ctx.position.is_flat:
            return [UpdateStop(stop=ps.sar[0], tag="sar_trail")]
        return []


class IchimokuCloud(Simple):
    id, version, family = "ichimoku_cloud", "1.0", "trend"
    description = "Ichimoku: long when price is above the cloud and Tenkan crosses above Kijun; exit below the Kijun."
    params = [Int("conversion", 9, min=3, max=30, help="Bars in the Tenkan (fast) line. Lower gives earlier crosses with Kijun but more noise."),
              Int("base", 26, min=10, max=60, help="Bars in the Kijun (base) line, also the exit line. Higher exits later and holds trends longer."),
              Int("span_b_len", 52, min=20, max=120, help="Bars for the far edge of the cloud. Higher makes a thicker, slower cloud that blocks more entries."),
              Int("displacement", 26, min=5, max=60, help="How many bars the cloud is shifted ahead. Higher makes the cloud lag behind price more."), *stop_params(3.0)]
    constraints = ["conversion < base", "base < span_b_len"]

    def on_bar(self, ctx):
        ich = ctx.ichimoku(self.conversion, self.base, self.span_b_len, self.displacement)
        c = ctx.close[0]
        top = max(ich.span_a[0], ich.span_b[0])
        bot = min(ich.span_a[0], ich.span_b[0])
        if not (top == top and bot == bot):
            return []
        if ctx.position.is_long and c < ich.kijun[0]:
            return [Close(tag="below_kijun")]
        if ctx.position.is_short and c > ich.kijun[0]:
            return [Close(tag="above_kijun")]
        if c > top and ctx.crosses_above(ich.tenkan, ich.kijun):
            return self.go_long(ctx, "cloud_long")
        if c < bot and ctx.crosses_below(ich.tenkan, ich.kijun):
            return self.go_short(ctx, "cloud_short")
        return []


class ChandelierTrend(Simple):
    id, version, family = "chandelier_trend", "1.0", "trend"
    description = "Enter on a close above the EMA in an uptrend; exit through a ratcheting Chandelier stop."
    params = [Int("ema_len", 50, min=10, max=200, label="Trend EMA",
                  help="Bars in the EMA that defines the trend; entry needs price crossing above a rising EMA. Longer trades only big trends, shorter enters more often."),
              Int("ch_len", 22, min=5, max=60, label="Chandelier length",
                  help="Lookback for the highest high used by the trailing Chandelier stop. Longer keeps the stop far below recent highs; shorter locks profit sooner."),
              Float("ch_mult", 3.0, min=1.0, max=6.0, step=0.25, label="Chandelier ×",
                    help="ATRs between the recent high and the trailing stop. Larger lets winners run but gives back more; smaller exits on small pullbacks."), *stop_params(3.0, 22)]

    def on_bar(self, ctx):
        e = ctx.ema(self.ema_len)
        ch = ctx.chandelier_exit(self.ch_len, self.ch_mult)
        if ctx.position.is_long:
            lvl = ch.long_stop[0]
            return [UpdateStop(stop=lvl, tag="chandelier")] if lvl == lvl else []
        if ctx.position.is_short:
            lvl = ch.short_stop[0]
            return [UpdateStop(stop=lvl, tag="chandelier")] if lvl == lvl else []
        if ctx.crosses_above(ctx.close, e) and e[0] > e[5]:
            return self.go_long(ctx, "trend_up", stop=ch.long_stop[0] if ch.long_stop[0] < ctx.close[0] else None)
        if ctx.crosses_below(ctx.close, e) and e[0] < e[5]:
            return self.go_short(ctx, "trend_down",
                                 stop=ch.short_stop[0] if ch.short_stop[0] > ctx.close[0] else None)
        return []
