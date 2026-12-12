"""Momentum, price action and accumulation."""

from __future__ import annotations

import math

from stm.strategies.library._common import Simple, realized, ret_over, stop_params
from stm.strategies.params import Bool, Float, Int
from stm.strategies.signals import Add, Close, Long, Short, UpdateStop


class MomentumCross(Simple):
    id, version, family = "momentum", "1.0", "momentum"
    description = "Momentum Strategy: long when n-bar momentum crosses above zero, exit / short when it crosses below zero."
    params = [Int("length", 12, min=2, max=100,
                  help="Bars over which momentum (price change) is measured. Shorter flips sign more often with more trades and whipsaws; longer follows slower trends."),
              *stop_params(3.0)]

    def on_bar(self, ctx):
        m = ctx.momentum(self.length)
        up = m[0] > 0 >= m[1]
        dn = m[0] < 0 <= m[1]
        return self.flip(ctx, up, dn, "mom_up", "mom_down")


class Tsmom(Simple):
    id, version, family = "tsmom_12_1", "1.0", "momentum"
    description = ("Time-series momentum 12-1 (Moskowitz, Ooi & Pedersen 2012): monthly, long if the 12-month return "
                   "skipping the last month is positive, else flat (or short). Equal weight per symbol.")
    params = [Int("lookback", 252, min=60, max=504, label="Lookback bars",
                  help="Bars of past return used to judge the trend (252 is about a year). Longer follows slow, durable trends; shorter reacts sooner but is noisier."),
              Int("skip", 21, min=0, max=63, help="Most recent bars left out of the return, to avoid the short-term reversal after a big month. 0 uses everything; higher ignores more recent moves."),
              Float("weight_pct", 0.0, min=0.0, max=100.0, label="Weight % (0 = 100 / symbols)",
                    help="Share of equity held per symbol when the trend is up. 0 splits equity equally across symbols; a fixed value leaves cash idle or levers up."),
              Bool("allow_short", False, label="Short when momentum is negative",
                   help="On: go short when the past return is negative (profits in downtrends, but losses are unlimited and shorts cost to hold). Off: just go flat.")]

    def on_bar(self, ctx):
        if not ctx.is_new_month or ctx.bar_index < self.lookback:
            return []
        r = ret_over(ctx, self.lookback, self.skip)
        if r != r:
            return []
        w = self.weight_pct or 100.0 / max(1, ctx.n_symbols)
        target = w if r > 0 else (-w if self.allow_short else 0.0)
        return ctx.target_percent(target, tag="tsmom")


class ScaledTsmom(Simple):
    id, version, family = "scaled_tsmom", "1.0", "momentum"
    description = ("Scaled TSMOM (Garg, Goulding, Harvey, Mazzoleni): position proportional to trend strength / "
                   "volatility instead of all-in; less whipsaw at turning points. Monthly.")
    params = [Int("lookback", 252, min=60, max=504, help="Bars of past return used to judge trend strength (252 is about a year). Longer follows slower trends; shorter reacts sooner but is noisier."),
              Int("skip", 21, min=0, max=63, help="Most recent bars left out of the return. 0 uses everything; higher ignores recent moves to avoid short-term reversals."),
              Float("target_vol", 15.0, min=2.0, max=60.0, label="Target vol % (annual)",
                    help="Annual volatility the position aims for. Higher takes bigger positions (more profit and drawdown); lower sizes down, especially in wild markets."),
              Float("full_signal", 1.0, min=0.2, max=3.0, label="Return / vol giving a full position",
                    help="Trend strength (return per unit of volatility) needed for a full position. Lower reaches full size on weak trends; higher keeps positions small until the trend is clear."),
              Bool("allow_short", False, help="On: take short positions when the trend is negative (profits in downtrends, shorts can lose without limit). Off: stay flat when the trend is down.")]

    def on_bar(self, ctx):
        if not ctx.is_new_month or ctx.bar_index < self.lookback:
            return []
        r = ret_over(ctx, self.lookback, self.skip)
        vol = realized(ctx, 60)
        if not (r == r and vol == vol and vol > 0):
            return []
        strength = max(-1.0, min(1.0, (r / (vol * math.sqrt(self.lookback / ctx.periods_per_year))) / self.full_signal))
        if strength < 0 and not self.allow_short:
            strength = 0.0
        w = 100.0 / max(1, ctx.n_symbols) * min(2.0, self.target_vol / 100.0 / vol)
        return ctx.target_percent(strength * w, tag="scaled_tsmom")


class ConsecutiveUpDown(Simple):
    id, version, family = "consecutive_updown", "1.0", "price_action"
    description = "Consecutive Up/Down: long after N up closes in a row, exit / short after M down closes."
    params = [Int("up_bars", 3, min=1, max=10, help="Up closes in a row that trigger a long. Higher waits for a longer run (fewer entries, later in the move)."),
              Int("down_bars", 3, min=1, max=10, help="Down closes in a row that trigger the exit (or short). Lower exits on a small dip; higher holds through pullbacks but gives back more."),
              *stop_params(2.5)]

    def on_bar(self, ctx):
        s = ctx.streak()[0]
        return self.flip(ctx, s >= self.up_bars, s <= -self.down_bars, "up_streak", "down_streak")


class InsideBar(Simple):
    id, version, family = "inside_bar", "1.0", "price_action"
    description = "InSide Bar: after an inside bar, stop entry above the mother bar's high (short below its low)."
    params = [Float("target_r", 2.0, min=0.5, max=6.0, label="Target in R",
                    help="Profit target as a multiple of the risk (mother bar high to low). Higher pays more when hit but is hit less often; lower takes quick small wins."),
              *stop_params(None)]

    def on_bar(self, ctx):
        if not ctx.position.is_flat:
            return []
        h1, l1 = ctx.high[1], ctx.low[1]
        if ctx.high[0] < h1 and ctx.low[0] > l1:
            risk = h1 - l1
            out = [Long(trigger=h1, stop=l1, target=h1 + self.target_r * risk, tag="inside_up")]
            if self.allow_short:
                out = [Short(trigger=l1, stop=h1, target=l1 - self.target_r * risk, tag="inside_down")] \
                    if ctx.close[0] < (h1 + l1) / 2 else out
            return out
        return []


class OutsideBar(Simple):
    id, version, family = "outside_bar", "1.0", "price_action"
    description = "OutSide Bar: an outside bar closing in its upper part -> long (lower part -> short); exit after N bars."
    params = [Int("hold_bars", 5, min=1, max=50,
                  help="Bars the trade is held before it is closed. Shorter cuts winners and losers quickly; longer lets the move develop but keeps risk open."),
              *stop_params(None)]

    def on_bar(self, ctx):
        if not ctx.position.is_flat:
            return [Close(tag="time_exit")] if ctx.position.bars_held >= self.hold_bars else []
        h, lo, c = ctx.high[0], ctx.low[0], ctx.close[0]
        if h > ctx.high[1] and lo < ctx.low[1] and h > lo:
            pos = (c - lo) / (h - lo)
            if pos > 0.75:
                return self.go_long(ctx, "outside_up", stop=lo)
            if pos < 0.25:
                return self.go_short(ctx, "outside_down", stop=h)
        return []


class PivotReversal(Simple):
    id, version, family = "pivot_reversal", "1.0", "price_action"
    description = "Pivot Reversal: stop entry above the last confirmed pivot high (short below the last pivot low)."
    params = [Int("left", 4, min=1, max=20, help="Bars to the left a pivot must be higher or lower than. Higher finds only major pivots (fewer, more meaningful entries)."),
              Int("right", 2, min=1, max=20, help="Bars to the right that confirm a pivot. Higher confirms more safely but later, so the entry level lags."),
              *stop_params(2.5)]

    def on_bar(self, ctx):
        ph = ctx.pivot_high(self.left, self.right)[0]
        pl = ctx.pivot_low(self.left, self.right)[0]
        st = ctx.state
        if pl == pl:
            st["pl"], st["last"] = pl, "pl"
        if ph == ph:
            st["ph"], st["last"] = ph, "ph"
        a = self.atr_value(ctx)
        if a != a:
            return []
        # in a position: trail the stop to each newly confirmed opposite pivot
        if ctx.position.is_long:
            return [UpdateStop(stop=pl, tag="pivot_trail")] if pl == pl else []
        if ctx.position.is_short:
            return [UpdateStop(stop=ph, tag="pivot_trail")] if ph == ph else []
        # one entry order at a time: trade the break of the most recently confirmed pivot
        if "ph" in st and (st["last"] == "ph" or not (self.allow_short and "pl" in st)):
            return [Long(trigger=st["ph"], stop=st["ph"] - self.atr_mult * a, tag="pivot_high_break")]
        if self.allow_short and "pl" in st:
            return [Short(trigger=st["pl"], stop=st["pl"] + self.atr_mult * a, tag="pivot_low_break")]
        return []


class DcaDipBuyer(Simple):
    id, version, family = "dip_buyer_dca", "1.0", "accumulation"
    description = ("Buy a tranche when price closes x % below the last buy (first buy: x % below its N-bar high), up to "
                   "K tranches; sell everything when the close is y % above the average entry.")
    params = [Float("dip_pct", 5.0, min=1.0, max=30.0, label="Dip per tranche %",
                    help="Fall in percent from the last buy (or from the recent high for the first) that triggers the next tranche. Larger buys fewer, deeper dips; smaller buys often and fills up fast."),
              Int("tranches", 4, min=1, max=10, help="Most buys stacked in one position. More lowers the average price in a drop but risks more money if it keeps falling."),
              Float("tranche_pct", 5.0, min=0.5, max=50.0, label="Tranche % of equity",
                    help="Equity spent per buy. Larger grows the position and the risk quickly; total exposure is this times the tranche count."),
              Float("take_profit_pct", 8.0, min=1.0, max=50.0, help="Sell everything when the close is this many percent above the average entry. Lower takes small wins early; higher waits for more but may never get there."),
              Int("high_len", 50, min=5, max=250, help="Bars of the high the first dip is measured from. Longer anchors to an older, higher peak, so the first buy comes later in bigger drops."),
              Float("atr_mult", 0.0, min=0.0, max=10.0, label="ATR stop × (0 = none)",
                    help="Protective stop in ATRs below the first buy. 0 means no stop (a falling stock keeps getting bought); a value caps the loss but can stop out a normal dip."),
              Int("atr_n", 14, min=2, max=50, help="Bars in the ATR for the stop. Only matters when the ATR stop is above 0; shorter follows volatility faster.")]

    def on_bar(self, ctx):
        st = ctx.state
        c = ctx.close[0]
        p = ctx.position
        if p.is_flat:
            st["buys"] = 0
            hi = ctx.highest(self.high_len)[0]
            if hi == hi and c <= hi * (1 - self.dip_pct / 100.0):
                st["buys"], st["last"] = 1, c
                a = self.atr_value(ctx)
                stop = c - self.atr_mult * a if self.atr_mult > 0 and a == a else None
                return [Long(size_pct=self.tranche_pct, stop=stop, tag="tranche_1")]
            return []
        if c >= p.entry_price * (1 + self.take_profit_pct / 100.0):
            return [Close(tag="take_profit")]
        if st.get("buys", 1) < self.tranches and c <= st.get("last", c) * (1 - self.dip_pct / 100.0):
            st["buys"] = st.get("buys", 1) + 1
            st["last"] = c
            return [Add(size_pct=self.tranche_pct, tag=f"tranche_{st['buys']}")]
        return []
