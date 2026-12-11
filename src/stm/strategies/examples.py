"""Example user strategies installed by `stm init` (only into an empty db/strategies/)."""

from __future__ import annotations

from stm.strategies import userstore

EMA_CROSS_RSI = '''from stm import Strategy, Int, Float, Bool, Long, Close


class EmaCrossRsi(Strategy):
    id = "ema_cross_rsi"; version = "1.2"
    description = "EMA cross with an RSI filter, a 200-bar trend gate and an ATR stop."
    params = [
        Int("fast", 20, min=5, max=50, help="Bars in the fast EMA. Lower reacts sooner but gives more false crosses."),
        Int("slow", 50, min=20, max=200, step=5, help="Bars in the slow EMA. Must stay above fast. A cross of fast over slow is the entry."),
        Float("atr_mult", 2.0, min=0.5, max=5.0, help="Stop distance in ATRs below entry. Larger gives the trade more room but risks more per share."),
        Bool("use_gate", True, help="Yes: buy only while price is above its 200-bar average, so you trade with the long trend."),
    ]
    constraints = ["fast < slow"]

    def on_bar(self, ctx):
        fast, slow = ctx.ema(self.fast), ctx.ema(self.slow)
        if self.use_gate and ctx.close[0] < ctx.sma(200)[0]:
            return []  # trend gate
        if ctx.crosses_above(fast, slow) and ctx.rsi(14)[0] < 70:
            stop = ctx.close[0] - self.atr_mult * ctx.atr(14)[0]
            return [Long(stop=stop, tag="cross")]
        if ctx.crosses_below(fast, slow):
            return [Close(tag="cross_down")]
        return []
'''

RSI_PULLBACK_YAML = '''id: rsi_pullback
version: "0.3"
description: "No-code example: buy RSI dips in an uptrend, ATR stop, trailing exit, time stop."
params:
  rsi_len:    {type: int,   default: 14, min: 2,  max: 30, label: "RSI length", help: "Bars used to compute RSI. Shorter makes RSI swing more."}
  rsi_entry:  {type: float, default: 35, min: 10, max: 50, step: 1, label: "RSI entry level", help: "Buy when RSI crosses up through this level. Lower waits for deeper dips."}
  trend_len:  {type: int,   default: 200, min: 50, max: 300, step: 10, label: "Trend SMA", help: "Bars in the trend average. Price must be above it to buy."}
  atr_len:    {type: int,   default: 14, min: 5,  max: 50, label: "ATR length", help: "Bars used to measure typical bar range (ATR)."}
  atr_mult:   {type: float, default: 2.5, min: 0.5, max: 6, step: 0.25, label: "ATR stop ×", help: "Initial stop distance in ATRs below entry."}
  trail_mult: {type: float, default: 3.0, min: 1, max: 8, step: 0.5, label: "ATR trail ×", help: "Trailing stop distance in ATRs below the highest close since entry."}
entry_long: "close > sma(close, trend_len) and crosses_above(rsi(rsi_len), rsi_entry)"
exit_long:  "rsi(rsi_len) > 75"
stop:       "entry - atr_mult * atr(atr_len)"
trail:      "highest_close_since_entry - trail_mult * atr(atr_len)"
time_stop:  {bars: 30, min_r: 0.5}
gate:       "close > sma(close, 200)"
allow_short: false
'''


def install(store) -> list:
    if userstore.list_user(store):
        return []
    out = []
    for sid, kind_, content in (("ema_cross_rsi", "python", EMA_CROSS_RSI), ("rsi_pullback", "yaml", RSI_PULLBACK_YAML)):
        try:
            out.append(userstore.create(store, sid, kind_=kind_, content=content))
        except ValueError:
            continue
    try:
        from stm.strategies import registry
        cls = registry.get_class("ema_cross_rsi", store)
        userstore.save_preset(store, "ema_cross_rsi", "aggressive", {"fast": 10, "slow": 30, "atr_mult": 1.5}, cls)
        userstore.save_preset(store, "ema_cross_rsi", "conservative", {"fast": 30, "slow": 100, "atr_mult": 3.0}, cls)
    except Exception:
        pass
    return out
