"""Indicator library.

Every indicator is a plain function over numpy arrays (see `_core` for the
conventions: causal, NaN warmup). `CATALOGUE` describes each one for the
strategy layer: inputs, default params, outputs and the warmup bar count, which
Validate uses to derive a strategy's warmup from its largest lookback.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Callable

from stm.indicators import levels, momentum, statistical, trend, volatility, volume
from stm.indicators._core import ema, highest, linreg, lowest, rma, sma, wma

INPUTS = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class IndicatorInfo:
    name: str
    func: Callable
    category: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...] = ("value",)
    warmup: Callable[..., int] = field(default=lambda **p: 0)
    description: str = ""

    @property
    def params(self) -> dict[str, object]:
        """Parameter defaults taken from the function signature (after the inputs)."""
        sig = inspect.signature(self.func)
        out = {}
        for i, (k, p) in enumerate(sig.parameters.items()):
            if i < len(self.inputs):
                continue
            out[k] = None if p.default is inspect.Parameter.empty else p.default
        return out

    def warmup_bars(self, **params) -> int:
        merged = {**self.params, **params}
        return int(self.warmup(**merged))

    def __call__(self, *args, **kwargs):
        return self.func(*args, **kwargs)

    def bind(self, args, kwargs, *, session=None, periods_per_year=None, what=ValueError) -> dict:
        """Map positional args onto the parameter names, then inject the context's
        `session` / `periods_per_year` when the function accepts them and the caller gave none."""
        params = list(self.params)
        kw = {}
        for i, a in enumerate(args):
            if i >= len(params):
                raise what(f"{self.name}() takes at most {len(params)} parameters")
            kw[params[i]] = a
        kw.update(kwargs)
        for name, val in (("session", session), ("periods_per_year", periods_per_year)):
            if name in params and name not in kw and val is not None:
                kw[name] = val
        return kw




C, HL, HLC, HLCV, CV = ("close",), ("high", "low"), ("high", "low", "close"), \
    ("high", "low", "close", "volume"), ("close", "volume")

_ENTRIES = [
    # trend
    IndicatorInfo("sma", sma, "trend", ("x",), warmup=lambda n, **_: n - 1, description="Simple moving average"),
    IndicatorInfo("ema", ema, "trend", ("x",), warmup=lambda n, **_: n - 1, description="Exponential MA (SMA seed)"),
    IndicatorInfo("wma", wma, "trend", ("x",), warmup=lambda n, **_: n - 1, description="Linearly weighted MA"),
    IndicatorInfo("hma", trend.hma, "trend", ("x",),
                  warmup=lambda n, **_: n - 1 + max(1, int(n ** 0.5)) - 1, description="Hull MA"),
    IndicatorInfo("kama", trend.kama, "trend", ("x",), warmup=lambda n, **_: n - 1, description="Kaufman adaptive MA"),
    IndicatorInfo("ma", trend.ma, "trend", ("x",),
                  warmup=lambda n, kind, **_: n - 1 + (max(1, int(n ** 0.5)) - 1 if kind == "hma" else 0),
                  description="Moving average by type: sma, ema, wma, hma, kama"),
    IndicatorInfo("rma", rma, "trend", ("x",), warmup=lambda n, **_: n - 1, description="Wilder MA"),
    IndicatorInfo("macd", trend.macd, "trend", C, ("macd", "signal", "hist"),
                  warmup=lambda slow, signal, **_: slow + signal - 2, description="MACD"),
    IndicatorInfo("adx", trend.adx, "trend", HLC, ("adx", "plus_di", "minus_di"),
                  warmup=lambda n, **_: 2 * n - 1, description="ADX with +DI / -DI (Wilder)"),
    IndicatorInfo("psar", trend.psar, "trend", HLC, ("sar", "trend"), warmup=lambda **_: 1,
                  description="Parabolic SAR"),
    IndicatorInfo("supertrend", trend.supertrend, "trend", HLC, ("line", "direction"),
                  warmup=lambda n, **_: n - 1, description="Supertrend (ATR bands)"),
    IndicatorInfo("ichimoku", trend.ichimoku, "trend", HL, ("tenkan", "kijun", "span_a", "span_b"),
                  warmup=lambda span_b_len, displacement, **_: span_b_len - 1 + displacement - 1,
                  description="Ichimoku (no Chikou span)"),
    IndicatorInfo("aroon", trend.aroon, "trend", HL, ("up", "down", "osc"), warmup=lambda n, **_: n,
                  description="Aroon up / down / oscillator"),
    IndicatorInfo("linreg_slope", trend.linreg_slope, "trend", ("x",), warmup=lambda n, **_: n - 1,
                  description="Rolling linear-regression slope per bar"),
    # momentum
    IndicatorInfo("rsi", momentum.rsi, "momentum", ("x",), warmup=lambda n, **_: n, description="Wilder RSI"),
    IndicatorInfo("stochastic", momentum.stochastic, "momentum", HLC, ("k", "d"),
                  warmup=lambda k, smooth_k, d, **_: k + smooth_k + d - 3, description="Slow stochastic"),
    IndicatorInfo("stoch_rsi", momentum.stoch_rsi, "momentum", C, ("k", "d"),
                  warmup=lambda rsi_n, stoch_n, k, d, **_: rsi_n + stoch_n + k + d - 3, description="Stochastic RSI"),
    IndicatorInfo("williams_r", momentum.williams_r, "momentum", HLC, warmup=lambda n, **_: n - 1,
                  description="Williams %R"),
    IndicatorInfo("cci", momentum.cci, "momentum", HLC, warmup=lambda n, **_: n - 1, description="Commodity channel index"),
    IndicatorInfo("roc", momentum.roc, "momentum", ("x",), warmup=lambda n, **_: n, description="Rate of change %"),
    IndicatorInfo("momentum", momentum.momentum, "momentum", ("x",), warmup=lambda n, **_: n,
                  description="Price change over n bars"),
    IndicatorInfo("tsi", momentum.tsi, "momentum", C, ("tsi", "signal"),
                  warmup=lambda long, short, signal, **_: long + short + signal - 2, description="True strength index"),
    IndicatorInfo("mfi", momentum.mfi, "momentum", HLCV, warmup=lambda n, **_: n, description="Money flow index"),
    IndicatorInfo("connors_rsi", momentum.connors_rsi, "momentum", C,
                  warmup=lambda rsi_n, streak_n, rank_n, **_: max(rsi_n, streak_n + 1, rank_n + 1),
                  description="Connors RSI"),
    IndicatorInfo("ibs", momentum.ibs, "momentum", HLC, warmup=lambda **_: 0, description="Internal bar strength"),
    IndicatorInfo("streak", momentum.streak, "momentum", ("x",), warmup=lambda **_: 1,
                  description="Consecutive up / down closes"),
    # volatility
    IndicatorInfo("true_range", volatility.true_range, "volatility", HLC, warmup=lambda **_: 0, description="True range"),
    IndicatorInfo("atr", volatility.atr, "volatility", HLC, warmup=lambda n, **_: n - 1, description="Average true range"),
    IndicatorInfo("bollinger", volatility.bollinger, "volatility", ("x",),
                  ("mid", "upper", "lower", "bandwidth", "percent_b"), warmup=lambda n, **_: n - 1,
                  description="Bollinger bands"),
    IndicatorInfo("keltner", volatility.keltner, "volatility", HLC, ("mid", "upper", "lower"),
                  warmup=lambda n, atr_n, **_: max(n, atr_n) - 1, description="Keltner channels"),
    IndicatorInfo("donchian", volatility.donchian, "volatility", HL, ("mid", "upper", "lower"),
                  warmup=lambda n, **_: n - 1, description="Donchian channel"),
    IndicatorInfo("ttm_squeeze", volatility.ttm_squeeze, "volatility", HLC, ("on", "momentum"),
                  warmup=lambda n, **_: 2 * n - 2, description="TTM squeeze"),
    IndicatorInfo("realized_vol", volatility.realized_vol, "volatility", C, warmup=lambda n, **_: n,
                  description="Annualised realised volatility"),
    IndicatorInfo("chandelier_exit", volatility.chandelier_exit, "volatility", HLC, ("long_stop", "short_stop"),
                  warmup=lambda n, **_: n - 1, description="Chandelier exit stops"),
    # volume
    IndicatorInfo("obv", volume.obv, "volume", CV, warmup=lambda **_: 0, description="On-balance volume"),
    IndicatorInfo("vwap", volume.vwap, "volume", HLCV, warmup=lambda **_: 0, description="Session VWAP"),
    IndicatorInfo("rolling_vwap", volume.rolling_vwap, "volume", HLCV, warmup=lambda n, **_: n - 1,
                  description="Rolling n-bar VWAP"),
    IndicatorInfo("ad_line", volume.ad_line, "volume", HLCV, warmup=lambda **_: 0, description="Accumulation / distribution"),
    IndicatorInfo("cmf", volume.cmf, "volume", HLCV, warmup=lambda n, **_: n - 1, description="Chaikin money flow"),
    # levels
    IndicatorInfo("highest", highest, "levels", ("x",), warmup=lambda n, **_: n - 1, description="Highest value over n bars"),
    IndicatorInfo("lowest", lowest, "levels", ("x",), warmup=lambda n, **_: n - 1, description="Lowest value over n bars"),
    IndicatorInfo("pivots", levels.pivots, "levels", HLC, ("p", "r1", "r2", "r3", "s1", "s2", "s3"),
                  warmup=lambda **_: 1, description="Pivot points (previous bar / session)"),
    IndicatorInfo("fibonacci", levels.fibonacci, "levels", HL, ("levels",), warmup=lambda n, **_: n - 1,
                  description="Fibonacci retracements of the n-bar range"),
    IndicatorInfo("pivot_high", levels.pivot_high, "levels", ("high",), warmup=lambda left, right, **_: left + right,
                  description="Confirmed pivot high"),
    IndicatorInfo("pivot_low", levels.pivot_low, "levels", ("low",), warmup=lambda left, right, **_: left + right,
                  description="Confirmed pivot low"),
    IndicatorInfo("swings", levels.swings, "levels", HLC, ("swing_high", "swing_low", "direction"),
                  warmup=lambda atr_n, **_: atr_n - 1, description="ATR zig-zag swing points"),
    # statistical
    IndicatorInfo("zscore", statistical.zscore, "statistical", ("x",), warmup=lambda n, **_: n - 1, description="Z-score"),
    IndicatorInfo("percent_rank", momentum.percent_rank, "statistical", ("x",), warmup=lambda n, **_: n,
                  description="Percent rank vs previous n values"),
    IndicatorInfo("hurst", statistical.hurst, "statistical", C, warmup=lambda n, **_: n - 1,
                  description="Rolling Hurst exponent"),
    IndicatorInfo("beta", statistical.beta, "statistical", ("asset_close", "market_close"),
                  warmup=lambda n, **_: n, description="Rolling beta vs market"),
    IndicatorInfo("correlation", statistical.correlation, "statistical", ("a_close", "b_close"),
                  warmup=lambda n, **_: n, description="Rolling return correlation"),
    IndicatorInfo("regression_momentum", statistical.regression_momentum, "statistical", C,
                  warmup=lambda n, **_: n - 1, description="Annualised exp. regression slope x R^2"),
]

CATALOGUE: dict[str, IndicatorInfo] = {e.name: e for e in _ENTRIES}


def get(name: str) -> IndicatorInfo:
    try:
        return CATALOGUE[name]
    except KeyError:
        raise ValueError(f"unknown indicator {name!r}") from None


__all__ = ["CATALOGUE", "IndicatorInfo", "get", "linreg", "levels", "momentum",
           "statistical", "trend", "volatility", "volume"]
