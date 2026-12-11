"""Benchmarks: equal-weight buy & hold from prices, the INDEX, and a random-entry
baseline with the strategy's trade frequency and holding time."""

from __future__ import annotations

import numpy as np
import pandas as pd


def buy_and_hold_curve(market, symbols: list[str], capital: float, start_bar: int = 0,
                       end_bar: int | None = None) -> pd.Series:
    """Equal-weight buy at the first open, held to the end (no costs, no risk layer)."""
    curves = []
    for s in symbols:
        df = market.bars[s].iloc[start_bar:end_bar]
        o0 = float(df["open"].iloc[0])
        curves.append(df["close"].to_numpy(float) / o0)
    ts = pd.DatetimeIndex(market.bars[symbols[0]]["timestamp"].iloc[start_bar:end_bar])
    return pd.Series(capital * np.mean(curves, axis=0), index=ts)


def index_return_pct(market, start_bar: int = 0, end_bar: int | None = None) -> float | None:
    if "INDEX" not in market.bars:
        return None
    df = market.bars["INDEX"].iloc[start_bar:end_bar]
    return (float(df["close"].iloc[-1]) / float(df["open"].iloc[0]) - 1.0) * 100.0


def random_baseline(market, result, profile, *, seeds: int = 5) -> dict | None:
    """Random entries matched to the strategy's trade count and average holding
    time, under the same risk profile; mean return over a few seeds."""
    from stm.engine.runner import RunConfig, run_backtest
    from stm.strategies.library.baselines import RandomEntry

    trades = result.trades
    if len(trades) < 3:
        return None
    n_bars = len(result.equity)
    n_sym = max(1, len(result.symbols))
    hold = max(1, int(round(trades["bars_held"].mean())))
    free_bars = max(1.0, n_bars - hold * len(trades) / n_sym)
    prob = min(0.5, len(trades) / n_sym / free_bars)
    cfg = RunConfig(**{**{k: v for k, v in result.config.items() if k in RunConfig.__dataclass_fields__},
                       "intrabar": False})           # the baseline is compared bar by bar (5 seeds stay cheap)
    rets, counts = [], []
    for seed in range(seeds):
        strat = RandomEntry(entry_prob=prob, hold_bars=hold, seed=seed + 1,
                            allow_short=bool((trades["side"] == "short").any()))
        r = run_backtest(market, strat, profile, cfg)
        rets.append(r.summary()["return_pct"])
        counts.append(len(r.trades))
    return {"return_pct": float(np.mean(rets)), "return_sd_pct": float(np.std(rets)),
            "trades": float(np.mean(counts)), "entry_prob": prob, "hold_bars": hold, "seeds": seeds}
