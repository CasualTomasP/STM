"""stm_runtime: minimal runtime vendored from StrategyTestMockUp {version}.

Runs an exported strategy without the app:

    import stm_runtime
    strat = stm_runtime.load()                 # frozen params from params.yaml
    runner = stm_runtime.Runner(strat)
    signals = runner.signals({"AAPL": bars_df}, positions={"AAPL": 0}, equity=10_000)

bars_df: pandas DataFrame with timestamp, open, high, low, close, volume (oldest first).
Each signal is a dict: symbol, type (Long / Short / Add / Close / UpdateStop), stop, target,
trail, limit, trigger, size_pct, fraction, tag. Sizing / risk: risk_profile.yaml (+ stm_runtime.risk).
"""

from stm_runtime.params import Bool, Choice, Float, Int
from stm_runtime.signals import Add, Close, Long, Short, UpdateStop
from stm_runtime.base import Strategy
from stm_runtime.run import Runner, load

__all__ = ["Strategy", "Int", "Float", "Bool", "Choice", "Long", "Short", "Close", "Add", "UpdateStop",
           "Runner", "load"]
