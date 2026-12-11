"""StrategyTestMockUp: test trading strategies on generated markets.

Strategy API (used in strategy.py):
    from stm import Strategy, Int, Float, Bool, Choice, Long, Short, Close, Add, UpdateStop
"""

__version__ = "1.5.0"

_API = {
    "Strategy": "stm.strategies.base", "Int": "stm.strategies.params", "Float": "stm.strategies.params",
    "Bool": "stm.strategies.params", "Choice": "stm.strategies.params", "Long": "stm.strategies.signals",
    "Short": "stm.strategies.signals", "Close": "stm.strategies.signals", "Add": "stm.strategies.signals",
    "UpdateStop": "stm.strategies.signals",
}


def __getattr__(name):  # lazy, so the CLI starts fast
    mod = _API.get(name)
    if mod is None:
        raise AttributeError(f"module 'stm' has no attribute {name!r}")
    import importlib
    return getattr(importlib.import_module(mod), name)


__all__ = list(_API)
