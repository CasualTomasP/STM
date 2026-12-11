"""Built-in strategy library (read-only; "save as" copies a strategy to the user's own)."""

from __future__ import annotations

import inspect

from stm.strategies.base import Strategy
from stm.strategies.library import baselines, breakout, meanrev, momentum, portfolio, trend

FAMILIES = ("trend", "breakout", "pullback", "mean_reversion", "momentum", "price_action", "accumulation", "baseline")


def _collect() -> dict[str, type[Strategy]]:
    out: dict[str, type[Strategy]] = {}
    for mod in (trend, breakout, meanrev, momentum, portfolio, baselines):
        for _, cls in inspect.getmembers(mod, inspect.isclass):
            if issubclass(cls, Strategy) and cls.__module__ == mod.__name__ and getattr(cls, "id", ""):
                if cls.id in out:
                    raise RuntimeError(f"duplicate strategy id {cls.id}")
                out[cls.id] = cls
    return dict(sorted(out.items(), key=lambda kv: (FAMILIES.index(kv[1].family) if kv[1].family in FAMILIES else 99,
                                                    kv[0])))


BUILTINS = _collect()

__all__ = ["BUILTINS", "FAMILIES"]
