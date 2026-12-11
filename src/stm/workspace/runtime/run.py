"""Load the exported strategy and turn a bar history into signals for the latest bar."""

from __future__ import annotations

import importlib.util
import json
import math
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import yaml

from stm_runtime.base import Context, PositionView, Strategy, Universe

HERE = Path(__file__).resolve().parent.parent


def load(package_dir: str | Path | None = None, **overrides) -> Strategy:
    """The strategy with its frozen parameters (params.yaml), optionally overridden."""
    root = Path(package_dir) if package_dir else HERE
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    st = manifest["strategy"]
    values = (yaml.safe_load((root / "params.yaml").read_text(encoding="utf-8")) or {}).get("values", {})
    values.update(overrides)
    code = root / st["entry_file"]
    if st["kind"] == "yaml":
        from stm_runtime.dsl import load as load_dsl
        cls = load_dsl(code.read_text(encoding="utf-8"), origin=st["entry_file"])
    else:
        spec = importlib.util.spec_from_file_location("stm_exported_strategy", code)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cls = getattr(mod, st["class_name"])
    inst = cls(**values)
    inst.run_label = st["frozen_as"]
    return inst


class Runner:
    """Call signals() whenever a new bar closed; it keeps per-symbol strategy state."""

    def __init__(self, strategy: Strategy, periods_per_year: float | None = None):
        self.strategy = strategy
        self._state: dict[str, dict] = {}
        self._inited: set[str] = set()
        self._dsl = type(strategy).__name__.startswith("Dsl_")
        mf = HERE / "manifest.json"
        man = json.loads(mf.read_text(encoding="utf-8")) if mf.is_file() else {}
        self._ppy = float(periods_per_year or man.get("periods_per_year") or 252)
        # the market's session close in minutes after midnight (manifest market.session); 16:00 when absent
        self._close = float(((man.get("market") or {}).get("session") or {}).get("close_min", 960))

    def signals(self, bars: dict[str, pd.DataFrame], index: pd.DataFrame | None = None,
                positions: dict[str, dict | float] | None = None, equity: float = math.nan) -> list[dict]:
        out = []
        index_arrays = None
        if index is not None:
            index_arrays = {k: index[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")}
        ctxs: dict[str, Context] = {}
        for sym, df in bars.items():   # pass 1: every symbol's context, so ctx.universe sees all of them (rank_once)
            if len(df) == 0:
                continue
            arrays = {k: df[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")}
            ts = pd.DatetimeIndex(df["timestamp"])
            ctx = Context(sym, arrays, ts, index_arrays, session=ts.normalize().to_numpy(),
                          periods_per_year=self._ppy, session_close_min=self._close)
            ctx.n_symbols = len(bars)
            ctx.state = self._state.setdefault(sym, {})
            ctx.t = len(df) - 1
            pos = (positions or {}).get(sym, 0)
            if isinstance(pos, dict):
                ctx.position = PositionView(qty=float(pos.get("qty", 0)), entry_price=float(pos.get("entry_price", math.nan)),
                                            stop=pos.get("stop"), target=pos.get("target"),
                                            bars_held=int(pos.get("bars_held", 0)), tag=pos.get("tag", ""))
            else:
                ctx.position = PositionView(qty=float(pos))
            ctx.equity = equity
            ctxs[sym] = ctx
        universe = Universe(ctxs)
        for ctx in ctxs.values():
            ctx.universe = universe
        for sym, ctx in ctxs.items():  # pass 2: init and on_bar per symbol, in symbol order
            if sym not in self._inited or self._dsl:
                self._inited.add(sym)
                self.strategy.init(ctx)
            for sig in self.strategy.on_bar(ctx) or []:
                d = {k: v for k, v in asdict(sig).items() if v is not None}
                d["type"] = type(sig).__name__
                d.setdefault("symbol", sym)
                if d["symbol"] is None:
                    d["symbol"] = sym
                out.append(d)
        return out
