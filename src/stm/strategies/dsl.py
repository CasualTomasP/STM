"""YAML rule DSL -> Strategy (no-code strategies, TradingView-like).

    id: ema_cross_rsi
    version: "1.0"
    params:
      fast:    {type: int,   default: 20, min: 5,  max: 50, label: "Fast EMA"}
      slow:    {type: int,   default: 50, min: 20, max: 200, step: 5}
      rsi_len: {type: int,   default: 14, min: 2,  max: 30}
      ma_type: {type: choice, default: ema, options: [sma, ema, hma, kama]}
    constraints: ["fast < slow"]
    entry_long:  "crosses_above(ema(close, fast), ema(close, slow)) and rsi(rsi_len) < 70"
    exit_long:   "crosses_below(ema(close, fast), ema(close, slow))"
    stop:        "entry - 2 * atr(14)"
    trail:       "highest_close_since_entry - 3 * atr(14)"
    time_stop:   {bars: 15, min_r: 1.0}
    gate:        "close > sma(200)"
    sizing:      {mode: risk}            # or {mode: pct, pct: 20}

Also: entry_short / exit_short / stop_short / target / target_short / trail_short.

Expressions (stm.strategies.expr): any indicator from the catalogue (first argument
may be the source series: `ema(close, 20)`, `rsi(hl2, 14)`), multi-output fields
(`bollinger(close, 20, 2).upper`), `x[n]` = n bars ago, crosses_above / crosses_below,
highest(n) / lowest(n) (of high / low) or highest(close, n), abs / min / max / sqrt /
log / nz / change / rising / falling, series open high low close volume hl2 hlc3
ohlc4 index_close, the strategy's params, true / false.
Position names (exits, stops, targets, trails only): entry, bars_in_trade,
highest_since_entry, lowest_since_entry, highest_close_since_entry,
lowest_close_since_entry, r_multiple. In `stop` / `target`, `entry` is the
signal bar's close (the estimated entry price).

Static parts are computed once over the whole history (causal indicators); only
position-dependent parts are evaluated bar by bar.
"""

from __future__ import annotations

import ast
import math
from typing import Any

import logging

import numpy as np
import yaml

from stm.indicators import CATALOGUE
from stm.strategies.base import Strategy
from stm.strategies.expr import Expr, ExprError, parse
from stm.strategies.params import Bool, Choice, Float, Int, Param, ParamError
from stm.strategies.signals import Close, Long, Short, UpdateStop

log = logging.getLogger(__name__)

SERIES = ("open", "high", "low", "close", "volume", "hl2", "hlc3", "ohlc4", "index_close")
POSITION_NAMES = ("entry", "bars_in_trade", "highest_since_entry", "lowest_since_entry",
                  "highest_close_since_entry", "lowest_close_since_entry", "r_multiple")
HELPERS = ("crosses_above", "crosses_below", "highest", "lowest", "abs", "min", "max", "sqrt", "log",
           "nz", "change", "rising", "falling")
CONSTS = {"true": 1.0, "false": 0.0, "True": 1.0, "False": 0.0}
EXPR_KEYS = ("entry_long", "exit_long", "entry_short", "exit_short", "stop", "stop_short", "target",
             "target_short", "trail", "trail_short", "gate")
POSITION_OK = ("exit_long", "exit_short", "stop", "stop_short", "target", "target_short", "trail", "trail_short")
TOP_KEYS = set(EXPR_KEYS) | {"id", "version", "name", "description", "family", "params", "constraints",
                             "time_stop", "regime", "sizing", "allow_short"}
_PTYPES = {"int": Int, "float": Float, "bool": Bool, "choice": Choice}


class DslError(ValueError):
    pass


# -- spec ----------------------------------------------------------------------------------

def _params(spec: dict) -> list[Param]:
    out = []
    for name, d in (spec or {}).items():
        if not isinstance(d, dict):
            d = {"type": "float" if isinstance(d, float) else "int" if isinstance(d, int) and not isinstance(d, bool)
                 else "bool" if isinstance(d, bool) else "choice", "default": d}
        typ = d.get("type", "float")
        if typ not in _PTYPES:
            raise DslError(f"param {name}: type must be one of {', '.join(_PTYPES)}")
        kw = {"label": d.get("label", ""), "help": d.get("help", "")}
        if typ in ("int", "float"):
            kw.update({k: d[k] for k in ("min", "max", "step") if k in d})
        if typ == "choice":
            opts = d.get("options")
            if not opts:
                raise DslError(f"param {name}: choice needs options")
            kw["options"] = tuple(opts)
        if "default" not in d:
            raise DslError(f"param {name}: default is required")
        p = _PTYPES[typ](name, d["default"], **kw)
        p.coerce(p.default)
        out.append(p)
    return out


def load(source: str | dict, *, origin: str = "strategy.yaml") -> type[Strategy]:
    """Parse YAML (text or dict) into a Strategy subclass. Raises DslError with all problems."""
    if isinstance(source, str):
        try:
            data = yaml.safe_load(source)
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            where = f" (line {mark.line + 1})" if mark else ""
            raise DslError(f"{origin}: YAML error{where}: {getattr(exc, 'problem', exc)}") from None
    else:
        data = source
    if not isinstance(data, dict):
        raise DslError(f"{origin}: expected a mapping")
    errors = []
    unknown = set(data) - TOP_KEYS
    if unknown:
        errors.append(f"unknown key(s): {', '.join(sorted(unknown))}")
    sid = str(data.get("id", "")).strip()
    if not sid:
        errors.append("id is required")
    try:
        params = _params(data.get("params") or {})
    except (DslError, ParamError) as exc:
        params = []
        errors.append(str(exc))
    pnames = {p.name for p in params}
    exprs: dict[str, Expr] = {}
    for key in EXPR_KEYS:
        if key in data and data[key] not in (None, ""):
            try:
                e = parse(data[key])
            except ExprError as exc:
                errors.append(f"{key}: {exc}")
                continue
            errors += [f"{key}: {m}" for m in _check_names(e, pnames, key in POSITION_OK)]
            exprs[key] = e
    if "entry_long" not in exprs and "entry_short" not in exprs:
        errors.append("needs entry_long and / or entry_short")
    ts = data.get("time_stop")
    if ts is not None and not (isinstance(ts, dict) and isinstance(ts.get("bars"), int) and ts["bars"] > 0):
        errors.append("time_stop must be {bars: N, min_r: R}")
    if "regime" in data:       # removed key: old YAML still loads
        log.warning("%s: the 'regime:' key is ignored (write the condition in gate:)", origin)
    sizing = data.get("sizing") or {"mode": "risk"}
    if sizing.get("mode") not in ("risk", "pct"):
        errors.append("sizing.mode must be risk (use the risk profile) or pct")
    if sizing.get("mode") == "pct" and not (0 < float(sizing.get("pct", 0)) <= 100):
        errors.append("sizing.pct must be in (0, 100]")
    constraints = list(data.get("constraints") or [])
    for c in constraints:
        try:
            parse(c)
        except ExprError as exc:
            errors.append(f"constraint: {exc}")
    if errors:
        raise DslError(f"{origin}: " + "; ".join(errors))
    attrs = {
        "id": sid, "version": str(data.get("version", "1.0")), "description": data.get("description", ""),
        "family": data.get("family", "custom"), "params": params, "constraints": constraints,
        "_exprs": exprs, "_time_stop": ts, "_sizing": sizing,
        "_allow_short": bool(data.get("allow_short", True)), "_source": data,
    }
    return type(f"Dsl_{sid}", (DslStrategy,), attrs)


def _check_names(e: Expr, pnames: set[str], position_ok: bool) -> list[str]:
    errs = []
    for n in ast.walk(e.tree):
        if isinstance(n, ast.Call):
            f = n.func.id
            if f not in CATALOGUE and f not in HELPERS:
                errs.append(f"unknown function {f!r}")
        elif isinstance(n, ast.Name):
            if _is_func_name(e.tree, n):
                continue
            nm = n.id
            if nm in POSITION_NAMES:
                if not position_ok:
                    errs.append(f"{nm!r} is only available in exits, stops, targets and trails")
            elif nm not in pnames and nm not in SERIES and nm not in CONSTS:
                errs.append(f"unknown name {nm!r}")
    return errs


def _is_func_name(tree, node) -> bool:
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and n.func is node:
            return True
    return False


def _bare_channel(n) -> str | None:
    """`close > highest(...)` / `close < lowest(...)` without an offset: highest / lowest include the
    current bar, so the rule can never fire. Returns the offending function name."""
    if not isinstance(n, ast.Compare) or len(n.ops) != 1:
        return None
    left, right, op = n.left, n.comparators[0], n.ops[0]
    if isinstance(op, (ast.Lt, ast.LtE)):
        left, right, op = right, left, ast.Gt() if isinstance(op, ast.Lt) else ast.GtE()
    price = lambda x: isinstance(x, ast.Name) and x.id in ("close", "high", "low")   # noqa: E731
    call = lambda x, f: isinstance(x, ast.Call) and x.func.id == f                    # noqa: E731
    if isinstance(op, ast.Gt) and price(left) and call(right, "highest"):
        return "highest"
    if isinstance(op, ast.Gt) and price(right) and call(left, "lowest"):
        return "lowest"
    return None


def literal_warnings(cls) -> list[str]:
    """Lint: hard-coded indicator lengths, un-offset channel comparisons, unused params."""
    out = []
    used = {nm for c in cls.constraints for nm in parse(c).names}
    for key, e in cls._exprs.items():
        used |= e.names
        for n in ast.walk(e.tree):
            if isinstance(n, ast.Call) and n.func.id in CATALOGUE:
                for a in n.args:
                    if isinstance(a, ast.Constant) and isinstance(a.value, (int, float)) and not isinstance(a.value, bool)                             and a.value >= 2:
                        out.append(f"{key}: {n.func.id} length {a.value!r} is hard-coded; consider a param")
            f = _bare_channel(n)
            if f:
                out.append(f"{key}: comparing price with {f}(...) without [1] can never fire "
                           f"({f} includes the current bar); write {f}(n)[1]")
    if "regime" in cls._source:
        out.append("regime: is ignored; write the condition in gate:")
    out += [f"param {p.name!r} is declared but no expression uses it" for p in cls.params if p.name not in used]
    return out


# -- evaluation ----------------------------------------------------------------------------

class _Dyn(Exception):
    """Raised when vector evaluation meets a position-dependent name."""


def _truth(v) -> bool:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return bool(v)
    return f == f and f != 0.0


class _Evaluator:
    def __init__(self, ctx, values: dict[str, Any]):
        self.ctx = ctx
        self.values = values
        self.cache: dict[int, Any] = {}
        self.calls: list[tuple[str, dict]] = []   # indicator calls (for the warmup in Validate)
        b = ctx._bars
        self.series = {
            "open": b["open"], "high": b["high"], "low": b["low"], "close": b["close"], "volume": b["volume"],
            "hl2": (b["high"] + b["low"]) / 2, "hlc3": (b["high"] + b["low"] + b["close"]) / 3,
            "ohlc4": (b["open"] + b["high"] + b["low"] + b["close"]) / 4,
        }
        if ctx._index_arrays is not None:
            self.series["index_close"] = ctx._index_arrays["close"]
        self.n = len(b["close"])

    # vector mode ---------------------------------------------------------------
    def vec(self, node):
        key = id(node)
        if key in self.cache:
            hit = self.cache[key]
            if hit is _DYN:
                raise _Dyn()
            return hit
        try:
            out = self._vec(node)
        except _Dyn:
            self.cache[key] = _DYN
            raise
        self.cache[key] = out
        return out

    def _arr(self, v):
        if isinstance(v, np.ndarray):
            return v
        if isinstance(v, tuple):
            raise ExprError("multi-output indicator used without a field, e.g. bollinger(close, 20).upper")
        return np.full(self.n, float(v))

    def _vec(self, n):
        if isinstance(n, ast.Expression):
            return self.vec(n.body)
        if isinstance(n, ast.Constant):
            return float(n.value)
        if isinstance(n, ast.Name):
            if n.id in POSITION_NAMES:
                raise _Dyn()
            if n.id in self.values:
                v = self.values[n.id]
                return v if isinstance(v, str) else float(v)
            if n.id in self.series:
                return self.series[n.id]
            if n.id in CONSTS:
                return CONSTS[n.id]
            raise ExprError(f"unknown name {n.id!r}")
        if isinstance(n, ast.Subscript):
            v = self._arr(self.vec(n.value))
            k = n.slice.value
            out = np.full(self.n, np.nan)
            if k == 0:
                return v
            out[k:] = v[:-k]
            return out
        if isinstance(n, ast.Attribute):
            v = self.vec(n.value)
            if not hasattr(v, n.attr):
                raise ExprError(f"no field {n.attr!r}")
            return np.asarray(getattr(v, n.attr), dtype=float)
        if isinstance(n, ast.UnaryOp):
            v = self.vec(n.operand)
            if isinstance(n.op, ast.Not):
                return np.where(_isnan(v), np.nan, (np.asarray(v) == 0).astype(float))
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp):
            a, b = self.vec(n.left), self.vec(n.right)
            with np.errstate(divide="ignore", invalid="ignore"):
                r = _BIN[type(n.op)](np.asarray(a, float), np.asarray(b, float))
            return np.where(np.isfinite(r), r, np.nan) if isinstance(r, np.ndarray) else r
        if isinstance(n, ast.Compare):
            left = self.vec(n.left)
            res = None
            for op, comp in zip(n.ops, n.comparators):
                right = self.vec(comp)
                la, ra = np.asarray(left, float), np.asarray(right, float)
                c = np.where(_isnan(la) | _isnan(ra), np.nan, _CMP[type(op)](la, ra).astype(float))
                res = c if res is None else np.where(_isnan(res) | _isnan(c), np.nan, res * c)
                left = right
            return res
        if isinstance(n, ast.BoolOp):
            vals = [np.asarray(self.vec(v), float) for v in n.values]
            if isinstance(n.op, ast.And):
                r = vals[0]
                for v in vals[1:]:
                    r = np.where((r == 0) | (v == 0), 0.0, np.where(_isnan(r) | _isnan(v), np.nan, 1.0))
                return r
            r = vals[0]
            for v in vals[1:]:
                r = np.where((r == 1) | (v == 1), 1.0, np.where(_isnan(r) | _isnan(v), np.nan, 0.0))
            return r
        if isinstance(n, ast.IfExp):
            c = np.asarray(self.vec(n.test), float)
            return np.where(_isnan(c), np.nan, np.where(c != 0, self.vec(n.body), self.vec(n.orelse)))
        if isinstance(n, ast.Call):
            return self._call(n)
        raise ExprError(f"unsupported expression {type(n).__name__}")

    def _call(self, n):
        f = n.func.id
        args = [self.vec(a) for a in n.args]
        kwargs = {k.arg: self.vec(k.value) for k in n.keywords}
        if f in ("crosses_above", "crosses_below"):
            a, b = self._arr(args[0]), self._arr(args[1])
            pa, pb = np.concatenate(([np.nan], a[:-1])), np.concatenate(([np.nan], b[:-1]))
            c = (a > b) & (pa <= pb) if f == "crosses_above" else (a < b) & (pa >= pb)
            bad = _isnan(a) | _isnan(b) | _isnan(pa) | _isnan(pb)
            return np.where(bad, np.nan, c.astype(float))
        if f in ("highest", "lowest"):
            if len(args) == 1:
                src, length = (self.series["high"] if f == "highest" else self.series["low"]), args[0]
            else:
                src, length = self._arr(args[0]), args[1]
            self.calls.append((f, {"n": _int(length)}))
            return CATALOGUE[f].func(src, _int(length))
        if f == "abs":
            return np.abs(args[0])
        if f in ("min", "max"):
            r = args[0]
            for v in args[1:]:
                r = (np.fmin if f == "min" else np.fmax)(r, v)
            return r
        if f == "sqrt":
            with np.errstate(invalid="ignore"):
                return np.sqrt(args[0])
        if f == "log":
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.log(args[0])
        if f == "nz":
            return np.where(_isnan(args[0]), args[1] if len(args) > 1 else 0.0, args[0])
        if f == "change":
            a = self._arr(args[0])
            k = _int(args[1]) if len(args) > 1 else 1
            out = np.full(self.n, np.nan)
            out[k:] = a[k:] - a[:-k]
            return out
        if f in ("rising", "falling"):
            a = self._arr(args[0])
            k = _int(args[1]) if len(args) > 1 else 1
            from stm.indicators._core import shift
            # Pine: rising = x > highest(x, k)[1], falling = x < lowest(x, k)[1]
            prev = shift(CATALOGUE["highest" if f == "rising" else "lowest"].func(a, k))
            c = (a > prev) if f == "rising" else (a < prev)
            return np.where(_isnan(a) | _isnan(prev), np.nan, c.astype(float))
        info = CATALOGUE[f]
        inputs, call_args = [], list(args)
        for name in info.inputs:
            if name == "x":
                if call_args and isinstance(call_args[0], np.ndarray):
                    inputs.append(call_args.pop(0))
                else:
                    inputs.append(self.series["close"])
            elif name in self.series:
                inputs.append(self.series[name])
            elif name in ("asset_close", "a_close"):
                inputs.append(self.series["close"])
            elif name in ("market_close", "b_close"):
                if "index_close" not in self.series:
                    raise ExprError(f"{f} needs the market INDEX")
                inputs.append(self.series["index_close"])
            else:
                raise ExprError(f"{f}: unsupported input {name}")
        kw = info.bind(call_args, kwargs, what=ExprError)
        for k, v in list(kw.items()):
            if isinstance(v, np.ndarray):
                raise ExprError(f"{f}: parameter {k} must be a number, not a series")
            if isinstance(v, float) and v.is_integer() and k in ("n", "length", "fast", "slow", "signal", "k",
                                                                   "smooth_k", "d", "rsi_n", "stoch_n", "long",
                                                                   "short", "atr_n", "left", "right", "rank_n",
                                                                   "streak_n", "conversion", "base", "span_b_len",
                                                                   "displacement", "max_lag"):
                kw[k] = int(v)
        self.calls.append((f, dict(kw)))
        kw = info.bind((), kw, session=self.ctx._session, periods_per_year=self.ctx.periods_per_year)
        out = info.func(*inputs, **kw)
        if isinstance(out, dict):
            raise ExprError(f"{f} returns levels; use it from Python")
        return out

    # bar mode ------------------------------------------------------------------
    def at(self, node, t: int, pos_env: dict) -> float:
        try:
            v = self.vec(node)
            if isinstance(v, np.ndarray):
                return float(v[t])
            return float(v)
        except _Dyn:
            pass
        n = node
        if isinstance(n, ast.Expression):
            return self.at(n.body, t, pos_env)
        if isinstance(n, ast.Name):
            return float(pos_env[n.id])
        if isinstance(n, ast.UnaryOp):
            v = self.at(n.operand, t, pos_env)
            if isinstance(n.op, ast.Not):
                return math.nan if v != v else float(v == 0)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp):
            a, b = self.at(n.left, t, pos_env), self.at(n.right, t, pos_env)
            try:
                return float(_BIN[type(n.op)](a, b))
            except (ZeroDivisionError, OverflowError):
                return math.nan
        if isinstance(n, ast.Compare):
            left = self.at(n.left, t, pos_env)
            for op, comp in zip(n.ops, n.comparators):
                right = self.at(comp, t, pos_env)
                if left != left or right != right:
                    return math.nan
                if not _CMP[type(op)](left, right):
                    return 0.0
                left = right
            return 1.0
        if isinstance(n, ast.BoolOp):
            vals = [self.at(v, t, pos_env) for v in n.values]
            if isinstance(n.op, ast.And):
                return 0.0 if any(v == 0 for v in vals) else (math.nan if any(v != v for v in vals) else 1.0)
            return 1.0 if any(v == 1 for v in vals) else (math.nan if any(v != v for v in vals) else 0.0)
        if isinstance(n, ast.IfExp):
            c = self.at(n.test, t, pos_env)
            return self.at(n.body if _truth(c) else n.orelse, t, pos_env)
        if isinstance(n, ast.Call) and n.func.id in ("abs", "min", "max", "nz"):
            vals = [self.at(a, t, pos_env) for a in n.args]
            if n.func.id == "abs":
                return abs(vals[0])
            if n.func.id == "nz":
                return vals[1] if vals[0] != vals[0] and len(vals) > 1 else (0.0 if vals[0] != vals[0] else vals[0])
            vals = [v for v in vals if v == v]
            return (min if n.func.id == "min" else max)(vals) if vals else math.nan
        raise ExprError("position values (entry, bars_in_trade, ...) can only be combined with arithmetic, "
                        "comparisons, and / or / not, abs, min, max, nz")


_DYN = object()
_BIN = {
    ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide,
    ast.FloorDiv: np.floor_divide, ast.Mod: np.mod, ast.Pow: np.power,
}
_CMP = {
    ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal,
    ast.Eq: np.equal, ast.NotEq: np.not_equal,
}


def _isnan(v):
    return np.isnan(np.asarray(v, dtype=float))


def _int(v) -> int:
    v = float(v)
    if not v.is_integer() or v < 1:
        raise ExprError(f"length must be a positive integer, got {v}")
    return int(v)


class DslStrategy(Strategy):
    """Base for strategies built from YAML (see module docstring)."""

    _exprs: dict = {}
    _time_stop = None
    _sizing: dict = {"mode": "risk"}
    _allow_short = True
    _source: dict = {}

    def init(self, ctx):
        ev = _Evaluator(ctx, self.param_values)
        ctx.state["dsl"] = ev
        for key, e in self._exprs.items():      # precompute static parts (raises early on bad expressions)
            try:
                ev.vec(e.tree)
            except _Dyn:
                pass

    def _pos_env(self, ctx, entry_override=None) -> dict:
        p = ctx.position
        c = ctx.close[0]
        entry = entry_override if entry_override is not None else (p.entry_price if not p.is_flat else c)
        risk = abs(p.entry_price - p.stop) if (not p.is_flat and p.stop is not None) else math.nan
        r_mult = ((c - p.entry_price) * p.direction / risk) if risk and risk == risk else math.nan
        return {
            "entry": entry, "bars_in_trade": p.bars_held if not p.is_flat else 0,
            "highest_since_entry": ctx.since_entry(ctx.high, "max") if not p.is_flat else c,
            "lowest_since_entry": ctx.since_entry(ctx.low, "min") if not p.is_flat else c,
            "highest_close_since_entry": ctx.since_entry(ctx.close, "max") if not p.is_flat else c,
            "lowest_close_since_entry": ctx.since_entry(ctx.close, "min") if not p.is_flat else c,
            "r_multiple": r_mult,
        }

    def _val(self, ctx, key, env) -> float | None:
        e = self._exprs.get(key)
        if e is None:
            return None
        v = ctx.state["dsl"].at(e.tree, ctx.t, env)
        return v if v == v else None

    def _true(self, ctx, key, env) -> bool:
        v = self._val(ctx, key, env)
        return v is not None and v != 0

    def on_bar(self, ctx):
        p = ctx.position
        out = []
        if p.is_flat:
            env = self._pos_env(ctx, entry_override=ctx.close[0])
            if "gate" in self._exprs and not self._true(ctx, "gate", env):
                return []
            size = float(self._sizing["pct"]) if self._sizing.get("mode") == "pct" else None
            if self._true(ctx, "entry_long", env):
                return [Long(stop=self._val(ctx, "stop", env), target=self._val(ctx, "target", env),
                             size_pct=size, tag="entry_long")]
            if self._allow_short and self._true(ctx, "entry_short", env):
                return [Short(stop=self._val(ctx, "stop_short", env), target=self._val(ctx, "target_short", env),
                              size_pct=size, tag="entry_short")]
            return []
        env = self._pos_env(ctx)
        long_ = p.is_long
        if self._true(ctx, "exit_long" if long_ else "exit_short", env):
            return [Close(tag="exit_long" if long_ else "exit_short")]
        ts = self._time_stop
        if ts and env["bars_in_trade"] >= ts["bars"]:
            min_r = ts.get("min_r")
            r = env["r_multiple"]
            if min_r is None or not (r == r) or r < float(min_r):
                return [Close(tag="time_stop")]
        level = self._val(ctx, "trail" if long_ else "trail_short", env)
        if level is not None:
            out.append(UpdateStop(stop=level, tag="trail"))
        return out


def dump_template(strategy_id: str) -> str:
    return f'''id: {strategy_id}
version: "0.1"
description: "EMA cross with an RSI filter, trend gate and ATR stop / trail."
params:
  fast:     {{type: int,   default: 20, min: 5,  max: 50,  step: 1, label: "Fast EMA", help: "Bars in the fast EMA. Lower reacts sooner but gives more false crosses."}}
  slow:     {{type: int,   default: 50, min: 20, max: 200, step: 5, label: "Slow EMA", help: "Bars in the slow EMA. Must stay above fast; a cross of fast over slow is the entry."}}
  rsi_len:  {{type: int,   default: 14, min: 2,  max: 30,  label: "RSI length", help: "Bars in the RSI entry filter. Shorter makes RSI swing more, so the filter blocks more entries at random."}}
  rsi_max:  {{type: float, default: 70, min: 50, max: 90,  step: 0.5, label: "RSI max for entries", help: "Skip entries when RSI is above this. Lower avoids buying stretched prices but misses strong moves."}}
  atr_len:  {{type: int,   default: 14, min: 5,  max: 50,  label: "ATR length", help: "Bars in the ATR that measures typical range for the stop and trail. Shorter follows volatility quickly; longer is smoother."}}
  atr_mult: {{type: float, default: 2.0, min: 0.5, max: 5.0, step: 0.25, label: "ATR stop ×", help: "Stop distance in ATRs below entry. Larger gives the trade more room but risks more per share."}}
  trail_mult: {{type: float, default: 3.0, min: 1.0, max: 8.0, step: 0.5, label: "ATR trail ×", help: "Trailing stop distance in ATRs below the highest close. Larger lets winners run but gives back more; smaller locks profit sooner."}}
  gate_len: {{type: int,   default: 200, min: 50, max: 300, step: 10, label: "Trend gate SMA", help: "Buy only while price is above this many bars of average, so trades follow the trend. Longer is a stricter filter; shorter allows more trades."}}
constraints: ["fast < slow"]
entry_long: "crosses_above(ema(close, fast), ema(close, slow)) and rsi(rsi_len) < rsi_max"
exit_long:  "crosses_below(ema(close, fast), ema(close, slow))"
stop:       "entry - atr_mult * atr(atr_len)"
trail:      "highest_close_since_entry - trail_mult * atr(atr_len)"
gate:       "close > sma(close, gate_len)"
time_stop:  {{bars: 40, min_r: 0.5}}
allow_short: false
sizing:     {{mode: risk}}
'''
