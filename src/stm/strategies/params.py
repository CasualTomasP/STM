"""Typed parameter specs shared by strategies and the risk layer.

Int / Float / Bool / Choice declare a default, range and step; values are
validated and coerced against the spec everywhere (UI, CLI, presets, MCP).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any


log = logging.getLogger(__name__)

# Params dropped from library strategies because they changed nothing. Old presets / saved
# strategies that still carry them load with a warning instead of failing.
REMOVED_PARAMS = frozenset({"atr_mult", "atr_n", "regime_mode"})


class ParamError(ValueError):
    pass


@dataclass(frozen=True)
class Param:
    name: str
    default: Any
    label: str = ""
    help: str = ""

    kind: str = field(default="", init=False)

    def coerce(self, value: Any) -> Any:  # pragma: no cover - overridden
        raise NotImplementedError

    def to_dict(self) -> dict:
        d = {"name": self.name, "type": self.kind, "default": self.default,
             "label": self.label or self.name, "help": self.help}
        for k in ("min", "max", "step", "options"):
            if hasattr(self, k):
                d[k] = getattr(self, k)
        return d


def _in_range(p, v):
    lo, hi = getattr(p, "min", None), getattr(p, "max", None)
    if lo is not None and v < lo:
        raise ParamError(f"{p.name}={v} is below min {lo}")
    if hi is not None and v > hi:
        raise ParamError(f"{p.name}={v} is above max {hi}")
    return v


@dataclass(frozen=True)
class Int(Param):
    min: int | None = None
    max: int | None = None
    step: int = 1
    kind: str = field(default="int", init=False)

    def coerce(self, value: Any) -> int:
        if isinstance(value, bool):
            raise ParamError(f"{self.name} must be an integer")
        try:
            f = float(value)
        except (TypeError, ValueError):
            raise ParamError(f"{self.name} must be an integer, got {value!r}") from None
        if not f.is_integer():
            raise ParamError(f"{self.name} must be an integer, got {value!r}")
        return _in_range(self, int(f))


@dataclass(frozen=True)
class Float(Param):
    min: float | None = None
    max: float | None = None
    step: float | None = None
    kind: str = field(default="float", init=False)

    def coerce(self, value: Any) -> float:
        if isinstance(value, bool):
            raise ParamError(f"{self.name} must be a number")
        try:
            f = float(value)
        except (TypeError, ValueError):
            raise ParamError(f"{self.name} must be a number, got {value!r}") from None
        if math.isnan(f) or math.isinf(f):
            raise ParamError(f"{self.name} must be finite")
        return _in_range(self, f)


_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


@dataclass(frozen=True)
class Bool(Param):
    kind: str = field(default="bool", init=False)

    def coerce(self, value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        if isinstance(value, str) and value.strip().lower() in _TRUE | _FALSE:
            return value.strip().lower() in _TRUE
        raise ParamError(f"{self.name} must be true/false, got {value!r}")


@dataclass(frozen=True)
class Choice(Param):
    options: tuple = ()
    kind: str = field(default="choice", init=False)

    def coerce(self, value: Any) -> Any:
        if value in self.options:
            return value
        sval = str(value)
        for o in self.options:
            if str(o) == sval:
                return o
        raise ParamError(f"{self.name} must be one of {', '.join(map(str, self.options))}, got {value!r}")


def resolve(specs: list[Param], values: dict[str, Any] | None = None) -> dict[str, Any]:
    """Defaults overlaid with values, every value coerced; unknown names rejected."""
    values = dict(values or {})
    by_name = {p.name: p for p in specs}
    gone = sorted((set(values) - set(by_name)) & REMOVED_PARAMS)
    if gone:
        log.warning("ignoring removed parameter(s): %s", ", ".join(gone))
        values = {k: v for k, v in values.items() if k not in gone}
    unknown = sorted(set(values) - set(by_name))
    if unknown:
        raise ParamError(f"unknown parameter(s): {', '.join(unknown)}; known: {', '.join(by_name)}")
    return {p.name: p.coerce(values.get(p.name, p.default)) for p in specs}


def check_constraints(constraints: list[str], values: dict[str, Any]) -> list[str]:
    """Return the constraints that fail (or cannot be evaluated) for these values."""
    from stm.strategies.expr import ExprError, eval_scalar

    failed = []
    for c in constraints or []:
        try:
            if not eval_scalar(c, values):
                failed.append(c)
        except ExprError as exc:
            failed.append(f"{c} ({exc})")
    return failed


def resolve_checked(specs: list[Param], values: dict[str, Any] | None, constraints: list[str]) -> dict[str, Any]:
    out = resolve(specs, values)
    bad = check_constraints(constraints, out)
    if bad:
        raise ParamError("constraint violated: " + "; ".join(bad) + " with "
                         + ", ".join(f"{k}={v}" for k, v in out.items()))
    return out
