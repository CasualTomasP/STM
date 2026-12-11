"""Safe expression language (no eval): parsed with `ast`, only whitelisted nodes.

Used by parameter constraints ("fast < slow") and the YAML rule DSL
("crosses_above(ema(close, fast), ema(close, slow)) and rsi(rsi_len) < 70").

Allowed: numbers, true / false, names, + - * / // % **, comparisons (chains
too), and / or / not, if-else, function calls with positional / keyword
arguments, `x[n]` history offsets (n a non-negative integer literal: n bars
ago) and attribute access on multi-output indicators (`bollinger(close, 20).upper`).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

MAX_LEN = 1000
MAX_DEPTH = 40

_ALLOWED = (
    ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.UAdd,
    ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.Compare, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq,
    ast.Call, ast.Name, ast.Load, ast.Constant, ast.Subscript, ast.Attribute, ast.IfExp, ast.keyword,
)


class ExprError(ValueError):
    pass


@dataclass(frozen=True)
class Expr:
    source: str
    tree: ast.Expression

    @property
    def names(self) -> set[str]:
        return {n.id for n in ast.walk(self.tree) if isinstance(n, ast.Name)} - _called_names(self.tree)

    @property
    def calls(self) -> set[str]:
        return _called_names(self.tree)


def _called_names(tree) -> set[str]:
    return {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}


def _depth(node, d=0) -> int:
    kids = list(ast.iter_child_nodes(node))
    return d if not kids else max(_depth(k, d + 1) for k in kids)


def parse(source) -> Expr:
    if isinstance(source, bool):
        source = "true" if source else "false"
    if isinstance(source, (int, float)):
        source = repr(source)
    if not isinstance(source, str) or not source.strip():
        raise ExprError("expression must be a non-empty string")
    if len(source) > MAX_LEN:
        raise ExprError(f"expression longer than {MAX_LEN} characters")
    text = source.strip().replace("&&", " and ").replace("||", " or ")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ExprError(f"syntax error in {source!r}: {exc.msg} (column {exc.offset})") from None
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise ExprError(f"'{type(node).__name__}' is not allowed in {source!r}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float, bool)):
            raise ExprError(f"only numbers and true / false are allowed as literals in {source!r}")
        if isinstance(node, ast.Call) and not isinstance(node.func, ast.Name):
            raise ExprError(f"only plain function calls are allowed in {source!r}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ExprError(f"attribute {node.attr!r} is not allowed")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ExprError(f"name {node.id!r} is not allowed")
        if isinstance(node, ast.Subscript):
            sl = node.slice
            if not (isinstance(sl, ast.Constant) and isinstance(sl.value, int) and not isinstance(sl.value, bool)
                    and sl.value >= 0):
                raise ExprError(f"history offsets must be non-negative integer literals, e.g. close[1], in {source!r}")
    if _depth(tree) > MAX_DEPTH:
        raise ExprError("expression nested too deeply")
    return Expr(source, tree)


_BIN = {
    ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}
_CMP = {
    ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b, ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b,
}


def eval_scalar(expr: Expr | str, names: dict, funcs: dict | None = None):
    """Evaluate with plain Python values (constraints)."""
    e = parse(expr) if isinstance(expr, str) else expr
    funcs = {"abs": abs, "min": min, "max": max, **(funcs or {})}
    consts = {"true": True, "false": False, "True": True, "False": False}

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            if n.id in names:
                return names[n.id]
            if n.id in consts:
                return consts[n.id]
            raise ExprError(f"unknown name {n.id!r}")
        if isinstance(n, ast.BoolOp):
            vals = [ev(v) for v in n.values]
            return all(vals) if isinstance(n.op, ast.And) else any(vals)
        if isinstance(n, ast.UnaryOp):
            v = ev(n.operand)
            return (not v) if isinstance(n.op, ast.Not) else (-v if isinstance(n.op, ast.USub) else +v)
        if isinstance(n, ast.BinOp):
            return _BIN[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.Compare):
            left = ev(n.left)
            for op, comp in zip(n.ops, n.comparators):
                right = ev(comp)
                if not _CMP[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(n, ast.IfExp):
            return ev(n.body) if ev(n.test) else ev(n.orelse)
        if isinstance(n, ast.Call):
            f = funcs.get(n.func.id)
            if f is None:
                raise ExprError(f"unknown function {n.func.id!r}")
            return f(*[ev(a) for a in n.args], **{k.arg: ev(k.value) for k in n.keywords})
        raise ExprError(f"'{type(n).__name__}' not supported here")

    try:
        return ev(e.tree)
    except ZeroDivisionError:
        raise ExprError(f"division by zero in {e.source!r}") from None
