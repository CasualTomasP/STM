"""Strategy lookup.

  name              library or user strategy with its current params (params.yaml)
  name@label        a saved parameter preset
  name@1.2          a saved version of a user strategy (history/1.2)
  a@x+b@y           several strategies sharing one account

Values: code defaults <- params.yaml <- preset <- explicit overrides (CLI / UI / MCP).
"""

from __future__ import annotations

import logging
import re
from typing import Any

from stm.strategies import userstore
from stm.strategies.base import Strategy
from stm.strategies.library import BUILTINS, FAMILIES
from stm.strategies.params import ParamError, check_constraints

log = logging.getLogger(__name__)
_VERSION = re.compile(r"^\d+(\.\d+)*$")


def available(store=None) -> list[dict]:
    out = [{"id": k, "version": c.version, "family": c.family, "source": "library", "description": c.description}
           for k, c in BUILTINS.items()]
    if store is not None:
        for u in userstore.list_user(store):
            try:
                cls = userstore.load_class(store, u["id"])
                desc, fam = cls.description, cls.family
            except Exception as exc:  # broken user code still shows in the list
                desc, fam = f"(cannot load: {exc})", "custom"
            out.append({"id": u["id"], "version": u["version"], "family": fam, "source": "mine",
                        "description": desc, "kind": u["kind"]})
    return out


def _split(name: str) -> tuple[str, str | None]:
    if "@" in name:
        base, tag = name.split("@", 1)
        return base.strip(), tag.strip() or None
    return name.strip(), None


def get_class(name: str, store=None) -> type[Strategy]:
    base, tag = _split(name)
    is_user = store is not None and _safe_id(base) and userstore.kind(store, base) is not None
    if is_user:
        version = tag if tag and _VERSION.match(tag) else None
        return userstore.load_class(store, base, version)
    if base in BUILTINS:
        cls = BUILTINS[base]
        if tag and _VERSION.match(tag) and tag != cls.version:
            raise ValueError(f"library strategy {base} is version {cls.version}; {tag} is not available")
        return cls
    raise ValueError(f"unknown strategy {base!r}; see `stm strategies`")


def _safe_id(s: str) -> bool:
    return bool(re.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", s or ""))


def values_for(name: str, store=None, overrides: dict | None = None) -> tuple[type[Strategy], dict, str]:
    """Class, merged raw values and a run label for one strategy name (no composites)."""
    base, tag = _split(name)
    cls = get_class(name, store)
    values: dict[str, Any] = {}
    label = f"{base}@{cls.version}"
    is_user = store is not None and _safe_id(base) and userstore.kind(store, base) is not None
    if is_user:
        values.update(userstore.params_file(store, base)["values"])
    if tag and not _VERSION.match(tag):
        if store is None:
            raise ValueError(f"preset {name!r} needs the workspace")
        values.update(userstore.load_preset(store, base, tag))
        label = f"{base}@{tag}"
    if overrides:
        values.update(overrides)
    known = {p.name for p in cls.params}
    stale = [k for k in values if k not in known and not (overrides and k in overrides)]
    for k in stale:            # params.yaml / preset values for params the code no longer has
        log.warning("%s: ignoring param %r no longer declared by the strategy", base, k)
        values.pop(k)
    return cls, values, label


def create(name: str, params: dict[str, Any] | None = None, store=None) -> Strategy:
    """Instantiate a strategy (or a composite 'a+b'). Overrides go to every part that has the param;
    use 'part.param=value' to target one part of a composite."""
    parts = [p.strip() for p in name.split("+") if p.strip()]
    if not parts:
        raise ValueError("empty strategy name")
    params = dict(params or {})
    if len(parts) == 1:
        cls, values, label = values_for(parts[0], store, params)
        inst = cls(**values)
        inst.run_label = label
        return inst
    children = []
    used = set()
    for part in parts:
        base = _split(part)[0]
        cls = get_class(part, store)
        names = {p.name for p in cls.params}
        own = {}
        for k, v in params.items():
            if "." in k:
                who, pk = k.split(".", 1)
                if who == base:
                    own[pk] = v
                    used.add(k)
            elif k in names:
                own[k] = v
                used.add(k)
        c, values, label = values_for(part, store, own)
        child = c(**values)
        child.run_label = label
        children.append(child)
    unused = set(params) - used
    if unused:
        raise ParamError(f"parameter(s) not used by any part: {', '.join(sorted(unused))}")
    return CompositeStrategy(children)


class CompositeStrategy(Strategy):
    """Several strategies sharing one account; signals keep their part's id in the tag."""

    family = "composite"

    def __init__(self, children: list[Strategy]):
        self.children = children
        self.id = "+".join(c.id for c in children)
        self.version = "+".join(c.version for c in children)
        self.param_values = {f"{c.id}.{k}": v for c in children for k, v in c.param_values.items()}
        self.run_label = "+".join(getattr(c, "run_label", c.label) for c in children)
        self.description = "Composite: " + ", ".join(c.id for c in children)

    @property
    def label(self) -> str:
        return self.run_label

    def init(self, ctx):
        base = ctx.state
        base["_parts"] = [{} for _ in self.children]
        for child, st in zip(self.children, base["_parts"]):
            ctx.state = st
            child.init(ctx)
        ctx.state = base

    def on_bar(self, ctx):
        base = ctx.state
        out = []
        for child, st in zip(self.children, base["_parts"]):
            ctx.state = st
            try:
                for sig in child.on_bar(ctx) or []:
                    tag = getattr(sig, "tag", "")
                    out.append(_retag(sig, f"{child.id}:{tag}" if tag else child.id))
            finally:
                ctx.state = base
        return out


def _retag(sig, tag):
    from dataclasses import replace
    return replace(sig, tag=tag)


def describe(cls: type[Strategy]) -> dict:
    return {"id": cls.id, "version": cls.version, "family": cls.family, "description": cls.description,
            "params": [p.to_dict() for p in cls.params], "constraints": list(cls.constraints)}


def check(cls: type[Strategy], values: dict) -> list[str]:
    from stm.strategies.params import resolve
    return check_constraints(cls.constraints, resolve(cls.params, values))


__all__ = ["available", "get_class", "create", "values_for", "CompositeStrategy", "describe", "FAMILIES"]
