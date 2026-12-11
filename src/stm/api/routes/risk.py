"""Risk management subpanel: rule schema, profiles (versioned), edits, duplicate, reset."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from stm.api.deps import clean, guard, state
from stm.api.state import AppState

router = APIRouter(prefix="/api/risk", tags=["risk"])


class ProfileIn(BaseModel):
    rules: dict = Field(default_factory=dict)
    metrics: dict = Field(default_factory=dict)
    cfd: dict | None = None
    fx: dict | None = None
    description: str | None = None
    message: str = ""


class ChangesIn(BaseModel):
    changes: dict                   # {"rule.setting": value} or {"rule": {"setting": value}}
    message: str = ""
    source: str = "user"


class NameIn(BaseModel):
    new_name: str


@router.get("/schema")
@guard
def schema():
    from stm.engine.risk.profile import GROUPS, METRICS, RULES

    from stm.engine.risk.profile import CFD_DEFAULTS, CFD_LABELS, FX_DEFAULTS, FX_LABELS

    return {
        "cfd": {"defaults": CFD_DEFAULTS, "labels": CFD_LABELS}, "fx": {"defaults": FX_DEFAULTS, "labels": FX_LABELS},
        "groups": [{"key": k, "label": label, "rules": [r.key for r in RULES if r.group == k]} for k, label in GROUPS],
        "rules": [{"key": r.key, "group": r.group, "label": r.label, "hint": r.hint, "default_on": r.default_on,
                   "always_on": r.always_on, "params": [p.to_dict() for p in r.params]} for r in RULES],
        "metrics": [{"key": k, "label": label, "default": on, "hint": hint} for k, label, on, hint in METRICS],
        "pipeline": "circuit breakers → trade filters → size → caps → execution",
    }


@router.get("/profiles")
@guard
def profiles(s: AppState = Depends(state)):
    from stm.engine.risk import store as rstore
    return rstore.list_profiles(s.store)


@router.get("/profiles/{name}")
@guard
def profile(name: str, s: AppState = Depends(state)):
    from stm.engine.risk import store as rstore

    p = rstore.load(s.store, name)
    d = p.to_dict()
    d["cfd"], d["fx"] = p.cfd, p.fx
    d.update({"label": p.label, "rules_on": p.rules_on, "rules_total": p.rules_total,
              "history": rstore.history(s.store, p.name)})
    return clean(d)


@router.put("/profiles/{name}")
@guard
def save(name: str, body: ProfileIn, s: AppState = Depends(state)):
    """Save the edited rules as a new version ("Save" on the Risk management screen)."""
    from stm.engine.risk import store as rstore
    from stm.engine.risk.profile import RiskProfile

    try:
        cur = rstore.load(s.store, name)
        base = cur.to_dict()
    except LookupError:
        base = RiskProfile(name=name, version="0.1").to_dict()
    for key, vals in body.rules.items():
        base["rules"].setdefault(key, {}).update(vals)
    base["metrics"].update(body.metrics)
    for k in ("cfd", "fx"):
        if getattr(body, k) is not None:
            base[k] = {**(base.get(k) or {}), **getattr(body, k)}
    if body.description is not None:
        base["description"] = body.description
    base["name"] = name
    p = rstore.save(s.store, RiskProfile.from_dict(base), message=body.message)
    s.store.log_activity(f"Saved risk profile {p.label}", source="user")
    return {"label": p.label, "rules_on": p.rules_on}


@router.patch("/profiles/{name}")
@guard
def change(name: str, body: ChangesIn, s: AppState = Depends(state)):
    """Apply {"rule.setting": value} changes and save a new version (MCP set_risk_profile)."""
    from stm.engine.risk import store as rstore

    p, lines = rstore.set_rules(s.store, name, body.changes, message=body.message)
    if lines:
        who = "Claude" if body.source == "claude" else "You"
        s.store.log_activity(f"{who} set {name}: " + "; ".join(lines) + f" → {p.label}", source=body.source)
    return {"label": p.label, "changes": lines}


@router.post("/profiles/{name}/duplicate")
@guard
def duplicate(name: str, body: NameIn, s: AppState = Depends(state)):
    from stm.engine.risk import store as rstore
    p = rstore.duplicate(s.store, name, body.new_name)
    return {"label": p.label}


@router.post("/profiles/{name}/reset")
@guard
def reset(name: str, s: AppState = Depends(state)):
    from stm.engine.risk import store as rstore
    rstore.reset(s.store, name)
    return {"reset": name}
