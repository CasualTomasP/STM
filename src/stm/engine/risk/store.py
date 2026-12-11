"""Risk profiles on disk: db/risk_profiles/<name>.yaml (+ history/<name>/<version>.yaml).

Built-in profiles (Conservative, Normal, Aggressive) are templates: saving an edit
of "Normal" writes db/risk_profiles/Normal.yaml as Normal@1.1, which then replaces the
built-in; `reset` deletes the saved copy and the built-in (1.0) applies again.
`name@version` loads a saved version from history.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import yaml

from stm.engine.risk.profile import BUILTIN_PROFILES, RiskProfile, builtin
from stm.strategies.params import ParamError
from stm.strategies.userstore import _vkey, bump
from stm.workspace.fileio import locked, read_text, write_atomic
from stm.workspace.store import Store, check_id

_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")


class ProfileNotFound(LookupError):
    pass


def _dir(store: Store) -> Path:
    return store.risk_profiles_dir


def _file(store: Store, name: str) -> Path:
    return _dir(store) / f"{check_id(name, 'risk profile name')}.yaml"


def _hist(store: Store, name: str) -> Path:
    return _dir(store) / "history" / check_id(name, "risk profile name")


def names(store: Store) -> list[str]:
    saved = sorted(p.stem for p in _dir(store).glob("*.yaml")) if _dir(store).is_dir() else []
    return list(BUILTIN_PROFILES) + [n for n in saved if n not in BUILTIN_PROFILES]


def list_profiles(store: Store) -> list[dict]:
    out = []
    for n in names(store):
        p = load(store, n)
        out.append({"name": n, "version": p.version, "label": p.label, "rules_on": p.rules_on,
                    "rules_total": p.rules_total, "builtin": n in BUILTIN_PROFILES,
                    "modified": n in BUILTIN_PROFILES and _file(store, n).is_file()})
    return out


def _read(path: Path) -> RiskProfile:
    data = yaml.safe_load(read_text(path)) or {}
    try:
        return RiskProfile.from_dict(data)
    except (ParamError, TypeError, ValueError) as exc:
        raise ParamError(f"{path.name}: {exc}") from None


def load(store: Store | None, ref: str) -> RiskProfile:
    """Profile by name or name@version."""
    name, _, version = ref.partition("@")
    name = name.strip()
    if store is not None and version:
        if name in BUILTIN_PROFILES and version == "1.0":
            return builtin(name)
        f = _hist(store, name) / f"{version}.yaml"
        if not f.is_file():
            raise ProfileNotFound(f"risk profile {name} has no version {version}; versions: "
                                  f"{', '.join(history(store, name)) or 'none'}")
        return _read(f)
    if store is not None and _file(store, name).is_file():
        return _read(_file(store, name))
    if name in BUILTIN_PROFILES:
        return builtin(name)
    raise ProfileNotFound(f"unknown risk profile {name!r}; profiles: {', '.join(names(store) if store else BUILTIN_PROFILES)}")


def save(store: Store, profile: RiskProfile, *, message: str = "") -> RiskProfile:
    """Save as a new version (the previous one stays in history)."""
    with locked(_file(store, profile.name)):
        return _save(store, profile, message)


def _save(store: Store, profile: RiskProfile, message: str) -> RiskProfile:
    if not _NAME.match(profile.name):
        raise ParamError("profile name: letters, digits, _ . - (start with a letter)")
    profile.validate()
    try:
        current = load(store, profile.name)
        new_version = bump(current.version)
    except ProfileNotFound:
        current, new_version = None, profile.version or "1.0"
    if current is not None and current.to_dict()["rules"] == profile.to_dict()["rules"] \
            and current.metrics == profile.metrics and current.cfd == profile.cfd and current.fx == profile.fx:
        return current
    p = profile.copy(version=new_version)
    _dir(store).mkdir(parents=True, exist_ok=True)
    data = p.to_dict()
    data["saved"] = datetime.now().replace(microsecond=0).isoformat(sep=" ")
    if message:
        data["message"] = message
    text = yaml.safe_dump(data, sort_keys=False)
    write_atomic(_file(store, p.name), text)
    h = _hist(store, p.name)
    h.mkdir(parents=True, exist_ok=True)
    if current is not None and not (h / f"{current.version}.yaml").exists():
        cd = current.to_dict()
        write_atomic(h / f"{current.version}.yaml", yaml.safe_dump(cd, sort_keys=False))
    write_atomic(h / f"{p.version}.yaml", text)
    return p


def set_rules(store: Store, name: str, changes: dict, *, message: str = "") -> tuple[RiskProfile, list[str]]:
    """Apply {"rule.setting": value} changes and save a new version (MCP set_risk_profile)."""
    p = load(store, name).copy()
    lines = p.apply(changes)
    if not lines:
        return p, []
    return save(store, p, message=message or "; ".join(lines)), lines


def duplicate(store: Store, source: str, new_name: str) -> RiskProfile:
    if not _NAME.match(new_name):
        raise ParamError("profile name: letters, digits, _ . - (start with a letter)")
    if new_name in names(store):
        raise ParamError(f"profile {new_name!r} already exists")
    p = load(store, source).copy(name=new_name, version="0.1", description=f"Copy of {source}")
    return save(store, p, message=f"duplicated from {source}")


def reset(store: Store, name: str) -> None:
    """Delete the saved copy (built-ins fall back to version 1.0)."""
    f = _file(store, name)
    if not f.is_file():
        raise ProfileNotFound(f"no saved copy of {name!r}")
    f.unlink()


def history(store: Store, name: str) -> list[str]:
    h = _hist(store, name)
    vs = [p.stem for p in h.glob("*.yaml")] if h.is_dir() else []
    if name in BUILTIN_PROFILES and "1.0" not in vs:
        vs.append("1.0")
    return sorted(vs, key=_vkey)
