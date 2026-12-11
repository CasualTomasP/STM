"""Strategy screen: list, files, versions, presets, validate / lookahead probe, save as."""

from __future__ import annotations

import inspect
import re

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from stm.api.deps import clean, guard, job_ref, state
from stm.api.state import AppState

router = APIRouter(prefix="/api/strategies", tags=["strategies"])


class NewIn(BaseModel):
    id: str
    kind: str = "python"          # python | yaml


class FileIn(BaseModel):
    content: str
    message: str = ""
    source: str = "user"          # user | claude


class PresetIn(BaseModel):
    label: str
    values: dict = Field(default_factory=dict)


class ParamsIn(BaseModel):
    params: dict = Field(default_factory=dict)


class SaveAsIn(BaseModel):
    new_id: str


class RestoreIn(BaseModel):
    version: str


@router.get("")
@guard
def list_strategies(s: AppState = Depends(state)):
    from stm.strategies import registry
    return registry.available(s.store)


@router.post("")
@guard
def new(body: NewIn, s: AppState = Depends(state)):
    from stm.strategies import userstore
    path = userstore.create(s.store, body.id, kind_=body.kind)
    s.store.log_activity(f"Created strategy {body.id}", source="user")
    return {"id": body.id, "file": path.name}


class DeleteIn(BaseModel):
    ids: list[str]
    delete_runs: bool = True


class IdsIn(BaseModel):
    ids: list[str]


@router.post("/delete-preview")
@guard
def delete_preview(body: IdsIn, s: AppState = Depends(state)):
    from stm.workspace import delete as dl
    return dl.preview_strategies(s.store, s.jobs, body.ids)


@router.post("/delete")
@guard
def delete(body: DeleteIn, s: AppState = Depends(state)):
    from stm.workspace import delete as dl

    out = dl.delete_strategies(s.store, s.jobs, body.ids, body.delete_runs)
    n, r = len(out["deleted"]), out["runs_deleted"]
    if n:
        s.store.log_activity(f"You deleted {n} strateg{'y' if n == 1 else 'ies'}"
                             + (f" and {r} run{'' if r == 1 else 's'}" if r else ""), source="user")
    return out


@router.get("/{name}")
@guard
def detail(name: str, s: AppState = Depends(state)):
    from stm.strategies import registry, userstore

    base = name.split("@", 1)[0]
    cls, values, label = registry.values_for(name, s.store)
    kind = userstore.kind(s.store, base)
    d = registry.describe(cls)
    d.update({
        "name": name, "label": label, "source": "mine" if kind else "library", "kind": kind or "python",
        "values": values, "presets": userstore.list_presets(s.store, base),
        "files": (["strategy.py" if kind == "python" else "strategy.yaml", "params.yaml"] if kind else ["strategy.py"]),
        "readonly": kind is None, "needs_intraday": getattr(cls, "needs_intraday", False),
    })
    if kind:
        meta = userstore.read_meta(s.store, base)
        d.update({"version": meta.get("version", cls.version), "saved": meta.get("saved"),
                  "history": userstore.history(s.store, base)})
    return clean(d)


@router.get("/{name}/files/{file}")
@guard
def read_file(name: str, file: str, s: AppState = Depends(state)):
    from stm.strategies import registry, userstore

    base = name.split("@", 1)[0]
    if userstore.kind(s.store, base):
        return {"file": file, "content": userstore.read_file(s.store, base, file), "readonly": False}
    cls = registry.get_class(base, s.store)
    if file != "strategy.py":
        raise HTTPException(404, f"library strategies have no {file}")
    return {"file": file, "content": _library_source(cls), "readonly": True}


def _library_source(cls) -> str:
    try:
        return inspect.getsource(cls)
    except (OSError, TypeError):
        return f"# source of {cls.id} is not available in this build\n"


@router.put("/{name}/files/{file}")
@guard
def save_file(name: str, file: str, body: FileIn, s: AppState = Depends(state)):
    from stm.strategies import userstore

    base = name.split("@", 1)[0]
    if not userstore.kind(s.store, base):
        raise HTTPException(400, "library strategies are read-only; use 'save as' to copy one to Mine")
    version = userstore.save_file(s.store, base, file, body.content, message=body.message, source=body.source)
    who = "Claude" if body.source == "claude" else "You"
    s.store.log_activity(f"{who} saved {base}/{file} (v{version})", source=body.source)
    return {"id": base, "file": file, "version": version}


@router.post("/{name}/restore")
@guard
def restore(name: str, body: RestoreIn, s: AppState = Depends(state)):
    from stm.strategies import userstore
    v = userstore.restore(s.store, name.split("@", 1)[0], body.version)
    return {"version": v}


@router.post("/{name}/save-as")
@guard
def save_as(name: str, body: SaveAsIn, s: AppState = Depends(state)):
    """Copy a (library or user) strategy to a new user strategy."""
    from stm.strategies import registry, userstore

    base = name.split("@", 1)[0]
    kind = userstore.kind(s.store, base)
    if kind:
        content = userstore.read_file(s.store, base, userstore.code_file(s.store, base).name)
        if kind == "yaml":
            content = re.sub(r"(?m)^id:\s*.*$", f"id: {body.new_id}", content, count=1)
        else:
            content = re.sub(r"""(id\s*=\s*["'])[^"']+(["'])""", rf"\g<1>{body.new_id}\g<2>", content, count=1)
    else:
        cls = registry.get_class(base, s.store)
        src = _library_source(cls)
        src = re.sub(r'(id,\s*version,\s*family\s*=\s*")[^"]+(")', rf"\g<1>{body.new_id}\g<2>", src, count=1)
        src = re.sub(r'(\bid\s*=\s*")[^"]+(")', rf"\g<1>{body.new_id}\g<2>", src, count=1)
        content = ("import math\n\nimport numpy as np\n\n"
                   "from stm import Strategy, Int, Float, Bool, Choice, Long, Short, Close, Add, UpdateStop\n"
                   "from stm.strategies.library._common import Simple, stop_params, rank_once, top_n, ret_over, realized\n"
                   f"\n# copied from library strategy {cls.id}@{cls.version}\n\n\n" + src)
        kind = "python"
    userstore.create(s.store, body.new_id, kind_=kind, content=content)
    s.store.log_activity(f"Saved {base} as {body.new_id}", source="user")
    return {"id": body.new_id}


@router.post("/{name}/validate")
@guard
def validate(name: str, body: ParamsIn | None = None, s: AppState = Depends(state)):
    return job_ref(s.jobs.submit("validate", f"Validate {name}", _checker(s, "validate", name, body), name))


@router.post("/{name}/probe")
@guard
def probe(name: str, body: ParamsIn | None = None, s: AppState = Depends(state)):
    return job_ref(s.jobs.submit("probe", f"Lookahead probe {name}", _checker(s, "probe", name, body), name))


def _checker(s: AppState, kind: str, name: str, body):
    from stm.strategies import userstore, validate as val

    params = (body.params if body else None) or None

    def work(ctx):
        ctx.progress(0.1, f"{kind} {name}")
        base = name.split("+")[0].split("@", 1)[0]
        if userstore.kind(s.store, base):
            rep = val.run_isolated(kind, name, s.home, params, timeout=300 if kind == "probe" else 120)
        elif kind == "validate":
            rep = val.validate(name, s.store, params)
        else:
            rep = val.lookahead_probe(name, s.store, params)
        return rep.to_dict()

    return work


@router.get("/{name}/presets")
@guard
def presets(name: str, s: AppState = Depends(state)):
    from stm.strategies import userstore
    base = name.split("@", 1)[0]
    return [{"label": p, "values": userstore.load_preset(s.store, base, p)} for p in userstore.list_presets(s.store, base)]


@router.post("/{name}/presets")
@guard
def save_preset(name: str, body: PresetIn, s: AppState = Depends(state)):
    from stm.strategies import registry, userstore
    base = name.split("@", 1)[0]
    cls = registry.get_class(base, s.store)
    userstore.save_preset(s.store, base, body.label, body.values, cls)
    return {"preset": f"{base}@{body.label}"}


@router.delete("/{name}/presets/{label}")
@guard
def delete_preset(name: str, label: str, s: AppState = Depends(state)):
    from stm.strategies import userstore
    userstore.delete_preset(s.store, name.split("@", 1)[0], label)
    return {"deleted": label}


class ExportIn(BaseModel):
    format: str = "zip"               # zip (Python package, read by Perun) | bundle (.stm.json)
    preset: str | None = None
    include_risk: bool = True
    include_report: bool = True
    include_run_log: bool = False
    profile: str = "Normal"
    timeframe: str | None = None      # the bot's bar size; None = the strategy's latest run, else 1Day


@router.post("/{name}/export")
@guard
def export(name: str, body: ExportIn, s: AppState = Depends(state)):
    from stm.workspace import export as ex

    opts = ex.ExportOptions(format=body.format, preset=body.preset or None, include_risk=body.include_risk,
                            include_report=body.include_report, include_run_log=body.include_run_log,
                            profile=body.profile, timeframe=body.timeframe or None)
    try:
        path = ex.export(s.store, name.split("@", 1)[0], opts)
    except ex.ExportError as exc:
        raise HTTPException(400, str(exc)) from None
    return {"file": path.name, "path": str(path), "folder": str(path.parent)}


class ImportIn(BaseModel):
    path: str
    new_id: str | None = None


@router.post("/import")
@guard
def import_export(body: ImportIn, s: AppState = Depends(state)):
    from pathlib import Path as _P

    from stm.workspace import export as ex
    try:
        sid = ex.import_bundle(s.store, _P(body.path), body.new_id)
    except ex.ExportError as exc:
        raise HTTPException(400, str(exc)) from None
    s.store.log_activity(f"Imported strategy {sid}", source="user")
    return {"id": sid}
