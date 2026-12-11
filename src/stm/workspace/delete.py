"""Delete strategies and runs (user data, permanent). The server re-checks every id: library ids are refused,
a strategy with a queued or running job is skipped, a missing id counts as already deleted."""

from __future__ import annotations

import json
import shutil

from stm.workspace import runlog
from stm.workspace.fileio import locked, write_atomic
from stm.workspace.store import Store, StoreError


def base_ids(label: str) -> set[str]:
    return {p.split("@", 1)[0].strip() for p in label.split("+") if p.strip()}


def running_strategies(jobs) -> set[str]:
    """Strategy ids on queued / running jobs (`Job.strategy`)."""
    return {b for j in jobs.list() if j.status in ("queued", "running") for b in base_ids(j.strategy)}


def runs_of(store: Store, sid: str) -> list[str]:
    """Run ids of single-strategy runs of `sid` (combined 'a+b' runs are not claimed by either)."""
    return [r["run_id"] for r in runlog.read_rows(store.run_log_path) if base_ids(r["strategy"]) == {sid}]


def _kind(store: Store, sid: str) -> str:
    """mine | library | gone."""
    from stm.strategies import registry, userstore
    if userstore.kind(store, sid):
        return "mine"
    return "library" if sid in registry.BUILTINS else "gone"


def preview_strategies(store: Store, jobs, ids: list[str]) -> dict:
    from stm.strategies import userstore
    busy = running_strategies(jobs)
    items = []
    for sid in ids:
        k = _kind(store, sid)
        meta = userstore.read_meta(store, sid) if k == "mine" else {}
        items.append({"id": sid, "kind": k, "version": meta.get("version", ""),
                      "versions": len(userstore.history(store, sid)) if k == "mine" else 0,
                      "runs": len(runs_of(store, sid)) if k != "library" else 0, "running": sid in busy})
    return {"items": items}


def _drop_trials(store: Store, sid: str) -> None:
    from stm.robustness.common import _trials_path, family_of
    path = _trials_path(store)
    if not path.is_file():
        return
    with locked(path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.pop(family_of(sid), None) is not None:
            write_atomic(path, json.dumps(data, indent=1))


def delete_runs(store: Store, ids: list[str]) -> dict:
    """Run folder first, log rows after (all that went), so a failure leaves a row, never a row-less folder."""
    deleted, failed = [], []
    for rid in ids:
        try:
            d = store.run_dir(rid)
            if d.is_dir():
                shutil.rmtree(d)
            deleted.append(rid)
        except (StoreError, OSError) as exc:
            failed.append({"id": rid, "reason": str(exc)})
    if deleted:
        gone = set(deleted)
        with locked(store.run_log_path):
            rows = [r for r in runlog.read_rows(store.run_log_path) if r["run_id"] not in gone]
            runlog._write_rows(store.run_log_path, rows)
    return {"deleted": deleted, "failed": failed, "skipped_running": []}


def delete_strategies(store: Store, jobs, ids: list[str], delete_runs_too: bool = True) -> dict:
    busy = running_strategies(jobs)
    deleted, failed, skipped, n_runs = [], [], [], 0
    for sid in ids:
        try:
            k = _kind(store, sid)
            if k == "library":
                failed.append({"id": sid, "reason": "library strategies are read-only"})
            elif sid in busy:
                skipped.append(sid)
            else:
                if delete_runs_too:
                    r = delete_runs(store, runs_of(store, sid))
                    if r["failed"]:
                        failed.append({"id": sid, "reason": f"run {r['failed'][0]['id']}: {r['failed'][0]['reason']}"})
                        continue
                    n_runs += len(r["deleted"])
                    _drop_trials(store, sid)
                if store.strategy_dir(sid).is_dir():
                    shutil.rmtree(store.strategy_dir(sid))   # last: a failure leaves a loadable strategy
                deleted.append(sid)
        except (StoreError, OSError, ValueError) as exc:
            failed.append({"id": sid, "reason": str(exc)})
    return {"deleted": deleted, "failed": failed, "skipped_running": skipped, "runs_deleted": n_runs}
