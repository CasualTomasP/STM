"""Holdout vault: market seeds locked away until a strategy's final verdict.

db/vault/vault.json holds, per preset, seeds drawn from the OS random source at
creation time. They are never listed in the UI / CLI and never used by other tests
(multiverse and friends skip them). Every opening is recorded (strategy, version,
params hash, time) and counted as an attempt for the Deflated Sharpe test.
Opening the vault more than once for the same strategy family downgrades the result.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from stm.robustness.common import FAIL, PASS, WATCH, TestResult, pct, record_trials, family_of
from stm.robustness.context import SuiteInput
from stm.workspace.fileio import locked, write_atomic


def _path(store) -> Path:
    return store.db_dir / "vault" / "vault.json"


def _read(store) -> dict:
    p = _path(store)
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:   # an empty dict here would unlock the seeds and reset the openings
        raise ValueError(f"{p} is damaged ({exc}); restore it from a backup") from None


def _write(store, data: dict) -> None:
    write_atomic(_path(store), json.dumps(data, indent=1))


def init(store, *, preset: str = "realistic", seeds: int = 20, symbols: int = 10, years: float = 10,
         timeframe: str = "1Day") -> dict:
    with locked(_path(store)):
        data = _read(store)
        vaults = data.setdefault("vaults", {})
        if preset in vaults:
            raise ValueError(f"a vault for preset {preset!r} already exists (seeds can't be replaced once locked)")
        vaults[preset] = {"created": _now(), "seeds": [secrets.randbelow(2 ** 31 - 2) + 1 for _ in range(seeds)],
                          "symbols": symbols, "years": years, "timeframe": timeframe}
        data.setdefault("log", [])
        _write(store, data)
    return status(store)


def locked_seeds(store) -> set[int]:
    if store is None:
        return set()
    out = set()
    for v in _read(store).get("vaults", {}).values():
        out.update(int(s) for s in v.get("seeds", []))
    return out


def status(store) -> dict:
    data = _read(store)
    out = {"vaults": {}, "openings": {}}
    for preset, v in data.get("vaults", {}).items():
        out["vaults"][preset] = {"seeds": len(v["seeds"]), "symbols": v["symbols"], "years": v["years"],
                                 "timeframe": v["timeframe"], "created": v["created"]}
    for e in data.get("log", []):
        out["openings"][e["family"]] = out["openings"].get(e["family"], 0) + 1
    out["log"] = data.get("log", [])[-50:]
    return out


def openings(store, strategy: str) -> int:
    fam = family_of(strategy)
    return sum(1 for e in _read(store).get("log", []) if e["family"] == fam)


def evaluate(si: SuiteInput, *, preset: str = "realistic", dev_median_cagr: float | None = None) -> TestResult:
    """Final verdict on the locked seeds. Records the opening before running."""
    t0 = time.perf_counter()
    params_hash = hashlib.sha1(json.dumps(si.params, sort_keys=True, default=str).encode()).hexdigest()[:10]
    with locked(_path(si.store)):
        data = _read(si.store)
        v = data.get("vaults", {}).get(preset)
        if v is None:
            return TestResult("vault", "Holdout vault", WATCH, f"no vault for preset {preset!r} (stm vault init)", {})
        prior = openings(si.store, si.strategy)
        data.setdefault("log", []).append({"time": _now(), "family": family_of(si.strategy), "strategy": si.strategy,
                                           "params_hash": params_hash, "params": si.params, "preset": preset})
        _write(si.store, data)
    record_trials(si.store, si.strategy, 1, "vault", f"opening {prior + 1}")
    spec = {"preset": preset, "symbols": v["symbols"], "years": v["years"], "timeframe": v["timeframe"]}
    res = si.run([si.job(market={**spec, "seed": int(s)}, tag=i) for i, s in enumerate(v["seeds"])], "holdout vault")
    ok = [r for r in res if r.ok]
    cagr = [r.metrics.get("cagr_pct") for r in ok]
    med = pct(cagr, 50) or 0.0
    share = float(np.mean([r.metrics["return_pct"] > 0 for r in ok])) if ok else 0.0
    if dev_median_cagr is not None and dev_median_cagr > 0:
        status_ = PASS if med > 0 and med >= 0.5 * dev_median_cagr else WATCH if med > 0 else FAIL
    else:
        status_ = PASS if med > 0 and share >= 0.6 else WATCH if med > 0 else FAIL
    note = ""
    failed = len(res) - len(ok)
    if failed:
        status_ = FAIL if not ok else WATCH if status_ == PASS else status_
        note = f" · {failed} of {len(res)} runs failed"
    if prior >= 1:
        status_ = {PASS: WATCH, WATCH: FAIL, FAIL: FAIL}[status_]
        note += f" · vault opened {prior + 1}× for this strategy: result downgraded"
    dev = f" vs development {dev_median_cagr:+.1f} %" if dev_median_cagr is not None else ""
    line = f"Vault median CAGR {med:+.1f} %{dev} · {share * 100:.0f} % of {len(ok)} locked markets profitable{note}"
    return TestResult("vault", "Holdout vault", status_, line,
                      {"median_cagr": med, "profitable_share": share, "openings": prior + 1, "markets": len(ok),
                       "per_market": [{k: r.metrics.get(k) for k in ("cagr_pct", "max_dd_pct", "sharpe")} for r in ok]},
                      time.perf_counter() - t0)


def _now() -> str:
    return datetime.now().replace(microsecond=0).isoformat(sep=" ")
