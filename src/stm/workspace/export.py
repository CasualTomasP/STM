"""Strategy export for the paper-trading integration (the formats are a contract, see docs/knowledge.md section 17).

  bundle  <id>@<label>_<time>.stm.json   one JSON document: code, param specs, frozen values,
                                         metadata, hashes, optional risk profile / robustness / run log,
                                         and a reproduce block (reference backtest + expected KPIs)
  zip     <id>@<label>_<time>.zip        Python package: strategy code, params.yaml, risk_profile.yaml,
                                         manifest.json, README.md and stm_runtime/ (a minimal runtime
                                         vendored from this app, so it runs without the app)

Both land in exports/strategy/. `verify` reloads an export and re-runs the reference backtest.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import json
import logging
import re
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime
from importlib import resources
from pathlib import Path

import yaml

from stm import __version__

log = logging.getLogger(__name__)
FORMAT = "stm.bundle"
FORMAT_VERSION = 1
RUNTIME_VERSION = 4        # manifest.runtime_version: 4 = no regime detector / filter in the runtime; 3 = ctx.universe / rank_once in the runtime; 2 = TradingView-aligned indicators (M2); missing / 1 = older maths
REFERENCE_MARKET = {"preset": "realistic", "symbols": 3, "years": 5, "seed": 20240601, "timeframe": "1Day",
                    "start": "2015-01-02"}


class ExportError(ValueError):
    pass


def _sha(text: str | bytes) -> str:
    b = text.encode("utf-8") if isinstance(text, str) else text
    return hashlib.sha256(b).hexdigest()


def _now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


# -- collecting the strategy ---------------------------------------------------------------

LIB_HEADER = ("import math\nimport zlib\n\nimport numpy as np\n\n"
              "from stm import Strategy, Int, Float, Bool, Choice, Long, Short, Close, Add, UpdateStop\n"
              "from stm.strategies.library._common import Simple, stop_params, rank_once, top_n, ret_over, realized\n\n\n")


def _strategy_files(store, sid: str) -> tuple[str, dict[str, str], bool]:
    """(kind, {file: text}, is_library) for a user or library strategy."""
    from stm.strategies import registry, userstore

    kind = userstore.kind(store, sid)
    if kind:
        code = userstore.code_file(store, sid)
        return kind, {code.name: code.read_text(encoding="utf-8")}, False
    cls = registry.get_class(sid, store)
    try:
        src = inspect.getsource(cls)
    except (OSError, TypeError) as exc:
        raise ExportError(f"source of library strategy {sid} is not available in this build") from exc
    return "python", {"strategy.py": LIB_HEADER + _module_deps(cls) + src}, True


def _module_deps(cls) -> str:
    """Source of the module-level constants / functions the class uses (recursively), in module order."""
    mod_src = inspect.getsource(sys.modules[cls.__module__])
    tree = ast.parse(mod_src)
    defs: dict[str, ast.stmt] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            defs[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                if isinstance(t, ast.Name):
                    defs[t.id] = node
    own = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls.__name__)
    need: dict[int, ast.stmt] = {}
    todo = [own]
    while todo:
        for n in ast.walk(todo.pop()):
            if isinstance(n, ast.Name) and n.id in defs and id(defs[n.id]) not in need:
                need[id(defs[n.id])] = defs[n.id]
                todo.append(defs[n.id])
    # shortcut: decorators on helper functions are not copied, upgrade if a library helper gets one
    return "".join(ast.get_source_segment(mod_src, n) + "\n\n\n" for n in tree.body if id(n) in need)


@dataclass
class ExportOptions:
    format: str = "zip"                    # zip (read by Perun) | bundle
    preset: str | None = None              # freeze a saved preset instead of the current params
    include_risk: bool = True
    include_report: bool = True
    include_run_log: bool = False
    profile: str = "Normal"
    reference: bool = True                 # run the reference backtest for the reproduce block
    timeframe: str | None = None           # the bot's bar size; None = the strategy's latest run, else 1Day


def _last_run_timeframe(store, sid: str) -> str | None:
    """Timeframe of the strategy's most recent run (from the run's config.json), if known."""
    from stm.robustness.common import family_of
    from stm.workspace import runlog, runs

    for row in reversed(runlog.read_rows(store.run_log_path)):
        if family_of(row["strategy"]) == sid:
            try:
                return runs.load_config(store, row["run_id"]).get("market_spec", {}).get("timeframe")
            except (runs.RunNotFound, OSError, ValueError):
                continue
    return None


DEFAULT_SESSION = {"id": "us", "tz": "America/New_York", "shift_hours": 0, "close_min": 960, "days_per_year": 252}


def _last_run_market_meta(store, sid: str) -> dict | None:
    """Meta of the market of the strategy's most recent run (real markets carry their session), if known."""
    from stm.generator import storage
    from stm.robustness.common import family_of
    from stm.workspace import runlog, runs

    for row in reversed(runlog.read_rows(store.run_log_path)):
        if family_of(row["strategy"]) == sid:
            try:
                return storage.load_meta(store, runs.load_config(store, row["run_id"])["market_id"])
            except (runs.RunNotFound, storage.MarketNotFound, OSError, ValueError, KeyError):
                continue
    return None


def _last_run_decision(store, sid: str) -> dict:
    """How the strategy's latest run decided: {intrabar, substep, mode} (the manifest `decision` block, additive)."""
    from stm.generator import storage
    from stm.robustness.common import family_of
    from stm.workspace import runlog, runs

    out = {"intrabar": False, "substep": None, "mode": "per_second"}
    for row in reversed(runlog.read_rows(store.run_log_path)):
        if family_of(row["strategy"]) != sid:
            continue
        try:
            conf = runs.load_config(store, row["run_id"])
            rc = conf.get("run_config") or {}
            out.update(intrabar=bool(rc.get("intrabar")), mode=rc.get("decision_mode") or "per_second")
            if out["intrabar"]:
                meta = storage.load_meta(store, conf["market_id"])
                real = meta.get("kind") == "real"
                out["substep"] = ("trades" if rc.get("used_ticks") else
                                  (meta.get("subbars") or {}).get("substep") if real and meta.get("subbars") else
                                  "bridge" if not real and any(storage._market_dir(store, conf["market_id"]).glob("subbars_*.parquet")) else "ohlc4")
                if out["substep"] is None:
                    out["substep"] = "ohlc4"
        except (runs.RunNotFound, storage.MarketNotFound, OSError, ValueError, KeyError):
            continue
        break
    return out


def periods_per_year(timeframe: str) -> float:
    """Bars per year as the engine computes it for a generated market (trading days x bars per day)."""
    from stm.generator import candles

    return float(candles.TRADING_DAYS * candles.session_layout(timeframe).bars_per_day)


def build_manifest(store, sid: str, opts: ExportOptions) -> tuple[dict, dict[str, str]]:
    from stm.engine.risk import store as rstore
    from stm.strategies import registry, userstore
    from stm.strategies.params import check_constraints, resolve

    sid = sid.split("@", 1)[0]
    timeframe = opts.timeframe or _last_run_timeframe(store, sid) or "1Day"
    try:
        ppy = periods_per_year(timeframe)
    except ValueError as exc:
        raise ExportError(str(exc)) from None
    mkt = _last_run_market_meta(store, sid) or {}
    session = {k: (mkt.get("session") or DEFAULT_SESSION).get(k, v) for k, v in DEFAULT_SESSION.items()}
    if mkt.get("timeframe") == timeframe and mkt.get("bars_per_year"):
        ppy = float(mkt["bars_per_year"])             # a real market: its own days per year
    name = f"{sid}@{opts.preset}" if opts.preset else sid
    cls, values, label = registry.values_for(name, store)
    frozen = resolve(cls.params, values)
    bad = check_constraints(cls.constraints, frozen)
    if bad:
        raise ExportError("constraint violated by the frozen values: " + "; ".join(bad))
    kind, files, is_lib = _strategy_files(store, sid)
    version = userstore.read_meta(store, sid).get("version", cls.version) if not is_lib else cls.version
    freeze_label = f"{sid}@{opts.preset}" if opts.preset else f"{sid}@{version}"
    manifest: dict = {
        "format": FORMAT, "format_version": FORMAT_VERSION, "runtime_version": RUNTIME_VERSION, "created": _now(),
        "app": f"StrategyTestMockUp {__version__}",
        "strategy": {"id": sid, "version": version, "frozen_as": freeze_label, "preset": opts.preset,
                     "kind": kind, "family": cls.family, "description": cls.description, "library": is_lib,
                     "class_name": cls.__name__ if kind == "python" else None,
                     "entry_file": next(iter(files))},
        "timeframe": timeframe, "periods_per_year": ppy, "market": {"session": session},
        "decision": _last_run_decision(store, sid),
        "params": {"spec": [p.to_dict() for p in cls.params], "values": frozen, "constraints": list(cls.constraints)},
        "hashes": {f: _sha(t) for f, t in files.items()},
    }
    if opts.include_risk:
        prof = rstore.load(store, opts.profile)
        manifest["risk"] = {"profile": prof.to_dict(), "label": prof.label,
                            "account": {"starting_capital": None, "currency": None}}
    if getattr(cls, "needs_intraday", False) and timeframe == "1Day":
        manifest["warnings"] = [f"{sid} needs an intraday market (1Hour or shorter); at {timeframe} it does nothing"]
        log.warning("export %s: %s", sid, manifest["warnings"][0])
    from stm.robustness.suite import list_saved
    if opts.include_report:
        rb = [r for r in list_saved(store) if r["strategy"].split("@", 1)[0] == sid]
        if rb:
            d = store.db_dir / "robustness" / rb[-1]["id"]
            summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
            manifest["robustness"] = {"id": rb[-1]["id"], "verdict": summary["verdict"],
                                      "scorecard": [{k: r[k] for k in ("name", "status", "result")} for r in summary["results"]],
                                      "created": summary["meta"]["created"]}
            rep = d / "report.html"
            if rep.is_file():
                files["robustness_report.html"] = rep.read_text(encoding="utf-8")
                manifest["hashes"]["robustness_report.html"] = _sha(files["robustness_report.html"])
    if opts.include_run_log:
        from stm.robustness.common import family_of
        from stm.workspace import runlog
        manifest["run_log"] = [r for r in runlog.read_rows(store.run_log_path) if family_of(r["strategy"]) == sid]
    return manifest, files


def reference_backtest(store, manifest: dict, files: dict[str, str], strategy=None) -> dict:
    """Backtest on a deterministic generated market (regenerated anywhere from its spec)."""
    from stm.analytics.metrics import equity_metrics
    from stm.engine.risk.profile import RiskProfile, builtin
    from stm.engine.runner import RunConfig, run_backtest
    from stm.generator import MarketSpec, generate

    if strategy is None:
        strategy = instantiate(manifest, files)
    prof = RiskProfile.from_dict(manifest["risk"]["profile"]) if manifest.get("risk") else builtin("Normal")
    spec = MarketSpec(**REFERENCE_MARKET)
    mkt = generate(spec, store)
    res = run_backtest(mkt, strategy, prof, RunConfig(capital=10_000.0))
    eq = equity_metrics(res.equity, 10_000.0, res.bars_per_year)
    return {"bars_per_year": res.bars_per_year, "market": dict(REFERENCE_MARKET), "market_id": mkt.id, "profile": prof.label, "capital": 10_000.0,
            "expected": {"end_equity": round(eq["end_equity"], 6), "trades": int(len(res.trades)),
                         "max_drawdown_pct": round(eq["max_drawdown_pct"], 6),
                         "fees": round(float(res.config["fees_paid"]), 6)}}


def instantiate(manifest: dict, files: dict[str, str]):
    """Strategy instance from exported code + frozen values (in this app)."""
    from stm.strategies import dsl
    from stm.strategies.userstore import load_python

    st = manifest["strategy"]
    code = files[st["entry_file"]]
    if st["kind"] == "yaml":
        cls = dsl.load(code, origin=st["entry_file"])
    else:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "strategy.py"
            p.write_text(code, encoding="utf-8")
            cls = load_python(p, st["id"])
    inst = cls(**manifest["params"]["values"])
    inst.run_label = st["frozen_as"]
    return inst


# -- writing --------------------------------------------------------------------------------

def export(store, sid: str, opts: ExportOptions) -> Path:
    if opts.format not in ("bundle", "zip"):
        raise ExportError("format must be bundle or zip")
    manifest, files = build_manifest(store, sid, opts)
    if opts.reference:
        manifest["reproduce"] = reference_backtest(store, manifest, files)
        manifest["reproduce"].pop("bars_per_year")     # the reference market is daily; the bot's value is in the manifest
    out_dir = store.export_dir("strategy")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    label = manifest["strategy"]["frozen_as"].replace(" ", "_")
    ext = ".stm.json" if opts.format == "bundle" else ".zip"
    base = out_dir / f"{label}_{stamp}"
    path = base.with_name(base.name + ext)
    n = 1
    while path.exists():   # same second, same strategy: do not overwrite the earlier export
        n += 1
        path = base.with_name(f"{base.name}_{n}{ext}")
    if opts.format == "bundle":
        doc = dict(manifest)
        doc["files"] = {f: t for f, t in files.items()}
        doc["integrity"] = _sha(json.dumps({k: v for k, v in doc.items() if k != "integrity"}, sort_keys=True,
                                           ensure_ascii=False))
        path.write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    else:
        _write_zip(path, manifest, files, opts)
    _mark_run_log(store, manifest, path)
    try:
        store.log_activity(f"Exported {manifest['strategy']['frozen_as']} as {path.name}", source="user")
    except OSError:
        pass
    return path


def _mark_run_log(store, manifest: dict, path: Path) -> None:
    """The run log's Export column marks runs of the exported strategy version / preset."""
    from stm.workspace import runlog

    st = manifest["strategy"]
    labels = {st["frozen_as"], f"{st['id']}@{st['version']}"} if not st["preset"] else {st["frozen_as"]}
    for row in runlog.read_rows(store.run_log_path):
        if row["strategy"] in labels:
            try:
                runlog.update_row(store.run_log_path, row["run_id"], export_status=f"exported {path.suffix.lstrip('.')}")
            except runlog.RunLogError:
                pass


# -- zip package with stm_runtime ------------------------------------------------------------

RUNTIME_MODULES = {
    # app module -> path inside stm_runtime/
    "stm.strategies.base": "base.py",
    "stm.strategies.params": "params.py",
    "stm.strategies.signals": "signals.py",
    "stm.strategies.expr": "expr.py",
    "stm.strategies.dsl": "dsl.py",
    "stm.strategies.library._common": "library_common.py",
    "stm.indicators": "indicators/__init__.py",
    "stm.indicators._core": "indicators/_core.py",
    "stm.indicators.trend": "indicators/trend.py",
    "stm.indicators.momentum": "indicators/momentum.py",
    "stm.indicators.volatility": "indicators/volatility.py",
    "stm.indicators.volume": "indicators/volume.py",
    "stm.indicators.levels": "indicators/levels.py",
    "stm.indicators.statistical": "indicators/statistical.py",
}
RISK_MODULES = {"stm.engine.risk.profile": "risk/profile.py", "stm.engine.risk.pipeline": "risk/pipeline.py"}
IMPORT_MAP = [
    ("stm.strategies.library._common", "stm_runtime.library_common"),
    ("stm.engine.risk", "stm_runtime.risk"),
    ("stm.strategies", "stm_runtime"),
    ("stm.indicators", "stm_runtime.indicators"),
]


def rewrite_imports(src: str) -> str:
    for old, new in IMPORT_MAP:
        src = re.sub(rf"\b{re.escape(old)}\b", new, src)
    src = re.sub(r"(?m)^(\s*)from stm import ", r"\1from stm_runtime import ", src)
    return src


def _module_source(mod: str) -> str:
    parts = mod.split(".")
    if mod == "stm.indicators":
        return resources.files("stm").joinpath("indicators", "__init__.py").read_text(encoding="utf-8")
    return resources.files("stm").joinpath(*parts[1:-1], parts[-1] + ".py").read_text(encoding="utf-8")


def _runtime_file(name: str) -> str:
    return resources.files("stm").joinpath("workspace", "runtime", name).read_text(encoding="utf-8")


def _stm_import(text: str) -> str | None:
    """First `stm` module the source imports, or None."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else             [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level else []
        for n in names:
            if n == "stm" or n.startswith("stm."):
                return n
    return None


def _write_zip(path: Path, manifest: dict, files: dict[str, str], opts: ExportOptions) -> None:
    sid = manifest["strategy"]["id"]
    root = sid
    man = copy.deepcopy(manifest)
    man["layout"] = {"code": manifest["strategy"]["entry_file"], "params": "params.yaml",
                     "risk_profile": "risk_profile.yaml" if manifest.get("risk") else None, "runtime": "stm_runtime/"}
    out: dict[str, str] = {}                         # path inside the package -> text
    for f, text in files.items():
        out[f] = rewrite_imports(text) if f.endswith(".py") else text
    out["params.yaml"] = yaml.safe_dump({"strategy": manifest["strategy"]["frozen_as"],
                                         "values": manifest["params"]["values"]}, sort_keys=False)
    if manifest.get("risk"):
        out["risk_profile.yaml"] = yaml.safe_dump(manifest["risk"]["profile"], sort_keys=False)
    modules = dict(RUNTIME_MODULES)
    if manifest.get("risk"):
        modules.update(RISK_MODULES)
    for mod, rel in modules.items():
        out[f"stm_runtime/{rel}"] = rewrite_imports(_module_source(mod))
    if manifest.get("risk"):
        out["stm_runtime/risk/__init__.py"] = '"""Risk profile + rule pipeline (vendored)."""\n'
    out["stm_runtime/__init__.py"] = _runtime_file("init.py").replace("{version}", __version__)
    out["stm_runtime/run.py"] = _runtime_file("run.py")
    for name, text in out.items():
        mod = _stm_import(text) if name.endswith(".py") else None
        if mod:
            raise ExportError(f"{name} imports {mod}, which the exported package does not contain")
    for name, text in out.items():
        man["hashes"][name] = _sha(text)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, text in out.items():
            z.writestr(f"{root}/{name}", text)
        z.writestr(f"{root}/README.md", _readme(manifest))
        z.writestr(f"{root}/manifest.json", json.dumps(man, indent=1, default=str))


def _readme(m: dict) -> str:
    st = m["strategy"]
    vals = "\n".join(f"- `{k}` = {v}" for k, v in m["params"]["values"].items())
    rep = m.get("reproduce", {}).get("expected")
    return f"""# {st['frozen_as']}

Exported from StrategyTestMockUp ({m['app']}) on {m['created']}. {st['description']}

## Frozen parameters
{vals or '(none)'}

## Use

```python
import sys; sys.path.insert(0, "{st['id']}")      # this folder
import stm_runtime
strategy = stm_runtime.load()
runner = stm_runtime.Runner(strategy)
for s in runner.signals({{"AAPL": bars}}, positions={{"AAPL": 0}}, equity=10_000):
    print(s)    # {{"type": "Long", "symbol": "AAPL", "stop": ..., "tag": ...}}
```

Needs Python 3.11+, numpy, pandas, pyyaml. Signals are computed on bar close and are meant to be
executed at the next bar's open (the app's fill rule). Position sizing: risk_profile.yaml
(`stm_runtime.risk` has the same rule pipeline as the app).

## Reproduce
Reference backtest (generated market {m.get('reproduce', {}).get('market', {})}): {rep}.
Check with `stm strategy verify <this zip>` in StrategyTestMockUp.
"""


# -- reading, import, verify ---------------------------------------------------------------------

def read(path: Path) -> tuple[dict, dict[str, str], str]:
    """(manifest, files, kind) of a bundle or zip; checks format and hashes."""
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            man_name = next((n for n in names if n.endswith("/manifest.json") and n.count("/") == 1), None)
            if not man_name:
                raise ExportError("not a StrategyTestMockUp package (manifest.json missing)")
            root = man_name.split("/")[0]
            manifest = json.loads(z.read(man_name))
            entry = manifest["strategy"]["entry_file"]
            files = {entry: z.read(f"{root}/{entry}").decode("utf-8")}
        kind = "zip"
    else:
        doc = json.loads(path.read_text(encoding="utf-8"))
        files = doc.pop("files", {})
        integrity = doc.pop("integrity", None)
        manifest = doc
        if integrity and integrity != _sha(json.dumps({**manifest, "files": files}, sort_keys=True, ensure_ascii=False)):
            raise ExportError("bundle integrity check failed (the file was modified)")
        kind = "bundle"
    if manifest.get("format") != FORMAT:
        raise ExportError(f"unknown format {manifest.get('format')!r}")
    if manifest.get("format_version", 0) > FORMAT_VERSION:
        raise ExportError(f"format_version {manifest['format_version']} is newer than this app supports")
    for f, text in files.items():
        want = manifest.get("hashes", {}).get(f)
        if want and want != _sha(text):
            raise ExportError(f"hash mismatch for {f}")
    return manifest, files, kind


def import_bundle(store, path: Path, new_id: str | None = None) -> str:
    """Create a user strategy (and a preset with the frozen values) from an export."""
    from stm.strategies import registry, userstore

    manifest, files, kind = read(path)
    st = manifest["strategy"]
    sid = new_id or st["id"]
    code = files[st["entry_file"]]
    if kind == "zip" and st["entry_file"].endswith(".py"):
        code = code.replace("from stm_runtime.library_common import", "from stm.strategies.library._common import")
        code = re.sub(r"(?m)^(\s*)from stm_runtime import ", r"\1from stm import ", code)
    if sid != st["id"]:
        code = re.sub(r"""(\bid\s*[:=]\s*["']?)""" + re.escape(st["id"]) + r"""(["']?)""", rf"\g<1>{sid}\g<2>", code, count=1)
    userstore.create(store, sid, kind_=st["kind"], content=code)
    cls = registry.get_class(sid, store)
    userstore.save_preset(store, sid, "imported", manifest["params"]["values"], cls)
    return sid


def verify(store, path: Path) -> dict:
    """Reload an export and re-run its reference backtest; compare with the recorded KPIs."""
    manifest, files, kind = read(path)
    rep = manifest.get("reproduce")
    if not rep:
        raise ExportError("this export has no reproduce block")
    with tempfile.TemporaryDirectory(prefix="stm_verify_", ignore_cleanup_errors=True) as tmp:
        strategy = _strategy_from_zip(path, manifest, tmp) if kind == "zip" else instantiate(manifest, files)
        got = reference_backtest(store, manifest, files, strategy=strategy)["expected"]
    want = rep["expected"]
    diffs = {k: (want[k], got[k]) for k in want if abs(float(want[k]) - float(got[k])) > 1e-6}
    return {"ok": not diffs, "kind": kind, "strategy": manifest["strategy"]["frozen_as"], "expected": want, "got": got,
            "differences": diffs}


def _strategy_from_zip(path: Path, manifest: dict, tmp: str):
    """Load the strategy through the zip's own vendored stm_runtime (extracted to tmp) and adapt its signals."""
    import importlib

    from stm.strategies import signals as app_signals

    with zipfile.ZipFile(path) as z:
        z.extractall(tmp)
    root = Path(tmp) / manifest["strategy"]["id"]
    for name in [n for n in sys.modules if n == "stm_runtime" or n.startswith("stm_runtime.")]:
        del sys.modules[name]
    sys.path.insert(0, str(root))
    try:
        rt = importlib.import_module("stm_runtime")
        inner = rt.load(root)
    finally:
        sys.path.remove(str(root))

    class Adapter:
        """Duck-typed strategy for the app's engine: converts runtime signals to app signals."""

        def __init__(self, s):
            self.s = s
            self.id, self.version = s.id, s.version
            self.param_values = s.param_values
            self.run_label = self.label = getattr(s, "run_label", s.id)
            self.family = getattr(s, "family", "other")

        def init(self, ctx):
            self.s.init(ctx)

        def on_bar(self, ctx):
            out = []
            for sig in self.s.on_bar(ctx) or []:
                from dataclasses import asdict
                cls = getattr(app_signals, type(sig).__name__)
                out.append(cls(**asdict(sig)))
            return out

    return Adapter(inner)


def schema() -> dict:
    """JSON Schema of the bundle (docs/knowledge.md section 17)."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://strategytestmockup.local/schema/stm.bundle.v1.json",
        "title": "StrategyTestMockUp strategy bundle (.stm.json)", "type": "object",
        "required": ["format", "format_version", "created", "app", "strategy", "params", "hashes", "files"],
        "properties": {
            "format": {"const": FORMAT}, "format_version": {"const": FORMAT_VERSION},
            "created": {"type": "string", "format": "date-time"}, "app": {"type": "string"},
            "strategy": {"type": "object", "required": ["id", "version", "frozen_as", "kind", "entry_file"],
                         "properties": {"id": {"type": "string", "pattern": "^[a-z][a-z0-9_]*$"},
                                        "version": {"type": "string"}, "frozen_as": {"type": "string"},
                                        "preset": {"type": ["string", "null"]}, "kind": {"enum": ["python", "yaml"]},
                                        "family": {"type": "string"}, "description": {"type": "string"},
                                        "library": {"type": "boolean"}, "class_name": {"type": ["string", "null"]},
                                        "entry_file": {"enum": ["strategy.py", "strategy.yaml"]}}},
            "params": {"type": "object", "required": ["spec", "values", "constraints"],
                       "properties": {
                           "spec": {"type": "array", "items": {"type": "object", "required": ["name", "type", "default"],
                                    "properties": {"name": {"type": "string"},
                                                   "type": {"enum": ["int", "float", "bool", "choice"]},
                                                   "default": {}, "min": {}, "max": {}, "step": {},
                                                   "options": {"type": "array"}, "label": {"type": "string"},
                                                   "help": {"type": "string"}}}},
                           "values": {"type": "object"}, "constraints": {"type": "array", "items": {"type": "string"}}}},
            "risk": {"type": "object", "properties": {"profile": {"type": "object"}, "label": {"type": "string"}}},
            "robustness": {"type": "object", "properties": {"id": {"type": "string"}, "verdict": {"type": "object"},
                                                             "scorecard": {"type": "array"}}},
            "run_log": {"type": "array", "items": {"type": "object"}},
            "reproduce": {"type": "object", "required": ["market", "expected"],
                          "properties": {"market": {"type": "object"}, "market_id": {"type": "string"},
                                         "profile": {"type": "string"}, "capital": {"type": "number"},
                                         "expected": {"type": "object", "required": ["end_equity", "trades"]}}},
            "runtime_version": {"type": "integer"}, "timeframe": {"type": "string"},
            "periods_per_year": {"type": "number"},
            "market": {"type": "object", "properties": {"session": {
                "type": "object", "required": ["id", "close_min"],
                "properties": {"id": {"type": "string"}, "tz": {"type": "string"}, "shift_hours": {"type": "integer"},
                               "close_min": {"type": "number"}, "days_per_year": {"type": "number"}}}}},
            "hashes": {"type": "object", "additionalProperties": {"type": "string", "pattern": "^[0-9a-f]{64}$"}},
            "files": {"type": "object", "additionalProperties": {"type": "string"}},
            "integrity": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        },
    }

