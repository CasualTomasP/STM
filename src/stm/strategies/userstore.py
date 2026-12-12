"""User strategies on disk: db/strategies/<id>/

  strategy.py | strategy.yaml   the code (Python API) or the rule DSL
  params.yaml                   current parameter values (+ optional sweep ranges)
  presets/<label>.yaml          saved parameter presets (id@label)
  history/<version>/            every saved version (so any version can be run / restored)
  CHANGELOG.md                  one line per save
  meta.json                     version, kind, last saved

Library strategies can have presets too (db/strategies/<library id>/presets/).
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import yaml

from stm.strategies.base import Strategy
from stm.strategies.params import ParamError, resolve
from stm.workspace.fileio import locked, read_text, write_atomic
from stm.workspace.store import Store, check_id

CODE_FILES = ("strategy.py", "strategy.yaml")
EDITABLE = ("strategy.py", "strategy.yaml", "params.yaml")
_VERSION_PY = re.compile(r"""(version\s*=\s*["'])(\d+(?:\.\d+)*)(["'])""")
_VERSION_YAML = re.compile(r"""(?m)^(version:\s*["']?)(\d+(?:\.\d+)*)(["']?\s*)$""")


class StrategyNotFound(LookupError):
    pass


class StrategyLoadError(ValueError):
    pass


PY_TEMPLATE = '''from stm import Strategy, Int, Float, Bool, Long, Close


class {cls}(Strategy):
    id = "{sid}"; version = "0.1"
    description = "EMA cross with an RSI filter, a trend gate and an ATR stop."
    params = [
        Int("fast", 20, min=5, max=50, help="Bars in the fast EMA. Lower reacts sooner but gives more false crosses."),
        Int("slow", 50, min=20, max=200, step=5, help="Bars in the slow EMA. Must stay above fast. A cross of fast over slow is the entry."),
        Int("rsi_len", 14, min=2, max=30, help="Bars in the RSI used as an entry filter. Shorter makes RSI swing more, so the filter blocks more entries at random."),
        Float("atr_mult", 2.0, min=0.5, max=5.0, help="Stop distance in ATRs below entry. Larger gives the trade more room but risks more per share."),
        Bool("use_gate", True, help="Only buy while price is above its 200-bar average, so trades follow the long trend; off also trades in downtrends (more trades, more losers)."),
    ]
    constraints = ["fast < slow"]

    def on_bar(self, ctx):
        fast, slow = ctx.ema(self.fast), ctx.ema(self.slow)
        if self.use_gate and ctx.close[0] < ctx.sma(200)[0]:
            return []  # trend gate
        if ctx.crosses_above(fast, slow) and ctx.rsi(self.rsi_len)[0] < 70:
            stop = ctx.close[0] - self.atr_mult * ctx.atr(14)[0]
            return [Long(stop=stop, tag="cross")]
        if ctx.crosses_below(fast, slow):
            return [Close(tag="cross_down")]
        return []
'''


def sdir(store: Store, sid: str) -> Path:
    return store.strategy_dir(check_id(sid, "strategy id"))


def kind(store: Store, sid: str) -> str | None:
    d = sdir(store, sid)
    if (d / "strategy.py").is_file():
        return "python"
    if (d / "strategy.yaml").is_file():
        return "yaml"
    return None


def code_file(store: Store, sid: str) -> Path:
    k = kind(store, sid)
    if k is None:
        raise StrategyNotFound(f"user strategy {sid!r} not found in {store.strategies_dir}")
    return sdir(store, sid) / ("strategy.py" if k == "python" else "strategy.yaml")


def list_user(store: Store) -> list[dict]:
    out = []
    for sid in store.list_strategies():
        try:
            k = kind(store, sid)
        except Exception:
            continue
        if k is None:
            continue
        meta = read_meta(store, sid)
        out.append({"id": sid, "kind": k, "version": meta.get("version", "?"), "saved": meta.get("saved", "")})
    return out


def read_meta(store: Store, sid: str) -> dict:
    f = sdir(store, sid) / "meta.json"
    if f.is_file():
        try:
            return json.loads(read_text(f))
        except json.JSONDecodeError:
            pass
    return {}


def _write_meta(store: Store, sid: str, **kw) -> None:
    meta = read_meta(store, sid)
    meta.update(kw)
    write_atomic(sdir(store, sid) / "meta.json", json.dumps(meta, indent=2))


def _version_of(text: str, k: str) -> str | None:
    m = (_VERSION_PY if k == "python" else _VERSION_YAML).search(text)
    return m.group(2) if m else None


def bump(version: str) -> str:
    parts = [int(x) for x in str(version).split(".")]
    if len(parts) == 1:
        parts.append(0)
    parts[-1] += 1
    return ".".join(map(str, parts))


def _set_version(text: str, k: str, version: str) -> str:
    rx = _VERSION_PY if k == "python" else _VERSION_YAML
    if rx.search(text):
        return rx.sub(lambda m: m.group(1) + version + m.group(3), text, count=1)
    if k == "yaml":
        return f'version: "{version}"\n' + text
    return text


def create(store: Store, sid: str, *, kind_: str = "python", content: str | None = None) -> Path:
    with locked(sdir(store, sid) / "strategy"):   # sdir validates the id
        return _create(store, sid, kind_, content)


def _create(store: Store, sid: str, kind_: str, content: str | None) -> Path:
    check_id(sid, "strategy id")
    if not re.match(r"^[a-z][a-z0-9_]*$", sid):
        raise ValueError("strategy id: lower-case letters, digits and _ (starting with a letter)")
    from stm.strategies.library import BUILTINS
    if sid in BUILTINS:
        raise ValueError(f"{sid!r} is a library strategy id; choose another id")
    d = sdir(store, sid)
    if kind(store, sid) is not None:
        raise ValueError(f"strategy {sid!r} already exists")
    d.mkdir(parents=True, exist_ok=True)
    (d / "presets").mkdir(exist_ok=True)
    if content is None:
        if kind_ == "yaml":
            from stm.strategies.dsl import dump_template
            content = dump_template(sid)
        else:
            cls = "".join(p.capitalize() for p in sid.split("_")) or "MyStrategy"
            content = PY_TEMPLATE.format(cls=cls, sid=sid)
    name = "strategy.yaml" if kind_ == "yaml" else "strategy.py"
    write_atomic(d / name, content)
    if not (d / "params.yaml").exists():
        write_atomic(d / "params.yaml", "# current parameter values (override the defaults in the code)\n"
                     "values: {}\n# sweep ranges for robustness, e.g. fast: [5, 30, 5]\nranges: {}\n")
    version = _version_of(content, kind_) or "0.1"
    _snapshot(store, sid, version)
    _write_meta(store, sid, version=version, kind=kind_, saved=_now(), created=_now())
    _changelog(store, sid, version, "created")
    return d / name


def read_file(store: Store, sid: str, name: str) -> str:
    if name not in EDITABLE and not name.startswith("presets/"):
        raise ValueError(f"unknown file {name!r}")
    f = sdir(store, sid) / name
    if not f.is_file():
        raise StrategyNotFound(f"{sid}/{name} not found")
    return read_text(f)


def save_file(store: Store, sid: str, name: str, content: str, *, message: str = "", source: str = "user") -> str:
    """Save an edited file. Code saves bump the version (old version kept in history/).
    Returns the version after saving."""
    with locked(sdir(store, sid) / "strategy"):
        return _save_file(store, sid, name, content, message, source)


def _save_file(store: Store, sid: str, name: str, content: str, message: str, source: str) -> str:
    k = kind(store, sid)
    if k is None:
        raise StrategyNotFound(f"user strategy {sid!r} not found")
    if name not in EDITABLE:
        raise ValueError(f"cannot edit {name!r}; editable: {', '.join(EDITABLE)}")
    d = sdir(store, sid)
    if name in CODE_FILES and name != ("strategy.py" if k == "python" else "strategy.yaml"):
        raise ValueError(f"this strategy is {k}; edit {('strategy.py' if k == 'python' else 'strategy.yaml')}")
    meta = read_meta(store, sid)
    current = meta.get("version", "0.1")
    if name in CODE_FILES:
        old = read_text((d / name))
        if old == content:
            return current
        new_version = bump(current)
        given = _version_of(content, k)
        if given and given != current and _vkey(given) > _vkey(current):
            new_version = given
        content = _set_version(content, k, new_version)
    elif name == "params.yaml":
        data = yaml.safe_load(content) or {}
        if not isinstance(data, dict):
            raise ParamError("params.yaml must be a mapping with 'values' (and optional 'ranges')")
        new_version = current
    write_atomic(d / name, content)
    if name in CODE_FILES:
        _snapshot(store, sid, new_version)
        _write_meta(store, sid, version=new_version, saved=_now())
        _changelog(store, sid, new_version, message or f"{name} saved by {source}")
    else:
        _write_meta(store, sid, saved=_now())
        _changelog(store, sid, current, message or f"{name} saved by {source}")
    return new_version


def _vkey(v: str):
    return tuple(int(x) for x in str(v).split(".") if x.isdigit())


def _snapshot(store: Store, sid: str, version: str) -> None:
    d = sdir(store, sid)
    h = d / "history" / version
    h.mkdir(parents=True, exist_ok=True)
    for name in ("strategy.py", "strategy.yaml", "params.yaml"):
        if (d / name).is_file():
            shutil.copy2(d / name, h / name)


def _changelog(store: Store, sid: str, version: str, text: str) -> None:
    with (sdir(store, sid) / "CHANGELOG.md").open("a", encoding="utf-8") as fh:
        fh.write(f"- {_now()} v{version}: {text}\n")


def _now() -> str:
    return datetime.now().replace(microsecond=0).isoformat(sep=" ")


def history(store: Store, sid: str) -> list[str]:
    h = sdir(store, sid) / "history"
    if not h.is_dir():
        return []
    return sorted((p.name for p in h.iterdir() if p.is_dir()), key=_vkey)


def restore(store: Store, sid: str, version: str) -> str:
    """Make an old version current again (saved as a new version)."""
    h = sdir(store, sid) / "history" / version
    k = kind(store, sid)
    name = "strategy.py" if k == "python" else "strategy.yaml"
    if not (h / name).is_file():
        raise StrategyNotFound(f"{sid} has no version {version}; versions: {', '.join(history(store, sid))}")
    return save_file(store, sid, name, read_text((h / name)), message=f"restored v{version}")


# -- loading -------------------------------------------------------------------------------

def load_class(store: Store, sid: str, version: str | None = None) -> type[Strategy]:
    d = sdir(store, sid)
    base = d / "history" / version if version else d
    k = kind(store, sid)
    if k is None:
        raise StrategyNotFound(f"user strategy {sid!r} not found")
    if version and not base.is_dir():
        raise StrategyNotFound(f"{sid} has no version {version}; versions: {', '.join(history(store, sid))}")
    if k == "yaml":
        from stm.strategies.dsl import DslError, load
        try:
            cls = load(read_text((base / "strategy.yaml")), origin=f"{sid}/strategy.yaml")
        except DslError as exc:
            raise StrategyLoadError(str(exc)) from None
        if cls.id != sid:
            cls.id = sid
        return cls
    return load_python(base / "strategy.py", sid)


def load_python(path: Path, sid: str) -> type[Strategy]:
    src = read_text(path)
    try:
        compile(src, str(path), "exec")
    except SyntaxError as exc:
        raise StrategyLoadError(f"{path.name} line {exc.lineno}: syntax error: {exc.msg}") from None
    mod_name = f"stm_user_{sid}_{hashlib.sha1(src.encode()).hexdigest()[:10]}"
    if mod_name in sys.modules:
        mod = sys.modules[mod_name]
    else:
        for old in [m for m in sys.modules if re.fullmatch(rf"stm_user_{re.escape(sid)}_[0-9a-f]{{10}}", m)]:
            del sys.modules[old]   # an edited source gets a new name; drop the stale one
        spec = importlib.util.spec_from_file_location(mod_name, path)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception as exc:  # user code: report, don't crash the app
            tb = exc.__traceback__
            line = None
            while tb is not None:
                if tb.tb_frame.f_code.co_filename == str(path):
                    line = tb.tb_lineno
                tb = tb.tb_next
            where = f" line {line}" if line else ""
            raise StrategyLoadError(f"{path.name}{where}: {type(exc).__name__}: {exc}") from None
        sys.modules[mod_name] = mod
    classes = [c for _, c in inspect.getmembers(mod, inspect.isclass)
               if issubclass(c, Strategy) and c is not Strategy and c.__module__ == mod_name]
    if not classes:
        raise StrategyLoadError(f"{path.name}: no Strategy subclass found")
    match = [c for c in classes if c.id == sid] or classes
    cls = match[0]
    if not cls.id:
        cls.id = sid
    return cls


# -- params.yaml and presets ---------------------------------------------------------------

def params_file(store: Store, sid: str) -> dict:
    f = sdir(store, sid) / "params.yaml"
    if not f.is_file():
        return {"values": {}, "ranges": {}}
    data = yaml.safe_load(read_text(f)) or {}
    return {"values": dict(data.get("values") or {}), "ranges": dict(data.get("ranges") or {})}


def presets_dir(store: Store, sid: str) -> Path:
    return sdir(store, sid) / "presets"


def list_presets(store: Store, sid: str) -> list[str]:
    d = presets_dir(store, sid)
    return sorted(p.stem for p in d.glob("*.yaml")) if d.is_dir() else []


def load_preset(store: Store, sid: str, label: str) -> dict:
    f = presets_dir(store, sid) / f"{check_id(label, 'preset label')}.yaml"
    if not f.is_file():
        raise StrategyNotFound(f"{sid} has no preset {label!r}; presets: {', '.join(list_presets(store, sid)) or 'none'}")
    data = yaml.safe_load(read_text(f)) or {}
    return dict(data.get("values", data))


def save_preset(store: Store, sid: str, label: str, values: dict, cls: type[Strategy]) -> Path:
    check_id(label, "preset label")
    if re.fullmatch(r"\d+(\.\d+)*", label):
        raise ValueError("preset labels cannot look like versions (e.g. 1.2)")
    clean = resolve(cls.params, values)
    clean = {k: v for k, v in clean.items() if k in values}
    from stm.strategies.params import check_constraints
    full = resolve(cls.params, {**params_file(store, sid)["values"], **values}) if kind(store, sid) else \
        resolve(cls.params, values)
    bad = check_constraints(cls.constraints, full)
    if bad:
        raise ParamError("constraint violated: " + "; ".join(bad))
    d = presets_dir(store, sid)
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{label}.yaml"
    write_atomic(f, yaml.safe_dump({"strategy": sid, "label": label, "saved": _now(), "values": clean},
                                   sort_keys=False))
    return f


def delete_preset(store: Store, sid: str, label: str) -> None:
    f = presets_dir(store, sid) / f"{check_id(label, 'preset label')}.yaml"
    if not f.is_file():
        raise StrategyNotFound(f"{sid} has no preset {label!r}")
    f.unlink()
