"""Strategy export: bundle / zip reproduce the reference backtest, integrity, import, standalone runtime."""

import json
import subprocess
import sys
import zipfile

import pytest

from stm.strategies import examples, registry
from stm.workspace import export as ex


@pytest.fixture
def home(ws):
    examples.install(ws)
    return ws


@pytest.mark.parametrize("fmt", ["bundle", "zip"])
@pytest.mark.parametrize("sid,preset", [("ema_cross_rsi", "aggressive"), ("rsi_pullback", None), ("donchian_breakout", None)])
def test_export_reproduces_reference_backtest(home, fmt, sid, preset):
    path = ex.export(home, sid, ex.ExportOptions(format=fmt, preset=preset))
    assert path.parent == home.export_dir("strategy")
    assert path.name.endswith(".stm.json" if fmt == "bundle" else ".zip")
    res = ex.verify(home, path)
    assert res["ok"], res["differences"]
    manifest, files, kind = ex.read(path)
    assert manifest["format"] == "stm.bundle" and manifest["format_version"] == 1
    want = f"{sid}@{preset}" if preset else sid
    assert manifest["strategy"]["frozen_as"].startswith(want)
    cls = registry.get_class(sid, home)
    assert set(manifest["params"]["values"]) == {p.name for p in cls.params}


def test_tampered_bundle_rejected(home):
    path = ex.export(home, "ema_cross_rsi", ex.ExportOptions(format="bundle"))
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["params"]["values"]["fast"] = 11
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ex.ExportError, match="integrity"):
        ex.read(path)


def test_newer_format_version_refused(home):
    path = ex.export(home, "ema_cross_rsi", ex.ExportOptions(format="bundle", reference=False))
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["format_version"] = 99
    doc.pop("integrity", None)
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ex.ExportError):
        ex.read(path)


def test_import_creates_strategy_with_preset(home):
    path = ex.export(home, "ema_cross_rsi", ex.ExportOptions(preset="aggressive"))
    new = ex.import_bundle(home, path, "ema_imported")
    s = registry.create(f"{new}@imported", store=home)
    assert s.param_values["fast"] == 10 and s.param_values["slow"] == 30


def test_zip_runs_standalone_without_stm(home, tmp_path):
    path = ex.export(home, "ema_cross_rsi", ex.ExportOptions(format="zip", preset="aggressive"))
    out = tmp_path / "unzipped"
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        z.extractall(out)
        for n in names:
            if n.endswith(".py"):
                src = z.read(n).decode("utf-8")
                assert "from stm." not in src and "import stm\n" not in src, n
    pkg = next(p for p in out.iterdir() if p.is_dir())
    script = tmp_path / "use_it.py"
    script.write_text(
        "import sys, json\n"
        f"sys.path.insert(0, {str(pkg)!r})\n"
        "import numpy as np, pandas as pd\n"
        "import stm_runtime\n"
        "s = stm_runtime.load()\n"
        "rng = np.random.default_rng(0)\n"
        "c = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, 400)))\n"
        "bars = pd.DataFrame({'timestamp': pd.bdate_range('2020-01-01', periods=400), 'open': c, 'high': c * 1.01,\n"
        "                     'low': c * 0.99, 'close': c, 'volume': 1e6})\n"
        "sig = stm_runtime.Runner(s).signals({'AAA': bars}, positions={'AAA': 0}, equity=10000)\n"
        "print(json.dumps({'stm_loaded': 'stm' in sys.modules, 'params': s.param_values, 'n': len(sig)}))\n",
        encoding="utf-8")
    r = subprocess.run([sys.executable, "-I", str(script)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    out_doc = json.loads(r.stdout.strip().splitlines()[-1])
    assert out_doc["stm_loaded"] is False and out_doc["params"]["fast"] == 10


def test_schema_is_valid_json_schema_shape():
    s = ex.schema()
    assert s["$schema"].startswith("https://json-schema.org/") and "strategy" in s["properties"]
