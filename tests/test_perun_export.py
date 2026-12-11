"""M1 / M2 export acceptance: zip is the default everywhere, complete library code, hashes, stm-import refusal,
regime and periods_per_year inside the bundle, timeframe in the manifest, standalone import and signal parity
of the zip's Runner with STM, byte-stable runtime (M6)."""

import hashlib
import json
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from stm.api.app import create_app
from stm.generator import MarketSpec, generate
from stm.strategies import examples, registry, userstore
from stm.strategies.base import Context
from stm.workspace import export as ex
from stm.workspace.cli import app as cli_app

PKG_LIBRARY = ["donchian_breakout", "price_ma_cross", "random_entry", "sma_10m_timing", "vol_managed_hold"]
SRC = Path(__file__).resolve().parents[1] / "src" / "stm"

NO_STM = """\
import importlib.util, json, sys
sys.modules['stm'] = None            # any `import stm...` now raises ImportError
pkg = sys.argv[1]
sys.path.insert(0, pkg)
out = {}
for entry in sys.argv[2:]:
    spec = importlib.util.spec_from_file_location('exported_entry_' + str(len(out)), entry)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out[entry] = [k for k in vars(mod) if not k.startswith('_')][:3]
print(json.dumps({'ok': True, 'n': len(out), 'stm': sys.modules.get('stm')}))
"""


@pytest.fixture
def home(ws):
    examples.install(ws)
    return ws


def unzip(path: Path, to: Path) -> Path:
    with zipfile.ZipFile(path) as z:
        z.extractall(to)
    return next(p for p in to.iterdir() if p.is_dir())


def import_plain(pkg: Path, entry: str, tmp_path: Path):
    script = tmp_path / "import_plain.py"
    script.write_text(NO_STM, encoding="utf-8")
    return subprocess.run([sys.executable, "-I", str(script), str(pkg), str(pkg / entry)], capture_output=True,
                          text=True, timeout=120)


# -- M1 A: zip is the default ---------------------------------------------------------------------

def test_default_format_is_zip_in_export_cli_and_api(home, tmp_path):
    assert ex.ExportOptions().format == "zip"
    assert ex.export(home, "donchian_breakout", ex.ExportOptions(reference=False)).suffix == ".zip"
    r = CliRunner().invoke(cli_app, ["strategy", "export", "donchian_breakout", "--home", str(home.db_dir.parent),
                                     ])
    assert r.exit_code == 0, r.output
    assert r.output.strip().splitlines()[-1].endswith(".zip")
    with TestClient(create_app(tmp_path / "apihome"), base_url="http://127.0.0.1") as c:
        j = c.post("/api/strategies/donchian_breakout/export", json={}).json()
        assert j["file"].endswith(".zip"), j
        j2 = c.post("/api/strategies/donchian_breakout/export", json={"format": "bundle"}).json()
        assert j2["file"].endswith(".stm.json")


def test_ui_lists_zip_first_with_perun_label():
    html = (SRC / "ui" / "templates" / "strategy.html").read_text(encoding="utf-8")
    sel = html[html.index('id="fmt"'):]
    sel = sel[:sel.index("</select>")]
    assert sel.index('value="zip"') < sel.index('value="bundle"')
    assert "Python package (.zip), for Perun" in sel
    assert '<option>1Day</option><option>1Hour</option><option>15Min</option><option>5Min</option><option>1Min</option>' in html


# -- M1 B + AC2: complete library code, plain-python import ------------------------------------------

@pytest.mark.parametrize("sid", PKG_LIBRARY)
def test_library_strategy_exports_with_reference_and_imports_without_stm(home, tmp_path, sid):
    path = ex.export(home, sid, ex.ExportOptions(reference=True))
    pkg = unzip(path, tmp_path / "x")
    man = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
    assert man["reproduce"]["expected"]["trades"] >= 0
    r = import_plain(pkg, man["strategy"]["entry_file"], tmp_path)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout.strip().splitlines()[-1])["stm"] is None


def test_every_library_strategy_exports_and_imports_standalone(home, tmp_path):
    ids = [s["id"] for s in registry.available() if s["source"] == "library"]
    entries = []
    for sid in ids:
        pkg = unzip(ex.export(home, sid, ex.ExportOptions(reference=False)), tmp_path / sid)
        entries.append(str(pkg / "strategy.py"))
    script = tmp_path / "all.py"
    script.write_text(NO_STM.replace("pkg = sys.argv[1]\nsys.path.insert(0, pkg)",
                                     "pkg = sys.argv[1]\nsys.path.insert(0, pkg)"), encoding="utf-8")
    # one process per package keeps stm_runtime unambiguous
    bad = {}
    for e in entries:
        r = subprocess.run([sys.executable, "-I", str(script), str(Path(e).parent), e], capture_output=True, text=True,
                           timeout=120)
        if r.returncode:
            bad[Path(e).parent.name] = r.stderr.strip().splitlines()[-1]
    assert not bad, bad


def test_module_deps_are_copied_not_the_whole_module(home, tmp_path):
    pkg = unzip(ex.export(home, "price_ma_cross", ex.ExportOptions(reference=False)), tmp_path / "p")
    src = (pkg / "strategy.py").read_text(encoding="utf-8")
    assert "MA_TYPES" in src and "import zlib" in src
    assert src.count("\nclass ") == 1                       # one strategy class, not its whole module
    rnd = (unzip(ex.export(home, "random_entry", ex.ExportOptions(reference=False)), tmp_path / "r") / "strategy.py")
    assert "zlib" in rnd.read_text(encoding="utf-8")


# -- M1 C: hashes ------------------------------------------------------------------------------------

def test_manifest_hashes_cover_every_file_and_match(home, tmp_path):
    path = ex.export(home, "donchian_breakout", ex.ExportOptions(reference=False))
    pkg = unzip(path, tmp_path / "h")
    man = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
    h = man["hashes"]
    want = {"params.yaml", "risk_profile.yaml", "strategy.py"} | {
        p.relative_to(pkg).as_posix() for p in (pkg / "stm_runtime").rglob("*") if p.is_file()}
    assert want <= set(h), want - set(h)
    for name in want:
        assert h[name] == hashlib.sha256((pkg / name).read_bytes()).hexdigest(), name
    assert man["format_version"] == 1


def test_manifest_copy_does_not_alias_original_hashes():
    import inspect
    src = inspect.getsource(ex._write_zip)
    assert "copy.deepcopy(manifest)" in src


def test_bundle_manifest_has_no_runtime_hashes(home):
    manifest, _ = ex.build_manifest(home, "donchian_breakout", ex.ExportOptions())
    assert set(manifest["hashes"]) == {"strategy.py"}       # building the manifest must not leak zip entries into it


# -- M1 D / AC4: leftover stm imports -----------------------------------------------------------------

def _user_strategy(home, sid, imports):
    code = textwrap.dedent(f'''\
        from stm import Strategy, Int, Long, Close
        {imports}


        class Mine(Strategy):
            id = "{sid}"; version = "0.1"
            params = [Int("n", 5, min=2, max=20)]

            def on_bar(self, ctx):
                return []
        ''')
    userstore.create(home, sid, kind_="python", content=code)


def test_leftover_stm_import_fails_with_file_and_module(home):
    _user_strategy(home, "bad_analytics", "from stm.analytics.metrics import equity_metrics")
    with pytest.raises(ex.ExportError, match=r"strategy\.py.*stm\.analytics"):
        ex.export(home, "bad_analytics", ex.ExportOptions(reference=False))


def test_regime_import_is_refused(home):
    """The detector is gone: a strategy importing it can no longer be exported."""
    _user_strategy(home, "uses_regime_mod", "from stm.engine.regime import make")
    with pytest.raises(ValueError, match=r"stm\.engine\.regime"):
        ex.export(home, "uses_regime_mod", ex.ExportOptions(reference=False))


def test_import_check_catches_import_in_a_comma_list(home):
    """A second module on the same import line must not slip past the check."""
    _user_strategy(home, "comma_import", "import math, stm.analytics.metrics")
    with pytest.raises(ex.ExportError):
        ex.export(home, "comma_import", ex.ExportOptions(reference=False))


# -- M1 E / M2 11: regime, uses_regime, periods_per_year, timeframe ----------------------------------------

REGIME_YAML = """id: regime_probe
version: "1.0"
params:
  n: {type: int, default: 10, min: 3, max: 50}
entry_long: "close > sma(n)"
exit_long: "close < sma(n)"
stop: "close - 2 * atr(14)"
regime: [bull, range, bear]
"""


def test_manifest_has_no_regime_keys(home):
    userstore.create(home, "regime_probe", kind_="yaml", content=REGIME_YAML)      # old `regime:` key: ignored
    m, files = ex.build_manifest(home, "regime_probe", ex.ExportOptions())
    assert "uses_regime" not in m["strategy"] and "detector" not in m["risk"] and m["runtime_version"] == 4
    assert not any(f.endswith(("regime.py", "labels.py")) for f in files)


def test_manifest_records_timeframe_and_ppy(home):
    m, _ = ex.build_manifest(home, "donchian_breakout", ex.ExportOptions(timeframe="5Min"))
    assert m["timeframe"] == "5Min" and m["periods_per_year"] == 252 * 78
    assert m["runtime_version"] == 4
    d, _ = ex.build_manifest(home, "donchian_breakout", ex.ExportOptions())
    assert d["timeframe"] == "1Day" and d["periods_per_year"] == 252
    with pytest.raises(ex.ExportError):
        ex.build_manifest(home, "donchian_breakout", ex.ExportOptions(timeframe="3Min"))


def test_default_timeframe_follows_latest_run(tmp_path):
    import time
    with TestClient(create_app(tmp_path / "h"), base_url="http://127.0.0.1") as c:
        def wait(ref):
            end = time.time() + 120
            while time.time() < end:
                j = c.get(ref["url"]).json()
                if j["status"] in ("done", "error", "cancelled"):
                    assert j["status"] == "done", j
                    return j["result"]
                time.sleep(0.1)
            raise AssertionError("timeout")
        mid = wait(c.post("/api/markets", json={"symbols": 2, "seed": 4, "days": 1}).json())
        mid = mid.get("id") or mid.get("market_id")
        wait(c.post("/api/backtest", json={"strategy": "donchian_breakout", "market_id": mid, "params": {}}).json())
        out = c.post("/api/strategies/donchian_breakout/export", json={}).json()
        man, _, _ = ex.read(Path(out["path"]))
        assert man["timeframe"] == "1Min" and man["periods_per_year"] == 252 * 390
        out = c.post("/api/strategies/donchian_breakout/export", json={"timeframe": "1Day"}).json()
        assert ex.read(Path(out["path"]))[0]["timeframe"] == "1Day"


def _signals_in_process(home, manifest, files, bars_by_t, ppy, positions=0):
    """STM-side signals: the app's own Context on the full history, evaluated at each cut-off bar."""
    inst = ex.instantiate(manifest, files)
    out = {}
    for t, (sym, df) in bars_by_t.items():
        arrays = {k: df[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")}
        ts = pd.DatetimeIndex(df["timestamp"])
        ctx = Context(sym, arrays, ts, None, session=ts.normalize().to_numpy(), periods_per_year=ppy)
        ctx.n_symbols = 1
        ctx.state = {}
        ctx.t = len(df) - 1
        inst.init(ctx)
        out[t] = [type(s).__name__ for s in (inst.on_bar(ctx) or [])]
    return out


RUNNER_SCRIPT = """\
import sys, json
sys.modules['stm'] = None
pkg, bars_csv, ppy, cuts = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
sys.path.insert(0, pkg)
import pandas as pd, stm_runtime
df = pd.read_csv(bars_csv, parse_dates=['timestamp'])
s = stm_runtime.load(pkg)
out = {}
for c in cuts:
    r = stm_runtime.Runner(s, periods_per_year=None if ppy == 'manifest' else float(ppy))
    sig = r.signals({'AAA': df.iloc[:c].reset_index(drop=True)}, positions={'AAA': 0}, equity=10000)
    out[str(c)] = sig
print(json.dumps({'signals': out, 'ppy': r._ppy, 'close': r._close}, default=str))
"""


def _run_runner(pkg, df, tmp_path, cuts, ppy="manifest"):
    csv = tmp_path / "bars.csv"
    df.to_csv(csv, index=False)
    script = tmp_path / "runner.py"
    script.write_text(RUNNER_SCRIPT, encoding="utf-8")
    r = subprocess.run([sys.executable, "-I", str(script), str(pkg), str(csv), str(ppy), json.dumps(cuts)],
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def _daily_bars(n=500, seed=3):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n)))
    o = np.concatenate(([c[0]], c[:-1]))
    return pd.DataFrame({"timestamp": pd.bdate_range("2019-01-01", periods=n), "open": o,
                         "high": np.maximum(o, c) * 1.004, "low": np.minimum(o, c) * 0.996, "close": c, "volume": 1e6})


def _intraday_bars(days=40, step=5, seed=5):
    rng = np.random.default_rng(seed)
    ts = []
    for d in pd.bdate_range("2021-03-01", periods=days):
        ts += list(d + pd.Timedelta(hours=9, minutes=30) + pd.to_timedelta(np.arange(0, 390, step), unit="m"))
    n = len(ts)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.0012, n)))
    o = np.concatenate(([c[0]], c[:-1]))
    return pd.DataFrame({"timestamp": ts, "open": o, "high": np.maximum(o, c) * 1.0006,
                         "low": np.minimum(o, c) * 0.9994, "close": c, "volume": 1e5})


def test_runner_matches_stm_signals_daily(home, tmp_path):
    userstore.create(home, "regime_probe", kind_="yaml", content=REGIME_YAML)
    path = ex.export(home, "regime_probe", ex.ExportOptions(reference=False))
    pkg = unzip(path, tmp_path / "z")
    manifest, files = ex.build_manifest(home, "regime_probe", ex.ExportOptions())
    df = _daily_bars()
    cuts = list(range(260, 500, 5))                      # past the 200-bar SMA warm-up
    got = _run_runner(pkg, df, tmp_path, cuts)
    want = _signals_in_process(home, manifest, files, {c: ("AAA", df.iloc[:c]) for c in cuts}, 252.0)
    assert got["ppy"] == 252.0
    fired = 0
    for c in cuts:
        types = [s["type"] for s in got["signals"][str(c)]]
        assert types == want[c], (c, types, want[c])
        fired += bool(types)
    assert fired > 3, "fixture must produce entries or the comparison proves nothing"


def test_runner_uses_manifest_ppy_and_override_and_fallback(home, tmp_path):
    path = ex.export(home, "scaled_tsmom", ex.ExportOptions(reference=False, timeframe="5Min"))
    pkg = unzip(path, tmp_path / "z5")
    df = _intraday_bars()
    a = _run_runner(pkg, df, tmp_path, [len(df)])
    assert a["ppy"] == 19656.0
    assert _run_runner(pkg, df, tmp_path, [len(df)], ppy="1000")["ppy"] == 1000.0
    man = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
    man.pop("periods_per_year")
    (pkg / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    assert _run_runner(pkg, df, tmp_path, [len(df)])["ppy"] == 252.0


PPY_PROBE = """from stm import Strategy, Int, Long


class PpyProbe(Strategy):
    id = "ppy_probe"; version = "0.1"
    params = [Int("n", 20, min=5, max=60)]

    def on_bar(self, ctx):
        rv = ctx.realized_vol(self.n)[0]
        return [Long(size_pct=min(100.0, rv * 100.0), stop=ctx.close[0] * 0.9, tag="probe")] if rv == rv else []
"""


def test_runner_matches_stm_on_5min_ppy_sizing(home, tmp_path):
    """realized_vol is annualised with periods_per_year: the zip must size exactly like STM does at 5Min."""
    userstore.create(home, "ppy_probe", kind_="python", content=PPY_PROBE)
    opts = ex.ExportOptions(reference=False, timeframe="5Min")
    pkg = unzip(ex.export(home, "ppy_probe", opts), tmp_path / "z")
    manifest, files = ex.build_manifest(home, "ppy_probe", opts)
    df = _intraday_bars(days=10)
    cuts = list(range(100, len(df), 97))
    got = _run_runner(pkg, df, tmp_path, cuts)
    assert got["ppy"] == 19656.0
    inst = ex.instantiate(manifest, files)
    sizes = set()
    for c in cuts:
        sub = df.iloc[:c]
        arrays = {k: sub[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")}
        ts = pd.DatetimeIndex(sub["timestamp"])
        ctx = Context("AAA", arrays, ts, None, session=ts.normalize().to_numpy(), periods_per_year=19656.0)
        ctx.n_symbols = 1
        ctx.state, ctx.t, ctx.equity = {}, c - 1, 10000
        inst.init(ctx)
        want = [round(float(s.size_pct), 6) for s in (inst.on_bar(ctx) or [])]
        have = [round(float(s["size_pct"]), 6) for s in got["signals"][str(c)]]
        assert have == want and have, (c, have, want)
        sizes.add(have[0])
    assert len(sizes) > 3
    # the value differs from the 252 convention by about sqrt(78): proof the manifest value is what is used
    ref = _run_runner(pkg, df, tmp_path, cuts[:1], ppy="252")["signals"][str(cuts[0])][0]["size_pct"]
    assert abs(ref - got["signals"][str(cuts[0])][0]["size_pct"]) > 1e-6 or ref >= 100.0


def test_orb_enters_in_backtest_and_through_the_zip_runner(home, tmp_path):
    from stm.engine.risk.profile import builtin
    from stm.engine.runner import RunConfig, run_backtest
    mkt = generate(MarketSpec(symbols=3, years=0.3, seed=9, timeframe="5Min"), home)
    res = run_backtest(mkt, registry.create("opening_range_breakout", store=home), builtin("Normal"),
                       RunConfig(capital=10_000.0))
    assert len(res.trades) > 0
    path = ex.export(home, "opening_range_breakout", ex.ExportOptions(reference=False, timeframe="5Min"))
    pkg = unzip(path, tmp_path / "orb")
    sym = mkt.symbols[1]
    df = mkt.bars[sym][["timestamp", "open", "high", "low", "close", "volume"]]
    cuts = list(range(40, len(df), 13))
    got = _run_runner(pkg, df, tmp_path, cuts)
    assert any(s["type"] in ("Long", "Short") for v in got["signals"].values() for s in v)
    # the same bars fed to STM's strategy give the same entries
    manifest, files = ex.build_manifest(home, "opening_range_breakout", ex.ExportOptions(timeframe="5Min"))
    want = _signals_in_process(home, manifest, files, {c: (sym, df.iloc[:c]) for c in cuts}, 252.0 * 78)
    for c in cuts:
        assert [s["type"] for s in got["signals"][str(c)]] == want[c], c


def test_is_last_bar_of_day_is_a_calendar_fact_and_session_aware():
    day = pd.Timestamp("2024-03-04")
    ts = day + pd.Timedelta(hours=9, minutes=30) + pd.to_timedelta(np.arange(0, 390, 30), unit="m")
    c = np.linspace(100, 101, len(ts))
    bars = {"open": c, "high": c, "low": c, "close": c, "volume": np.ones(len(c))}
    ctx = Context("A", bars, ts)
    flags = []
    for t in range(len(ts)):
        ctx.t = t
        flags.append(ctx.is_last_bar_of_day)
    assert flags[-1] and not any(flags[:-1])
    # a live window that stops at the 15:00 bar must say False (not "last row")
    short = Context("A", {k: v[:-1] for k, v in bars.items()}, ts[:-1])
    short.t = len(ts) - 2
    assert short.is_last_bar_of_day is False
    # a different session close (tse after 2024-11-05: 15:30 = 930) shifts the flag
    ctx2 = Context("A", bars, ts, session_close_min=14 * 60)
    ctx2.t = ts.get_loc(day + pd.Timedelta(hours=13, minutes=30))
    assert ctx2.is_last_bar_of_day


# -- M6: runtime lives in files; export is deterministic; names do not collide ------------------------------

def test_runtime_files_exist_and_are_package_data():
    assert (SRC / "workspace" / "runtime" / "run.py").is_file() and (SRC / "workspace" / "runtime" / "init.py").is_file()
    assert not (SRC / "workspace" / "runtime" / "__init__.py").exists()
    toml = (SRC.parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert "workspace/runtime/*" in toml


def test_exported_runtime_is_byte_stable_between_exports(home, tmp_path):
    a = ex.export(home, "donchian_breakout", ex.ExportOptions(reference=False))
    b = ex.export(home, "donchian_breakout", ex.ExportOptions(reference=False))
    assert a != b                                              # same-second names do not collide
    za, zb = zipfile.ZipFile(a), zipfile.ZipFile(b)
    na = sorted(n for n in za.namelist() if "/stm_runtime/" in n or n.endswith(("strategy.py", "params.yaml")))
    assert na and na == sorted(n for n in zb.namelist() if "/stm_runtime/" in n or n.endswith(("strategy.py", "params.yaml")))
    for n in na:
        assert za.read(n) == zb.read(n), n


def test_spec_runtime_text_matches_resource_files(home):
    path = ex.export(home, "donchian_breakout", ex.ExportOptions(reference=False))
    with zipfile.ZipFile(path) as z:
        run = z.read("donchian_breakout/stm_runtime/run.py").decode()
    assert run == (SRC / "workspace" / "runtime" / "run.py").read_text(encoding="utf-8")


def test_schema_has_m2_m3_manifest_keys():
    props = ex.schema()["properties"]
    for k in ("timeframe", "periods_per_year", "runtime_version", "market"):
        assert k in props, k
    assert "session" in props["market"]["properties"]
    on_disk = json.loads((SRC.parents[1] / "docs" / "stm-bundle.schema.json").read_text(encoding="utf-8"))
    for k in ("timeframe", "periods_per_year", "runtime_version", "market"):
        assert k in on_disk["properties"], k
