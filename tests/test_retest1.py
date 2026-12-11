"""QA retest 1 (after programmer fix loop 1): cache, fileio, export import check, library shorts, mix-1 warning."""

import copy
import json
import logging
import os
import time

import mdfix
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import test_perun_export as pe
from stm.api.app import create_app
from stm.engine.risk.profile import builtin
from stm.engine.runner import RunConfig, run_backtest
from stm.generator import MarketSpec, generate, storage
from stm.marketdata import build, sessions, store as mdstore
from stm.strategies import examples, registry, userstore
from stm.strategies.library._common import stop_params
from stm.workspace import export as ex, fileio
from stm.workspace.cli import app as cli_app


@pytest.fixture
def home(ws):
    examples.install(ws)
    return ws


# -- datasets() cache ----------------------------------------------------------------------------------------------

def test_datasets_is_cached_and_nothing_mutates_it(ws):
    snap = copy.deepcopy(build.datasets())
    assert build.datasets() is build.datasets()
    for p in build.datasets()["presets"]:
        build.coverage(ws.market_data_dir, p)
    assert build.datasets() == snap


def test_cache_does_not_leak_between_homes(tmp_path):
    """Two workspaces in one process each see their own market data although datasets() is cached."""
    import mdfix
    from stm import config
    from stm.workspace.store import Store
    a, b = (Store.from_config(config.load(tmp_path / n)) for n in "ab")
    a.init()
    b.init()
    s = build.datasets()["presets"]["real-us-stocks"]["symbols"][0]
    info = build.datasets()["symbols"][s]
    mdfix.put_daily(a.market_data_dir, info["source"], s, 1, 100.0, 0.01, 300, info["session"])
    assert mdstore.scan(a.market_data_dir) and not mdstore.scan(b.market_data_dir)
    cov_a = build.coverage(a.market_data_dir, "real-us-stocks")
    cov_b = build.coverage(b.market_data_dir, "real-us-stocks")
    assert s not in cov_a["missing"] and s in cov_b["missing"]


# -- sessions / refresh_meta ---------------------------------------------------------------------------------------

def test_tse_in_session_correct_and_no_pandas_deprecation():
    import warnings
    ts = pd.Series(pd.to_datetime(["2024-11-04 11:29", "2024-11-04 12:00", "2024-11-04 14:59", "2024-11-04 15:10"]))
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", DeprecationWarning)
        got = sessions.in_session(ts, mdfix.TSE).tolist()
        sessions.in_session(ts, sessions.get("us"))
    assert got[0] and not got[1] and got[2]          # lunch break is out, the last pre-close minute is in


def test_refresh_meta_keeps_months_done_with_no_bars_and_drops_empty_timeframe(tmp_path):
    base = {"vendor_symbol": "X"}
    m = mdstore.refresh_meta(tmp_path, "alpaca", "ZZZ", base, "1Day")
    assert "1Day" not in m["timeframes"]                                   # nothing stored, nothing recorded
    m = mdstore.refresh_meta(tmp_path, "alpaca", "ZZZ", base, "1Day", months_done=["2024-01"], missing_ranges=[])
    assert m["timeframes"]["1Day"]["months_done"] == ["2024-01"]
    m = mdstore.refresh_meta(tmp_path, "alpaca", "ZZZ", base, "1Day")        # a later call must not forget them
    assert m["timeframes"]["1Day"]["months_done"] == ["2024-01"]
    assert mdstore.read_meta(tmp_path, "alpaca", "ZZZ")["timeframes"]["1Day"]["months_done"] == ["2024-01"]


# -- fileio ---------------------------------------------------------------------------------------------------------

def test_write_atomic_cleans_tmp_on_any_error(tmp_path, monkeypatch):
    f = tmp_path / "a.txt"
    f.write_text("old", encoding="utf-8")

    def boom(*a, **k):
        raise OSError(28, "No space left")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        fileio.write_atomic(f, "new")
    assert f.read_text(encoding="utf-8") == "old" and not list(tmp_path.glob("*.tmp"))


def test_write_atomic_cleans_tmp_when_permission_error_persists(tmp_path, monkeypatch):
    f = tmp_path / "a.txt"

    def busy(*a, **k):
        raise PermissionError("busy")
    monkeypatch.setattr(os, "replace", busy)
    monkeypatch.setattr(fileio.time, "sleep", lambda s: None)
    with pytest.raises(PermissionError):
        fileio.write_atomic(f, "x")
    assert not list(tmp_path.glob("*.tmp"))


def test_read_text_retries_permission_error_then_succeeds(tmp_path, monkeypatch):
    f = tmp_path / "r.txt"
    f.write_text("hello", encoding="utf-8")
    real, n = type(f).read_text, {"n": 0}

    def flaky(self, *a, **k):
        if n["n"] < 3:
            n["n"] += 1
            raise PermissionError("replace in progress")
        return real(self, *a, **k)
    monkeypatch.setattr(type(f), "read_text", flaky)
    monkeypatch.setattr(fileio.time, "sleep", lambda s: None)
    assert fileio.read_text(f) == "hello" and n["n"] == 3


def test_read_text_gives_up_on_persistent_denial_and_passes_other_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(fileio.time, "sleep", lambda s: None)
    with pytest.raises(FileNotFoundError):
        fileio.read_text(tmp_path / "missing.txt")
    f = tmp_path / "p.txt"
    f.write_text("x", encoding="utf-8")

    def denied(self, *a, **k):
        raise PermissionError("denied")
    monkeypatch.setattr(type(f), "read_text", denied)
    with pytest.raises(PermissionError):
        fileio.read_text(f)


def test_users_of_read_text_still_round_trip(home, tmp_path):
    from stm import config
    c = config.load(tmp_path / "cfg")
    assert config.load(tmp_path / "cfg").data == c.data
    from stm.engine.risk import store as rstore
    prof = rstore.load(home, "Normal") if hasattr(rstore, "load") else None
    assert prof is not None
    userstore.create(home, "rt1", kind_="yaml", content=pe.REGIME_YAML)
    assert userstore.params_file(home, "rt1")["values"] is not None


# -- export _stm_import ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("src,want", [
    ("import math, stm.analytics.metrics\n", "stm.analytics.metrics"),
    ("import os; import stm.x\n", "stm.x"),
    ("from stm import x\n", "stm"),
    ("from stm.engine import y\n", "stm.engine"),
    ("import stm\n", "stm"),
    ("def f():\n    import stm.z\n", "stm.z"),
    ("import math as m, stm.q as q\n", "stm.q"),
    ("from . import a\nfrom .b import c\nfrom .. import d\n", None),
    ("import stm_runtime\nfrom stm_runtime import Strategy\nimport stm_runtime.x\n", None),
    ("import numpy as np\nfrom math import floor\n", None),
    ("# import stm.x\ns = 'from stm import y'\n", None),
    ("import stmx\nfrom stmx import y\n", None),
    ("this is not python (\n", None),
])
def test_stm_import_ast_walk(src, want):
    assert ex._stm_import(src) == want


def test_export_refuses_user_strategy_with_comma_stm_import(home):
    pe._user_strategy(home, "comma_import", "import math, stm.analytics.metrics")
    with pytest.raises(ex.ExportError, match="stm.analytics.metrics"):
        ex.export(home, "comma_import", ex.ExportOptions(reference=False))


# -- library stop_params / long-only strategies ---------------------------------------------------------------------

def test_stop_params_short_false_has_no_allow_short():
    assert "allow_short" not in [p.name for p in stop_params(2.5, short=False)]
    assert [p.name for p in stop_params(2.5)] == ["atr_mult", "atr_n", "allow_short"]
    assert [p.name for p in stop_params(None)] == ["allow_short"]
    assert stop_params(None, short=False) == []


@pytest.mark.parametrize("sid", ["ema_pullback", "rsi_turnup_sma200", "rsi2", "ibs_reversion", "momentum_reversal_combo"])
def test_long_only_strategies_have_no_allow_short_and_never_short(sid, ws):
    cls = registry.get_class(sid, ws)
    assert "allow_short" not in [p.name for p in cls.params]
    with pytest.raises(Exception, match="allow_short"):
        registry.create(sid, {"allow_short": True}, store=ws)
    m = generate(MarketSpec(symbols=3, years=3, seed=5), ws)
    r = run_backtest(m, registry.create(sid, store=ws), builtin("Normal"), RunConfig(capital=10_000.0))
    assert len(r.trades) and set(r.trades["side"]) == {"long"}


def _old_preset(home, values):
    p = userstore.presets_dir(home, "momentum_reversal_combo")
    p.mkdir(parents=True, exist_ok=True)
    (p / "old.yaml").write_text(yaml.safe_dump({"values": values}), encoding="utf-8")


def test_old_preset_with_allow_short_loads(home):
    _old_preset(home, {"allow_short": True, "atr_mult": 3.0, "rsi_entry": 12.0})
    s = registry.create("momentum_reversal_combo@old", store=home)
    assert s.param_values["rsi_entry"] == 12.0 and "allow_short" not in s.param_values


def test_old_preset_with_allow_short_logs_a_warning(home, caplog):
    """a removed param in a saved preset is ignored AND a warning is logged."""
    _old_preset(home, {"allow_short": True})
    with caplog.at_level(logging.WARNING):
        registry.create("momentum_reversal_combo@old", store=home)
    assert "allow_short" in caplog.text


# -- pivot_reversal short branch ------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pivot_env(tmp_path_factory):
    from stm import config
    from stm.workspace.store import Store
    st = Store.from_config(config.load(tmp_path_factory.mktemp("pv")))
    st.init()
    return st, generate(MarketSpec(symbols=4, years=4, seed=3), st)


def _pv(pivot_env, **p):
    st, m = pivot_env
    return run_backtest(m, registry.create("pivot_reversal", p or None, store=st), builtin("Normal"), RunConfig(capital=10_000.0))


def test_pivot_reversal_shorts_only_when_allowed(pivot_env):
    off, on, default = _pv(pivot_env, allow_short=False), _pv(pivot_env, allow_short=True), _pv(pivot_env)
    assert set(off.trades["side"]) == {"long"} and len(off.trades) == 96
    assert default.trades.equals(off.trades) and default.equity.equals(off.equity)      # default is off
    sh = on.trades[on.trades["side"] == "short"]
    assert len(sh) > 5 and set(sh["tag"]) == {"pivot_low_break"}
    assert (sh["exit_time"] >= sh["entry_time"]).all()
    assert set(on.trades.loc[on.trades["side"] == "long", "tag"]) == {"pivot_high_break"}


SEQ_SCRIPT = """import sys, json
sys.modules['stm'] = None
pkg, bars_csv, lo = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, pkg)
import pandas as pd, stm_runtime
df = pd.read_csv(bars_csv, parse_dates=['timestamp'])
r = stm_runtime.Runner(stm_runtime.load(pkg))        # ONE runner: pivot_reversal keeps its pivots in per-symbol state
print(json.dumps([[s['type'] for s in r.signals({'AAA': df.iloc[:c].reset_index(drop=True)}, positions={'AAA': 0}, equity=10000)]
                  for c in range(lo, len(df) + 1)]))
"""


def _seq_in_process(home, manifest, files, df, lo):
    from stm.strategies.base import Context
    inst = ex.instantiate(manifest, files)
    state, out = {}, []
    for c in range(lo, len(df) + 1):
        d = df.iloc[:c].reset_index(drop=True)
        arrays = {k: d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")}
        ts = pd.DatetimeIndex(d["timestamp"])
        ctx = Context("AAA", arrays, ts, None, session=ts.normalize().to_numpy(), periods_per_year=252.0)
        ctx.n_symbols, ctx.state, ctx.t = 1, state, len(d) - 1
        if c == lo:
            inst.init(ctx)
        out.append([type(x).__name__ for x in (inst.on_bar(ctx) or [])])
    return out


def _bars_with_distinct_highs(n=500, seed=9):
    """pe._daily_bars has tied highs (open = previous close), so no strict pivot ever forms there."""
    import numpy as np
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, n)))
    o = c * (1 + rng.normal(0, 0.004, n))
    return pd.DataFrame({"timestamp": pd.bdate_range("2019-01-01", periods=n), "open": o,
                         "high": np.maximum(o, c) * (1 + rng.uniform(0.001, 0.01, n)),
                         "low": np.minimum(o, c) * (1 - rng.uniform(0.001, 0.01, n)), "close": c, "volume": 1e6})


def _zip_vs_stm(home, tmp_path, opts):
    import subprocess
    import sys
    pkg = pe.unzip(ex.export(home, "pivot_reversal", opts), tmp_path / "z")
    manifest, files = ex.build_manifest(home, "pivot_reversal", opts)
    df = _bars_with_distinct_highs()
    csv, script = tmp_path / "bars.csv", tmp_path / "seq.py"
    df.to_csv(csv, index=False)
    script.write_text(SEQ_SCRIPT, encoding="utf-8")
    r = subprocess.run([sys.executable, "-I", str(script), str(pkg), str(csv), "60"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    return manifest, json.loads(r.stdout.strip().splitlines()[-1]), _seq_in_process(home, manifest, files, df, 60)


def test_pivot_reversal_exports_and_zip_runner_matches_stm(home, tmp_path):
    manifest, got, want = _zip_vs_stm(home, tmp_path, ex.ExportOptions(reference=False))
    assert manifest["params"]["values"]["allow_short"] is False
    assert got == want and any(want)
    assert not any("Short" in t for w in want for t in w)


def test_pivot_reversal_short_branch_in_zip_runner(home, tmp_path):
    """allow_short on (saved preset): the exported package shorts exactly where STM does."""
    cls = registry.get_class("pivot_reversal", home)
    userstore.save_preset(home, "pivot_reversal", "shorty", {"allow_short": True}, cls)
    manifest, got, want = _zip_vs_stm(home, tmp_path, ex.ExportOptions(reference=False, preset="shorty"))
    assert manifest["params"]["values"]["allow_short"] is True
    assert got == want and any("Short" in t for w in want for t in w)


# -- mix 1 uncalibrated warning -------------------------------------------------------------------------------------

def _ids(ws):
    return [x["id"] for x in storage.list_saved(ws)]


def _wait(c, ref):
    end = time.time() + 120
    while time.time() < end:
        j = c.get(ref["url"]).json()
        if j["status"] in ("done", "error", "cancelled"):
            return j
        time.sleep(0.1)
    raise AssertionError("timeout")


def test_cache_does_not_leak_between_homes(tmp_path):
    """Two workspaces in one process each see their own market data although datasets() is cached."""
    import mdfix
    from stm import config
    from stm.workspace.store import Store
    a, b = (Store.from_config(config.load(tmp_path / n)) for n in "ab")
    a.init()
    b.init()
    s = build.datasets()["presets"]["real-us-stocks"]["symbols"][0]
    info = build.datasets()["symbols"][s]
    mdfix.put_daily(a.market_data_dir, info["source"], s, 1, 100.0, 0.01, 300, info["session"])
    assert mdstore.scan(a.market_data_dir) and not mdstore.scan(b.market_data_dir)
    cov_a = build.coverage(a.market_data_dir, "real-us-stocks")
    cov_b = build.coverage(b.market_data_dir, "real-us-stocks")
    assert s not in cov_a["missing"] and s in cov_b["missing"]


# -- sessions / refresh_meta ---------------------------------------------------------------------------------------

def test_tse_in_session_correct_and_no_pandas_deprecation():
    import warnings
    ts = pd.Series(pd.to_datetime(["2024-11-04 11:29", "2024-11-04 12:00", "2024-11-04 14:59", "2024-11-04 15:10"]))
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", DeprecationWarning)
        got = sessions.in_session(ts, mdfix.TSE).tolist()
        sessions.in_session(ts, sessions.get("us"))
    assert got[0] and not got[1] and got[2]          # lunch break is out, the last pre-close minute is in


def test_refresh_meta_keeps_months_done_with_no_bars_and_drops_empty_timeframe(tmp_path):
    base = {"vendor_symbol": "X"}
    m = mdstore.refresh_meta(tmp_path, "alpaca", "ZZZ", base, "1Day")
    assert "1Day" not in m["timeframes"]                                   # nothing stored, nothing recorded
    m = mdstore.refresh_meta(tmp_path, "alpaca", "ZZZ", base, "1Day", months_done=["2024-01"], missing_ranges=[])
    assert m["timeframes"]["1Day"]["months_done"] == ["2024-01"]
    m = mdstore.refresh_meta(tmp_path, "alpaca", "ZZZ", base, "1Day")        # a later call must not forget them
    assert m["timeframes"]["1Day"]["months_done"] == ["2024-01"]
    assert mdstore.read_meta(tmp_path, "alpaca", "ZZZ")["timeframes"]["1Day"]["months_done"] == ["2024-01"]


# -- fileio ---------------------------------------------------------------------------------------------------------

def test_write_atomic_cleans_tmp_on_any_error(tmp_path, monkeypatch):
    f = tmp_path / "a.txt"
    f.write_text("old", encoding="utf-8")

    def boom(*a, **k):
        raise OSError(28, "No space left")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        fileio.write_atomic(f, "new")
    assert f.read_text(encoding="utf-8") == "old" and not list(tmp_path.glob("*.tmp"))


def test_write_atomic_cleans_tmp_when_permission_error_persists(tmp_path, monkeypatch):
    f = tmp_path / "a.txt"

    def busy(*a, **k):
        raise PermissionError("busy")
    monkeypatch.setattr(os, "replace", busy)
    monkeypatch.setattr(fileio.time, "sleep", lambda s: None)
    with pytest.raises(PermissionError):
        fileio.write_atomic(f, "x")
    assert not list(tmp_path.glob("*.tmp"))


def test_read_text_retries_permission_error_then_succeeds(tmp_path, monkeypatch):
    f = tmp_path / "r.txt"
    f.write_text("hello", encoding="utf-8")
    real, n = type(f).read_text, {"n": 0}

    def flaky(self, *a, **k):
        if n["n"] < 3:
            n["n"] += 1
            raise PermissionError("replace in progress")
        return real(self, *a, **k)
    monkeypatch.setattr(type(f), "read_text", flaky)
    monkeypatch.setattr(fileio.time, "sleep", lambda s: None)
    assert fileio.read_text(f) == "hello" and n["n"] == 3


def test_read_text_gives_up_on_persistent_denial_and_passes_other_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(fileio.time, "sleep", lambda s: None)
    with pytest.raises(FileNotFoundError):
        fileio.read_text(tmp_path / "missing.txt")
    f = tmp_path / "p.txt"
    f.write_text("x", encoding="utf-8")

    def denied(self, *a, **k):
        raise PermissionError("denied")
    monkeypatch.setattr(type(f), "read_text", denied)
    with pytest.raises(PermissionError):
        fileio.read_text(f)


def test_users_of_read_text_still_round_trip(home, tmp_path):
    from stm import config
    c = config.load(tmp_path / "cfg")
    assert config.load(tmp_path / "cfg").data == c.data
    from stm.engine.risk import store as rstore
    prof = rstore.load(home, "Normal") if hasattr(rstore, "load") else None
    assert prof is not None
    userstore.create(home, "rt1", kind_="yaml", content=pe.REGIME_YAML)
    assert userstore.params_file(home, "rt1")["values"] is not None


# -- export _stm_import ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("src,want", [
    ("import math, stm.analytics.metrics\n", "stm.analytics.metrics"),
    ("import os; import stm.x\n", "stm.x"),
    ("from stm import x\n", "stm"),
    ("from stm.engine import y\n", "stm.engine"),
    ("import stm\n", "stm"),
    ("def f():\n    import stm.z\n", "stm.z"),
    ("import math as m, stm.q as q\n", "stm.q"),
    ("from . import a\nfrom .b import c\nfrom .. import d\n", None),
    ("import stm_runtime\nfrom stm_runtime import Strategy\nimport stm_runtime.x\n", None),
    ("import numpy as np\nfrom math import floor\n", None),
    ("# import stm.x\ns = 'from stm import y'\n", None),
    ("import stmx\nfrom stmx import y\n", None),
    ("this is not python (\n", None),
])
def test_stm_import_ast_walk(src, want):
    assert ex._stm_import(src) == want


def test_export_refuses_user_strategy_with_comma_stm_import(home):
    pe._user_strategy(home, "comma_import", "import math, stm.analytics.metrics")
    with pytest.raises(ex.ExportError, match="stm.analytics.metrics"):
        ex.export(home, "comma_import", ex.ExportOptions(reference=False))


# -- library stop_params / long-only strategies ---------------------------------------------------------------------

def test_stop_params_short_false_has_no_allow_short():
    assert "allow_short" not in [p.name for p in stop_params(2.5, short=False)]
    assert [p.name for p in stop_params(2.5)] == ["atr_mult", "atr_n", "allow_short"]
    assert [p.name for p in stop_params(None)] == ["allow_short"]
    assert stop_params(None, short=False) == []


@pytest.mark.parametrize("sid", ["ema_pullback", "rsi_turnup_sma200", "rsi2", "ibs_reversion", "momentum_reversal_combo"])
def test_long_only_strategies_have_no_allow_short_and_never_short(sid, ws):
    cls = registry.get_class(sid, ws)
    assert "allow_short" not in [p.name for p in cls.params]
    with pytest.raises(Exception, match="allow_short"):
        registry.create(sid, {"allow_short": True}, store=ws)
    m = generate(MarketSpec(symbols=3, years=3, seed=5), ws)
    r = run_backtest(m, registry.create(sid, store=ws), builtin("Normal"), RunConfig(capital=10_000.0))
    assert len(r.trades) and set(r.trades["side"]) == {"long"}


def _old_preset(home, values):
    p = userstore.presets_dir(home, "momentum_reversal_combo")
    p.mkdir(parents=True, exist_ok=True)
    (p / "old.yaml").write_text(yaml.safe_dump({"values": values}), encoding="utf-8")


def test_old_preset_with_allow_short_loads(home):
    _old_preset(home, {"allow_short": True, "atr_mult": 3.0, "rsi_entry": 12.0})
    s = registry.create("momentum_reversal_combo@old", store=home)
    assert s.param_values["rsi_entry"] == 12.0 and "allow_short" not in s.param_values


def test_old_preset_with_allow_short_logs_a_warning(home, caplog):
    """a removed param in a saved preset is ignored AND a warning is logged."""
    _old_preset(home, {"allow_short": True})
    with caplog.at_level(logging.WARNING):
        registry.create("momentum_reversal_combo@old", store=home)
    assert "allow_short" in caplog.text


# -- pivot_reversal short branch ------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pivot_env(tmp_path_factory):
    from stm import config
    from stm.workspace.store import Store
    st = Store.from_config(config.load(tmp_path_factory.mktemp("pv")))
    st.init()
    return st, generate(MarketSpec(symbols=4, years=4, seed=3), st)


def _pv(pivot_env, **p):
    st, m = pivot_env
    return run_backtest(m, registry.create("pivot_reversal", p or None, store=st), builtin("Normal"), RunConfig(capital=10_000.0))


def test_pivot_reversal_shorts_only_when_allowed(pivot_env):
    off, on, default = _pv(pivot_env, allow_short=False), _pv(pivot_env, allow_short=True), _pv(pivot_env)
    assert set(off.trades["side"]) == {"long"} and len(off.trades) == 96
    assert default.trades.equals(off.trades) and default.equity.equals(off.equity)      # default is off
    sh = on.trades[on.trades["side"] == "short"]
    assert len(sh) > 5 and set(sh["tag"]) == {"pivot_low_break"}
    assert (sh["exit_time"] >= sh["entry_time"]).all()
    assert set(on.trades.loc[on.trades["side"] == "long", "tag"]) == {"pivot_high_break"}


SEQ_SCRIPT = """import sys, json
sys.modules['stm'] = None
pkg, bars_csv, lo = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, pkg)
import pandas as pd, stm_runtime
df = pd.read_csv(bars_csv, parse_dates=['timestamp'])
r = stm_runtime.Runner(stm_runtime.load(pkg))        # ONE runner: pivot_reversal keeps its pivots in per-symbol state
print(json.dumps([[s['type'] for s in r.signals({'AAA': df.iloc[:c].reset_index(drop=True)}, positions={'AAA': 0}, equity=10000)]
                  for c in range(lo, len(df) + 1)]))
"""


def _seq_in_process(home, manifest, files, df, lo):
    from stm.strategies.base import Context
    inst = ex.instantiate(manifest, files)
    state, out = {}, []
    for c in range(lo, len(df) + 1):
        d = df.iloc[:c].reset_index(drop=True)
        arrays = {k: d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")}
        ts = pd.DatetimeIndex(d["timestamp"])
        ctx = Context("AAA", arrays, ts, None, session=ts.normalize().to_numpy(), periods_per_year=252.0)
        ctx.n_symbols, ctx.state, ctx.t = 1, state, len(d) - 1
        if c == lo:
            inst.init(ctx)
        out.append([type(x).__name__ for x in (inst.on_bar(ctx) or [])])
    return out


def _bars_with_distinct_highs(n=500, seed=9):
    """pe._daily_bars has tied highs (open = previous close), so no strict pivot ever forms there."""
    import numpy as np
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, n)))
    o = c * (1 + rng.normal(0, 0.004, n))
    return pd.DataFrame({"timestamp": pd.bdate_range("2019-01-01", periods=n), "open": o,
                         "high": np.maximum(o, c) * (1 + rng.uniform(0.001, 0.01, n)),
                         "low": np.minimum(o, c) * (1 - rng.uniform(0.001, 0.01, n)), "close": c, "volume": 1e6})


def _zip_vs_stm(home, tmp_path, opts):
    import subprocess
    import sys
    pkg = pe.unzip(ex.export(home, "pivot_reversal", opts), tmp_path / "z")
    manifest, files = ex.build_manifest(home, "pivot_reversal", opts)
    df = _bars_with_distinct_highs()
    csv, script = tmp_path / "bars.csv", tmp_path / "seq.py"
    df.to_csv(csv, index=False)
    script.write_text(SEQ_SCRIPT, encoding="utf-8")
    r = subprocess.run([sys.executable, "-I", str(script), str(pkg), str(csv), "60"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    return manifest, json.loads(r.stdout.strip().splitlines()[-1]), _seq_in_process(home, manifest, files, df, 60)


def test_pivot_reversal_exports_and_zip_runner_matches_stm(home, tmp_path):
    manifest, got, want = _zip_vs_stm(home, tmp_path, ex.ExportOptions(reference=False))
    assert manifest["params"]["values"]["allow_short"] is False
    assert got == want and any(want)
    assert not any("Short" in t for w in want for t in w)


def test_pivot_reversal_short_branch_in_zip_runner(home, tmp_path):
    """allow_short on (saved preset): the exported package shorts exactly where STM does."""
    cls = registry.get_class("pivot_reversal", home)
    userstore.save_preset(home, "pivot_reversal", "shorty", {"allow_short": True}, cls)
    manifest, got, want = _zip_vs_stm(home, tmp_path, ex.ExportOptions(reference=False, preset="shorty"))
    assert manifest["params"]["values"]["allow_short"] is True
    assert got == want and any("Short" in t for w in want for t in w)


# -- mix 1 uncalibrated warning -------------------------------------------------------------------------------------

def _ids(ws):
    return [x["id"] for x in storage.list_saved(ws)]


def _wait(c, ref):
    end = time.time() + 120
    while time.time() < end:
        j = c.get(ref["url"]).json()
        if j["status"] in ("done", "error", "cancelled"):
            return j
        time.sleep(0.1)
    raise AssertionError("timeout")
