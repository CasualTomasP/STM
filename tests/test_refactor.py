"""M6 acceptance: atomic + locked writes, hardened fileio, jobs list, days-per-year in carry and Monte Carlo, export names,
module cache, one backtest pipeline (CLI / API / MCP path), blocking routes do not stall the event loop."""

import json
import math
import os
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from stm import config
from stm.api.app import create_app
from stm.engine.risk import store as rstore
from stm.engine.risk.profile import builtin
from stm.generator import MarketSpec, generate, storage
from stm.strategies import examples, userstore
from stm.workspace import fileio
from stm.workspace.cli import app as cli_app
from stm.workspace.store import Store

CODE = '''from stm import Strategy, Int, Long


class Probe(Strategy):
    id = "probe"; version = "0.1"
    params = [Int("n", 5, min=2, max=20)]
    # rev {rev}

    def on_bar(self, ctx):
        return []
'''


@pytest.fixture
def home(ws):
    examples.install(ws)
    return ws


# -- 1. atomic + locked writes ---------------------------------------------------------------------------

def test_failed_replace_leaves_the_old_file_intact(home, monkeypatch):
    userstore.create(home, "probe", kind_="python", content=CODE.format(rev=0))
    d = userstore.sdir(home, "probe")
    before = {n: (d / n).read_bytes() for n in ("strategy.py", "meta.json")}
    real = os.replace

    def boom(src, dst, *a, **k):
        if str(dst).endswith(("strategy.py", "meta.json")):
            raise OSError("disk full")
        return real(src, dst, *a, **k)

    monkeypatch.setattr(fileio.os, "replace", boom)
    with pytest.raises(OSError):
        userstore.save_file(home, "probe", "strategy.py", CODE.format(rev=1))
    monkeypatch.undo()
    assert {n: (d / n).read_bytes() for n in before} == before          # never a half-written file
    assert json.loads((d / "meta.json").read_text(encoding="utf-8"))["version"] == "0.1"
    assert not list(d.glob("*.lock"))                                     # lock released after the failure


def test_failed_replace_leaves_no_temp_file_behind(home, monkeypatch):
    userstore.create(home, "probe", kind_="python", content=CODE.format(rev=0))
    d = userstore.sdir(home, "probe")
    monkeypatch.setattr(fileio.os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        userstore.save_file(home, "probe", "strategy.py", CODE.format(rev=1))
    monkeypatch.undo()
    assert not list(d.glob("*.tmp")), list(d.glob("*.tmp"))


def test_concurrent_saves_never_lose_a_version(home):
    userstore.create(home, "probe", kind_="python", content=CODE.format(rev=0))
    n, errs = 8, []

    def work(i):
        try:
            userstore.save_file(home, "probe", "strategy.py", CODE.format(rev=i + 1), message=f"w{i}")
        except Exception as exc:  # noqa: BLE001
            errs.append(exc)

    ts = [threading.Thread(target=work, args=(i,)) for i in range(n)]
    [t.start() for t in ts]
    [t.join(60) for t in ts]
    assert not errs, errs
    meta = json.loads((userstore.sdir(home, "probe") / "meta.json").read_text(encoding="utf-8"))
    assert meta["version"] == f"0.{1 + n}"
    hist = sorted(p.name for p in (userstore.sdir(home, "probe") / "history").iterdir())
    assert len(hist) >= n, hist                                          # every saved version has a snapshot


def _risk_hammer(home):
    prof = builtin("Normal").copy(name="stress")
    rstore.save(home, prof)
    stop, bad, denied = threading.Event(), [], []

    def reader():
        while not stop.is_set():
            try:
                p = rstore.load(home, "stress")
                if len(p.rules) != len(builtin("Normal").rules):
                    bad.append("rules missing")
            except PermissionError as exc:   # Windows: the file is being replaced under an unlocked reader
                denied.append(repr(exc))
            except Exception as exc:  # noqa: BLE001
                bad.append(repr(exc))

    def writer(i):
        p = rstore.load(home, "stress")
        rules = json.loads(json.dumps(p.to_dict()["rules"]))
        rules["max_heat"]["pct"] = 3.0 + i * 0.5
        from stm.engine.risk.profile import RiskProfile
        d = p.to_dict()
        d["rules"] = rules
        rstore.save(home, RiskProfile.from_dict(d))

    rs = [threading.Thread(target=reader) for _ in range(3)]
    ws_ = [threading.Thread(target=writer, args=(i,)) for i in range(6)]
    [t.start() for t in rs + ws_]
    [t.join(60) for t in ws_]
    stop.set()
    [t.join(10) for t in rs]
    return bad, denied


def test_risk_profile_saves_are_locked_and_readers_never_see_half_a_file(home):
    bad, _ = _risk_hammer(home)
    assert not bad, bad[:3]
    assert rstore.load(home, "stress").version != "1.0"


def test_risk_profile_reader_never_gets_permission_error(home):
    _, denied = _risk_hammer(home)
    assert not denied, denied[:2]


def test_config_writes_atomically(tmp_path, monkeypatch):
    cfg = config.load(tmp_path)
    src = __import__("inspect").getsource(config)
    assert "write_atomic" in src and ".write_text(" not in src.split("def default_config_text")[0].split("class ")[-1]


# -- 2. fileio hardening --------------------------------------------------------------------------------------------

def test_locked_serialises_threads(tmp_path):
    f = tmp_path / "counter.txt"
    f.write_text("0", encoding="utf-8")

    def bump():
        for _ in range(15):
            with fileio.locked(f):
                v = int(f.read_text(encoding="utf-8"))
                time.sleep(0.001)
                fileio.write_atomic(f, str(v + 1))

    ts = [threading.Thread(target=bump) for _ in range(8)]
    [t.start() for t in ts]
    [t.join(120) for t in ts]
    assert int(f.read_text(encoding="utf-8")) == 8 * 15


def test_locked_survives_permission_error_on_windows_delete_window(tmp_path, monkeypatch):
    real_open, calls = os.open, {"n": 0}

    def flaky(path, flags, *a, **k):
        if str(path).endswith(".lock") and calls["n"] < 3:
            calls["n"] += 1
            raise PermissionError(13, "pending delete")
        return real_open(path, flags, *a, **k)

    monkeypatch.setattr(fileio.os, "open", flaky)
    with fileio.locked(tmp_path / "x.json", timeout=5):
        pass
    assert calls["n"] == 3


def test_stale_lock_is_taken_over_once(tmp_path):
    target = tmp_path / "x.json"
    lock = Path(str(target) + ".lock")
    lock.write_text("", encoding="utf-8")
    old = time.time() - fileio.STALE_LOCK_SECONDS - 5
    os.utime(lock, (old, old))
    t0 = time.monotonic()
    with fileio.locked(target, timeout=5):
        assert lock.exists()
    assert time.monotonic() - t0 < 2
    assert not lock.exists() and not list(tmp_path.glob("*.stale"))


def test_live_lock_times_out_instead_of_being_stolen(tmp_path):
    target = tmp_path / "x.json"
    with fileio.locked(target):
        with pytest.raises(TimeoutError):
            with fileio.locked(target, timeout=0.3):
                pass


def test_write_atomic_temp_name_is_per_thread(tmp_path, monkeypatch):
    names = set()
    real = Path.write_text

    def spy(self, *a, **k):
        names.add(self.name)
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "write_text", spy)
    f = tmp_path / "a.txt"
    ts = [threading.Thread(target=fileio.write_atomic, args=(f, f"v{i}" * 1000)) for i in range(6)]
    [t.start() for t in ts]
    [t.join(30) for t in ts]
    assert len(names) == 6 and f.read_text(encoding="utf-8") in {f"v{i}" * 1000 for i in range(6)}


def test_jobs_list_survives_concurrent_submits():
    from stm.api.jobs import JobManager
    jm = JobManager(workers=2, keep=500)
    stop, errs = threading.Event(), []

    def lister():
        while not stop.is_set():
            try:
                jm.list()
            except Exception as exc:  # noqa: BLE001  (RuntimeError: dict changed size during iteration)
                errs.append(exc)

    ts = [threading.Thread(target=lister) for _ in range(3)]
    [t.start() for t in ts]
    for i in range(400):
        jm.submit("x", f"j{i}", lambda ctx: 1)
    stop.set()
    [t.join(10) for t in ts]
    assert not errs, errs[:1]


# -- 3. runtime files / export names / module cache -----------------------------------------------------------------

def test_same_second_exports_do_not_collide(home):
    from stm.workspace import export as ex
    paths = {ex.export(home, "donchian_breakout", ex.ExportOptions(reference=False, format="bundle")) for _ in range(4)}
    assert len(paths) == 4 and all(p.exists() for p in paths)


def test_load_python_drops_the_previous_module_of_the_same_strategy(home):
    import sys
    userstore.create(home, "probe", kind_="python", content=CODE.format(rev=0))
    d = userstore.sdir(home, "probe")
    userstore.load_python(d / "strategy.py", "probe")
    for rev in (1, 2, 3):
        userstore.save_file(home, "probe", "strategy.py", CODE.format(rev=rev))
        userstore.load_python(d / "strategy.py", "probe")
    mine = [m for m in sys.modules if m.startswith("stm_user_probe_")]
    assert len(mine) == 1, mine


def test_pyinstaller_spec_and_release_script_collect_the_runtime_folder():
    root = Path(__file__).resolve().parents[1]
    spec = (root / "scripts" / "stm.spec").read_text(encoding="utf-8")
    assert "runtime" in spec, "PyInstaller spec must ship workspace/runtime/*.py as data"
    toml = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert "workspace/runtime/*" in toml


# -- 4. days per year ------------------------------------------------------------------------------------------------

def test_monte_carlo_sharpe_uses_market_days_per_year(monkeypatch):
    from stm.robustness import montecarlo
    r = np.random.default_rng(1).normal(0.0005, 0.01, 400)

    class Base:
        def __init__(self, dpy):
            self.days_per_year, self.daily_returns, self.metrics = dpy, r, {}

    out = {}
    for dpy in (252.0, 260.0):
        si = SimpleNamespace(base_run=lambda dpy=dpy: Base(dpy), store=None, strategy="x")
        res = montecarlo.statistical(si, n_trials=1)
        out[dpy] = res.details["sharpe_annual"]
    assert out[260.0] / out[252.0] == pytest.approx(math.sqrt(260 / 252), rel=1e-9)


def test_runner_financing_uses_market_days_per_year(home):
    from stm.engine.risk.profile import builtin
    from stm.engine.runner import RunConfig, run_backtest
    from stm.strategies import registry
    paid = {}
    for dpy in (252, 260):
        mkt = generate(MarketSpec(symbols=4, years=3, seed=5), home)
        mkt.meta["days_per_year"] = dpy
        prof = builtin("Normal")
        res = run_backtest(mkt, registry.create("ma_cross", store=home, params={"allow_short": True}), prof, RunConfig(capital=10_000.0))
        paid[dpy] = res.config["financing_paid"]
        assert res.days_per_year == dpy
    if paid[252] > 0:
        assert paid[260] / paid[252] == pytest.approx(252 / 260, rel=0.05)


# -- 5/6. Phase B: one pipeline, slow routes do not stall the loop -----------------------------------------------------

def _summary_key(d):
    s = d["summary"] if "summary" in d else d
    return {k: s.get(k) for k in ("net_profit", "trades", "win_rate_pct", "max_drawdown_pct", "return_pct") if k in s}


def test_cli_api_and_mcp_path_give_the_same_run(tmp_path):
    from stm.workspace import runs as runstore
    home = tmp_path / "h"
    st = Store.from_config(config.load(home))
    st.init()
    examples.install(st)
    mkt = generate(MarketSpec(symbols=3, years=2, seed=17), st)
    storage.save(st, mkt)
    cfg = config.load(home)
    r = CliRunner().invoke(cli_app, ["run", "ma_cross", "--market", mkt.id, "--home", str(home), "--no-baseline"])
    assert r.exit_code == 0, r.output
    with TestClient(create_app(home), base_url="http://127.0.0.1") as c:
        j = c.post("/api/backtest", json={"strategy": "ma_cross", "market_id": mkt.id, "params": {}, "baseline": False}).json()
        for _ in range(600):
            st_ = c.get(j["url"]).json()
            if st_["status"] in ("done", "error"):
                break
            time.sleep(0.1)
        assert st_["status"] == "done", st_
        api_id = st_["result"]["run_id"]
    mcp_id = runstore.prepare_backtest(st, cfg, strategy="ma_cross", market_id=mkt.id, baseline=False,
                                       activity_source="claude")().run_id
    import pandas as pd
    ids = sorted(p.name for p in (st.db_dir / "runs").iterdir())
    assert len(ids) == 3
    sums = [json.dumps(_scrub(runstore.load_summary(st, i)), sort_keys=True, default=str) for i in ids]
    assert sums[1] == sums[2], "API and MCP runs of the same strategy / market disagree"
    trades = [pd.read_csv(st.db_dir / "runs" / i / "trades.csv").drop(columns=["detected_regime"], errors="ignore") for i in ids]
    eq = [pd.read_csv(st.db_dir / "runs" / i / "equity.csv") for i in ids]
    for k in (1, 2):                                 # CLI, API and MCP: trades and equity must match
        pd.testing.assert_frame_equal(trades[0], trades[k])
        pd.testing.assert_frame_equal(eq[0], eq[k])
    assert len(trades[0]) > 0
    assert f"Claude ran backtest {mcp_id}" in " ".join(a.message for a in st.recent_activity(20))
    assert api_id in " ".join(a.message for a in st.recent_activity(20))              # the API logs its runs


def _scrub(s):
    s = json.loads(json.dumps(s, default=str))
    s.get("meta", {}).pop("run_id", None)
    s.get("meta", {}).pop("created", None)
    return s


def test_slow_handler_does_not_block_mcp_status(tmp_path, monkeypatch):
    from stm.api.server import start
    home = tmp_path / "h"
    st = Store.from_config(config.load(home))
    st.init()
    storage.save(st, generate(MarketSpec(symbols=2, years=1, seed=3), st))
    real = storage.list_saved

    def slow(store):
        time.sleep(3.0)
        return real(store)

    monkeypatch.setattr(storage, "list_saved", slow)
    server, th, url, pf = start(home, 0 or None)
    try:
        slow_done = {}

        def slow_call():
            t0 = time.time()
            urllib.request.urlopen(url + "/api/markets", timeout=30).read()
            slow_done["t"] = time.time() - t0

        t = threading.Thread(target=slow_call)
        t.start()
        time.sleep(0.5)
        t0 = time.time()
        urllib.request.urlopen(url + "/api/mcp/status", timeout=30).read()
        fast = time.time() - t0
        t.join(30)
        assert slow_done["t"] >= 2.5, "the slow route did not actually run slowly"
        assert fast < 1.0, f"/api/mcp/status waited {fast:.1f} s behind a slow route"
    finally:
        server.should_exit = True
        th.join(10)
