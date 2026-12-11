"""QA: old data still loads (AC2), new export is regime-free (AC3), delete API (AC5/AC6 server side)."""

import json
import logging
import threading
import time
import zipfile

import pytest
import yaml
from fastapi.testclient import TestClient

from stm.api.app import create_app
from stm.engine.risk import store as riskstore
from stm.engine.risk.profile import RiskProfile, builtin
from stm.strategies import examples, registry, userstore
from stm.strategies.params import ParamError
from stm.workspace import export as ex

YAML = """id: {id}
version: "1"
params:
  n: {{type: int, default: 5, min: 2, max: 30}}
entry_long: "close > sma(close, n)"
exit_long: "close < sma(close, n)"
{extra}
"""


def test_default_normal_profile_has_no_regime_rule():
    assert "regime_multipliers" not in builtin("Normal").rules


def test_old_profile_loads_with_warning_and_unknown_rule_errors(caplog):
    with caplog.at_level(logging.WARNING):
        p = RiskProfile.from_dict({"name": "old", "rules": {"regime_multipliers": {"on": True}}})
    assert "regime_multipliers" in caplog.text and "regime_multipliers" not in p.rules
    with pytest.raises(ParamError):
        RiskProfile.from_dict({"name": "bad", "rules": {"nonsense_rule": {"on": True}}})


def test_old_normal_yaml_on_disk_loads(ws, caplog):
    d = builtin("Normal").to_dict()
    d["name"] = "OldNormal"
    d["rules"]["regime_multipliers"] = {"on": True, "bull": 1.0, "bear": 0.5}
    (ws.risk_profiles_dir).mkdir(parents=True, exist_ok=True)
    (ws.risk_profiles_dir / "OldNormal.yaml").write_text(yaml.safe_dump(d), encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        p = riskstore.load(ws, "OldNormal")
    assert "regime_multipliers" not in p.rules and "regime_multipliers" in caplog.text


def test_yaml_regime_key_ignored_with_warning_other_key_errors(ws, caplog):
    userstore.create(ws, "gx", kind_="yaml", content=YAML.format(id="gx", extra="regime: [bull, range]"))
    with caplog.at_level(logging.WARNING):
        s = registry.create("gx", store=ws)
    assert s is not None and "regime" in caplog.text
    with pytest.raises(Exception):
        userstore.create(ws, "gy", kind_="yaml", content=YAML.format(id="gy", extra="bogus_key: 1"))
        registry.create("gy", store=ws)


def test_old_param_regime_mode_ignored_with_warning(ws, caplog):
    examples.install(ws)
    with caplog.at_level(logging.WARNING):
        s = registry.create("ema_cross_rsi", {"regime_mode": "range"}, store=ws)
    assert "regime_mode" in caplog.text and s
    with pytest.raises(ParamError):
        registry.create("ema_cross_rsi", {"bogus": 1}, store=ws)


def test_rsi_pullback_has_gate_not_regime(ws):
    examples.install(ws)
    src = userstore.read_file(ws, "rsi_pullback", "strategy.yaml")
    assert "regime:" not in src and "gate:" in src


def test_new_export_regime_free_and_verifies(ws):
    examples.install(ws)
    path = ex.export(ws, "rsi_pullback", ex.ExportOptions(format="zip"))
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        man = json.loads(z.read(next(n for n in names if n.endswith("/manifest.json"))))
    assert not any(n.endswith(("regime.py", "labels.py")) for n in names)
    assert "uses_regime" not in json.dumps(man) and man["runtime_version"] == 4 and man["format_version"] == 1
    assert ex.verify(ws, path)["ok"]


def test_old_zip_still_verifies(ws, tmp_path):
    examples.install(ws)
    src = ex.export(ws, "ema_cross_rsi", ex.ExportOptions(format="zip"))
    old = tmp_path / "old.zip"
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(old, "w") as zo:
        top = zi.namelist()[0].split("/")[0]
        for n in zi.namelist():
            data = zi.read(n)
            if n.endswith("/manifest.json"):
                m = json.loads(data)
                m["runtime_version"] = 3
                m["strategy"]["uses_regime"] = True
                m.setdefault("risk", {}).setdefault("profile", {}).setdefault("rules", {})["regime_multipliers"] = {"on": True}
                data = json.dumps(m).encode()
            zo.writestr(n, data)
        zo.writestr(f"{top}/stm_runtime/regime.py", "# old\n")
        zo.writestr(f"{top}/stm_runtime/labels.py", "# old\n")
    assert ex.verify(ws, old)["ok"]


# -- delete (server side) --------------------------------------------------------------------------------

@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as c:
        c.stm = c.app.state.stm
        yield c


def _wait(c, ref):
    for _ in range(900):
        j = c.get(ref["url"]).json()
        if j["status"] in ("done", "error"):
            assert j["status"] == "done", j
            return j["result"]
        time.sleep(0.1)
    raise AssertionError("timeout")


def _run(c, sid, market):
    r = c.post("/api/backtest", json={"strategy": sid, "market_id": market})
    assert r.status_code == 200, r.text
    return _wait(c, r.json())["run_id"]


def test_delete_flow(client):
    st = client.stm.store
    res = _wait(client, client.post("/api/markets", json={"symbols": 2, "years": 2, "seed": 5}).json())
    market = res.get("id") or res["market_id"]
    for sid in ("aa", "bb"):
        userstore.create(st, sid, kind_="yaml", content=YAML.format(id=sid, extra=""))
    a1, a2, b1 = _run(client, "aa", market), _run(client, "aa", market), _run(client, "bb", market)
    pv = client.post("/api/strategies/delete-preview", json={"ids": ["aa", "bb", "ema_cross_rsi", "nope"]}).json()["items"]
    kinds = {i["id"]: (i["kind"], i["runs"]) for i in pv}
    assert kinds["aa"] == ("mine", 2) and kinds["bb"] == ("mine", 1) and kinds["nope"][0] == "gone"
    out = client.post("/api/strategies/delete", json={"ids": ["donchian_breakout"]}).json()   # library refused
    assert out["deleted"] == [] and out["failed"]
    for bad in ("../x", "..", "a/b", ""):   # traversal ids never delete anything
        o = client.post("/api/strategies/delete", json={"ids": [bad]})
        assert not (o.status_code == 200 and o.json()["deleted"])
    o = client.post("/api/runs/delete", json={"ids": ["../../x", "xx"]})
    assert not (o.status_code == 200 and o.json()["deleted"])
    gate = threading.Event()
    client.stm.jobs.submit("backtest", "x", lambda ctx: gate.wait(20), "aa")   # running job blocks its strategy
    time.sleep(0.3)
    out = client.post("/api/strategies/delete", json={"ids": ["aa", "bb"]}).json()
    assert out["skipped_running"] == ["aa"] and out["deleted"] == ["bb"] and out["runs_deleted"] == 1
    assert st.strategy_dir("aa").is_dir() and not st.strategy_dir("bb").exists()
    gate.set()
    time.sleep(0.5)
    out = client.post("/api/strategies/delete", json={"ids": ["aa"], "delete_runs": False}).json()   # box unticked
    assert out["deleted"] == ["aa"] and out["runs_deleted"] == 0
    ids = [r["run_id"] for r in client.get("/api/runs").json()]
    assert a1 in ids and a2 in ids and b1 not in ids
    out = client.post("/api/runs/delete", json={"ids": [a1, a2]}).json()
    assert sorted(out["deleted"]) == sorted([a1, a2]) and not st.run_dir(a1).exists()
    assert a1 not in [r["run_id"] for r in client.get("/api/runs").json()]
    assert client.post("/api/strategies/delete", json={"ids": ["aa"]}).json()["failed"] == []   # already gone


def test_true_regime_analytics_still_render(client):
    res = _wait(client, client.post("/api/markets", json={"symbols": 2, "years": 3, "seed": 8}).json())
    market = res.get("id") or res["market_id"]
    userstore.create(client.stm.store, "rg", kind_="yaml", content=YAML.format(id="rg", extra=""))
    rid = _run(client, "rg", market)
    d = client.get(f"/api/runs/{rid}").json()
    assert d["summary"]["detailed"]["by_true_regime"]
    html = (client.stm.store.run_dir(rid) / "report.html").read_text(encoding="utf-8")
    assert "Index regime" in html and "regime" in html.lower()
    assert "Detected" not in html and "detected regime" not in html.lower()
