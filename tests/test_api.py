"""API routes for every screen action (generate, run, pin data, validate, probe, robustness, export, run log)."""

import time

import pytest
from fastapi.testclient import TestClient

from stm.api.app import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    home = tmp_path_factory.mktemp("apihome")
    with TestClient(create_app(home), base_url="http://127.0.0.1") as c:
        c.home = home
        yield c


def wait(c, ref, timeout=240):
    url = ref["url"]
    end = time.time() + timeout
    while time.time() < end:
        j = c.get(url).json()
        if j["status"] in ("done", "error", "cancelled"):
            assert j["status"] == "done", j.get("error") or j
            return j["result"]
        time.sleep(0.1)
    raise AssertionError(f"job {url} timed out")


@pytest.fixture(scope="module")
def market_id(client):
    r = client.post("/api/markets", json={"symbols": 3, "years": 3, "seed": 21})
    assert r.status_code == 200, r.text
    res = wait(client, r.json())
    return res["id"] if isinstance(res, dict) and "id" in res else res["market_id"]


@pytest.fixture(scope="module")
def run_ids(client, market_id):
    ids = []
    for params in ({}, {"fast": 10, "slow": 30}):
        r = client.post("/api/backtest", json={"strategy": "ema_cross_rsi", "market_id": market_id, "params": params})
        assert r.status_code == 200, r.text
        ids.append(wait(client, r.json())["run_id"])
    return ids


def test_status_and_pages(client):
    s = client.get("/api/status").json()
    assert s["app"] == "StrategyTestMockUp"
    for page in ("/market", "/strategy", "/backtest", "/robustness", "/robustness/risk", "/runs"):
        r = client.get(page)
        assert r.status_code == 200 and "<html" in r.text.lower(), page
    assert client.get("/static/css/app.css").status_code == 200


def test_market_routes(client, market_id):
    assert any(p["name"] == "realistic" for p in client.get("/api/presets").json())
    assert any(m["id"] == market_id for m in client.get("/api/markets").json())
    detail = client.get(f"/api/markets/{market_id}").json()
    assert detail
    chart = client.get(f"/api/markets/{market_id}/chart", params={"symbol": "SYM01"})
    assert chart.status_code == 200
    ch = chart.json()
    assert ch["start"] == 0 and ch["end"] == ch["bars"] and ch["candles"] and ch["regimes"] and "summary" in ch
    zoom = client.get(f"/api/markets/{market_id}/chart", params={"symbol": "SYM01", "start": 100, "end": 160}).json()
    assert zoom["size"] == "1Day" and len(zoom["candles"]) == 60                  # zoomed in: daily candles
    assert zoom["candles"][0]["a"] == 100 and zoom["candles"][-1]["b"] == 160
    r = client.post(f"/api/markets/{market_id}/export", json={"symbols": ["SYM01"]})
    assert r.status_code == 200
    assert (client.home / "exports" / "market" / f"{market_id}_SYM01.csv").is_file()
    assert client.get("/api/markets/does-not-exist").status_code == 404
    bad = client.post("/api/markets", json={"symbols": 0})
    assert bad.status_code in (400, 422)


def test_backtest_and_run_routes(client, run_ids):
    rid = run_ids[0]
    d = client.get(f"/api/runs/{rid}").json()
    assert d["summary"]["kpi"] and d["chart"] and "trades" in d
    assert client.get(f"/api/runs/{rid}/blocked").status_code == 200
    rep = client.get(f"/api/runs/{rid}/report")
    assert rep.status_code == 200 and "<html" in rep.text.lower()
    assert any(r["run_id"] == rid for r in client.get("/api/runs").json())
    assert client.post(f"/api/runs/{rid}/export").status_code == 200
    assert client.post("/api/runs/export-log", json={"filter": ""}).status_code == 200
    assert any((client.home / "exports" / "runs").iterdir())


def test_backtest_rejects_bad_params(client, market_id):
    r = client.post("/api/backtest", json={"strategy": "ema_cross_rsi", "market_id": market_id,
                                           "params": {"fast": 60, "slow": 50}})
    if r.status_code == 200:          # validation may happen inside the job
        j = r.json()
        end = time.time() + 60
        while client.get(j["url"]).json()["status"] in ("queued", "running") and time.time() < end:
            time.sleep(0.1)
        assert client.get(j["url"]).json()["status"] == "error"
    else:
        assert r.status_code in (400, 422)


def test_compare(client, run_ids):
    r = client.post("/api/runs/compare", json={"run_ids": run_ids})
    assert r.status_code == 200, r.text
    html = client.get(r.json()["url"])
    assert html.status_code == 200 and "Compare 2 runs" in html.text
    assert client.post("/api/runs/compare", json={"run_ids": run_ids[:1]}).status_code in (400, 422)
    assert client.get("/api/compare/..%2Fsecret.html").status_code == 404


def test_strategy_routes(client):
    names = [s["id"] for s in client.get("/api/strategies").json()]
    assert "ema_cross_rsi" in names and "ma_cross" in names
    assert client.post("/api/strategies", json={"id": "api_bot"}).status_code == 200
    f = client.get("/api/strategies/api_bot/files/strategy.py")
    assert f.status_code == 200
    src = f.json()["content"] if isinstance(f.json(), dict) else f.text
    r = client.put("/api/strategies/api_bot/files/strategy.py", json={"content": src + "\n# edit\n", "message": "x"})
    assert r.status_code == 200
    v = wait(client, client.post("/api/strategies/api_bot/validate", json={}).json())
    assert v["ok"]
    p = wait(client, client.post("/api/strategies/api_bot/probe", json={}).json())
    assert p["ok"]
    assert client.post("/api/strategies", json={"id": "../evil"}).status_code in (400, 422)


def test_presets_routes(client):
    r = client.post("/api/strategies/ema_cross_rsi/presets", json={"label": "api_p", "values": {"fast": 12}})
    assert r.status_code == 200, r.text
    assert "api_p" in str(client.get("/api/strategies/ema_cross_rsi/presets").json())
    bad = client.post("/api/strategies/ema_cross_rsi/presets", json={"label": "bad", "values": {"fast": 1}})
    assert bad.status_code in (400, 422)
    assert client.delete("/api/strategies/ema_cross_rsi/presets/api_p").status_code == 200


def test_risk_routes(client):
    assert len(client.get("/api/risk/schema").json()) > 0
    names = [p["name"] for p in client.get("/api/risk/profiles").json()]
    assert {"Conservative", "Normal", "Aggressive"} <= set(names)
    r = client.patch("/api/risk/profiles/Normal", json={"changes": {"max_heat.pct": 4}})
    assert r.status_code == 200, r.text
    assert r.json()["label"] == "Normal@1.1" and r.json()["changes"] == ["max_heat.pct 6.0 → 4.0"]
    assert client.patch("/api/risk/profiles/Normal", json={"changes": {"max_heat.pct": 5000}}).status_code == 400
    r = client.post("/api/risk/profiles/Normal/duplicate", json={"new_name": "api_swing"})
    assert r.status_code == 200 and r.json()["label"].startswith("api_swing@")
    r = client.put("/api/risk/profiles/api_swing", json={"rules": {"cooldown": {"on": True}}, "message": "ui save"})
    assert r.status_code == 200 and r.json()["rules_on"] >= 1
    assert client.post("/api/risk/profiles/Normal/reset").status_code == 200
    assert client.get("/api/risk/profiles/Normal").json()["rules"]["max_heat"]["pct"] == 6.0
    assert client.get("/api/risk/profiles/ghost").status_code == 404


def test_robustness_route(client, market_id):
    r = client.post("/api/robustness", json={"strategy": "ma_cross", "markets": 3, "symbols": 2, "years": 3,
                                             "tests": ["multiverse", "null", "costs"], "workers": 1})
    assert r.status_code == 200, r.text
    res = wait(client, r.json(), timeout=400)
    assert res["verdict"]["verdict"] in ("Rejected", "Promising", "Robust")
    rb = client.get("/api/robustness").json()
    assert rb
    rid = rb[-1]["id"] if isinstance(rb, list) else None
    if rid:
        assert client.get(f"/api/robustness/{rid}/report").status_code == 200
    assert client.get("/api/trials/ma_cross").status_code == 200


def test_strategy_export_and_import(client):
    r = client.post("/api/strategies/rsi_pullback/export", json={"format": "zip"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["file"].endswith(".zip")
    assert any(x["name"] == d["file"] and x["kind"] == "strategy" for x in client.get("/api/exports").json())
    v = wait(client, client.post("/api/exports/verify", json={"path": d["path"]}).json())
    assert v["ok"]
    r = client.post("/api/strategies/import", json={"path": d["path"], "new_id": "rsi_copy"})
    assert r.status_code == 200 and r.json()["id"] == "rsi_copy"


def test_mcp_routes(client):
    st = client.get("/api/mcp/status").json()
    assert "connected" in st
    tools = client.get("/api/mcp/tools").json()
    assert len(tools["all"]) == 9 and len(tools["enabled"]) == 9
    r = client.put("/api/mcp/tools", json={"enabled": ["read_strategy", "get_results"]})
    assert r.status_code == 200, r.text
    assert r.json()["enabled"] == ["read_strategy", "get_results"]
    assert client.get("/api/mcp/tools").json()["enabled"] == ["read_strategy", "get_results"]
    assert 'enabled_tools' in (client.home / "stm.toml").read_text(encoding="utf-8")
    act = client.get("/api/mcp/activity").json()
    assert any("Tools changed" in a["message"] for a in act)
    r = client.put("/api/mcp/tools", json={"read_only": True})
    assert "edit_strategy" not in r.json()["enabled"]
    assert client.put("/api/mcp/tools", json={"enabled": ["bogus"]}).status_code in (400, 422)
    assert len(client.put("/api/mcp/tools", json={"all": True}).json()["enabled"]) == 9


def test_api_refuses_foreign_hosts_and_cross_site_writes(client):
    assert client.get("/api/strategies", headers={"host": "evil.example:8765"}).status_code == 403   # DNS rebinding
    assert client.post("/api/risk/profiles/Normal/reset",
                       headers={"origin": "https://evil.example"}).status_code == 403              # CSRF
    assert client.post("/api/risk/profiles/Normal/reset", headers={"origin": "null"}).status_code == 403
    r = client.post("/api/runs/export-log", headers={"origin": "http://127.0.0.1:8765"})
    assert r.status_code == 200, r.text                                                             # the app itself
