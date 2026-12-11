"""spec-index-regime: stock list override, ticker check, MCP app-link, labels, tick days."""
import asyncio
import io
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from stm.api.server import create_app
from stm.marketdata import alpaca, build
from stm.mcp import server as mcps

SRC = Path(__file__).resolve().parents[1] / "src" / "stm"


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "h"), base_url="http://127.0.0.1") as c:
        c.home = tmp_path / "h"
        yield c


# ---- stock list override (crit 6)
def test_stocks_default_save_persist_and_spy_kept(client):
    d = client.get("/api/data/stocks").json()
    assert d["benchmark"] == "SPY" and "SPY" not in d["symbols"] and len(d["symbols"]) == 20
    r = client.put("/api/data/stocks", json={"symbols": ["aapl", "TSLA", "SPY", "AAPL"]})
    assert r.status_code == 200 and r.json()["symbols"] == ["AAPL", "TSLA"]      # dedupe, SPY dropped
    assert json.loads((client.home / "stocks.json").read_text()) == {"symbols": ["AAPL", "TSLA"]}
    d = client.get("/api/data/stocks").json()
    assert d["symbols"] == ["AAPL", "TSLA"] and d["benchmark"] == "SPY"
    ds = build.datasets()
    assert ds["symbols"]["TSLA"]["source"] == "alpaca" and ds["symbols"]["TSLA"]["session"] == "us"
    assert ds["presets"]["real-us-stocks"]["benchmark"] == "SPY"
    with TestClient(create_app(client.home), base_url="http://127.0.0.1") as c2:      # "restart"
        assert c2.get("/api/data/stocks").json()["symbols"] == ["AAPL", "TSLA"]


def test_stocks_validation(client):
    assert client.put("/api/data/stocks", json={"symbols": []}).status_code == 400
    assert client.put("/api/data/stocks", json={"symbols": ["SPY"]}).status_code == 400
    assert client.put("/api/data/stocks", json={"symbols": ["AAPL", "bad ticker!"]}).status_code == 400
    assert not (client.home / "stocks.json").exists()


def test_corrupt_stocks_json_falls_back_to_bundled(client):
    (client.home / "stocks.json").write_text("{nope", encoding="utf-8")
    assert len(client.get("/api/data/stocks").json()["symbols"]) == 20


def test_cli_home_option_uses_workspace_stock_list(tmp_path):
    from stm.workspace.cli import app
    home = tmp_path / "w"
    home.mkdir()
    (home / "stocks.json").write_text(json.dumps({"symbols": ["ZZTOP"]}), encoding="utf-8")
    build.set_root(tmp_path / "other")                 # state left by an earlier app / test
    r = CliRunner().invoke(app, ["data", "status", "--home", str(home)])
    assert r.exit_code == 0, r.output
    assert "ZZTOP" in build.datasets()["symbols"], "CLI --home ignores <home>/stocks.json (set_root not called)"


# ---- ticker check (mocked Alpaca, no network)
def _alpaca(monkeypatch, tradable=None, exc=None, keys=True):
    def keys_fn():
        if not keys:
            raise alpaca.AlpacaFatal("no Alpaca keys")
        return ("k", "s")

    def tr(self, sym):
        if exc:
            raise exc
        return tradable
    monkeypatch.setattr(alpaca, "get_keys", keys_fn)
    monkeypatch.setattr(alpaca.Client, "asset_tradable", tr)


def test_check_ok_unknown_nokeys_rejected(client, monkeypatch):
    _alpaca(monkeypatch, tradable=True)
    assert client.post("/api/data/stocks/check", json={"symbol": " msft "}).json() == {"symbol": "MSFT"}
    _alpaca(monkeypatch, tradable=False)
    r = client.post("/api/data/stocks/check", json={"symbol": "NOPE"})
    assert r.status_code == 400 and "not a tradable" in r.text
    _alpaca(monkeypatch, keys=False)
    r = client.post("/api/data/stocks/check", json={"symbol": "AAPL"})
    assert r.status_code == 400 and "keys" in r.text
    _alpaca(monkeypatch, exc=alpaca.AlpacaFatal("Alpaca rejected the keys"))
    assert client.post("/api/data/stocks/check", json={"symbol": "AAPL"}).status_code == 400
    _alpaca(monkeypatch, exc=alpaca.AlpacaError("cannot reach Alpaca"))
    assert client.post("/api/data/stocks/check", json={"symbol": "AAPL"}).status_code == 400
    assert client.post("/api/data/stocks/check", json={"symbol": "A B"}).status_code == 400


def test_asset_tradable_http_codes(monkeypatch):
    def run(codes, body=None):
        seq = iter(codes)

        def fake(req, timeout=0):
            c = next(seq)
            if c == 200:
                return io.BytesIO(json.dumps(body).encode())
            raise urllib.error.HTTPError(req.full_url, c, "x", {}, None)
        monkeypatch.setattr(urllib.request, "urlopen", fake)
        return alpaca.Client("k", "s").asset_tradable("AAPL")
    ok = {"class": "us_equity", "status": "active", "tradable": True}
    assert run([200], ok) is True
    assert run([200], {**ok, "tradable": False}) is False
    assert run([200], {**ok, "class": "crypto"}) is False
    assert run([404]) is False
    assert run([401, 200], ok) is True                  # paper keys rejected, live accepted
    with pytest.raises(alpaca.AlpacaFatal):
        run([403, 401])
    with pytest.raises(alpaca.AlpacaError):
        run([500])


# ---- MCP (crit 3, 4)
def test_mcp_refuses_tools_when_not_registered(tmp_path):
    server, ws, enabled = mcps.build_server(tmp_path / "h")
    server.link = None
    with pytest.raises(Exception, match="is not running"):
        asyncio.run(server.call_tool("list_markets", {}))
    server.link = mcps.AppLink(ws, enabled)             # present but not registered
    with pytest.raises(Exception, match="is not running"):
        asyncio.run(server.call_tool("list_markets", {}))
    server.link.registered = True                       # registered: goes through
    asyncio.run(server.call_tool("list_markets", {}))


def _loop_once(monkeypatch, tmp_path, reply):
    _, ws, enabled = mcps.build_server(tmp_path / "h")
    link = mcps.AppLink(ws, enabled)
    link.registered = True
    exits, posts = [], []

    def fake_exit(code):
        exits.append(code)
        link._stop.set()
    monkeypatch.setattr(mcps.os, "_exit", fake_exit)
    monkeypatch.setattr(mcps, "HEARTBEAT_EVERY", 0)
    monkeypatch.setattr(link, "_post", lambda p, b: (posts.append(p), reply if p.endswith("heartbeat") else None)[1])
    link._loop()
    return exits, posts


def test_mcp_exits_when_heartbeat_fails_after_registration(monkeypatch, tmp_path):
    exits, posts = _loop_once(monkeypatch, tmp_path, None)
    assert exits == [0] and posts[0].endswith("heartbeat")


def test_mcp_exits_on_restart_reply(monkeypatch, tmp_path):
    exits, _ = _loop_once(monkeypatch, tmp_path, {"ok": True, "restart": True})
    assert exits == [0]


def test_mcp_never_registered_does_not_exit(monkeypatch, tmp_path):
    _, ws, enabled = mcps.build_server(tmp_path / "h")
    link = mcps.AppLink(ws, enabled)
    n = []
    monkeypatch.setattr(mcps.os, "_exit", lambda c: pytest.fail("exited"))
    monkeypatch.setattr(mcps, "HEARTBEAT_EVERY", 0)
    monkeypatch.setattr(link, "_register", lambda: (n.append(1), link._stop.set()))
    link._loop()
    assert n == [1]


# ---- labels / tick days / panel (crit 1, 5, 8): template + JS inspection
def _t(p):
    return (SRC / p).read_text(encoding="utf-8")


def test_labels_renamed_keys_unchanged():
    for f in ("ui/templates/backtest.html", "analytics/templates/report.html.j2", "analytics/report.py",
              "ui/static/js/backtest.js", "ui/static/js/market.js", "ui/templates/market.html"):
        assert not re.search(r"True regime|By true regime|true regime strip", _t(f)), f
    bt = _t("ui/templates/backtest.html")
    assert "Index regime" in bt and "Trades by stock regime" in bt
    rep = _t("analytics/templates/report.html.j2")
    assert "true_label" in rep and "Trades by stock regime" in rep and "Stock regime" in rep
    assert "by_true_regime" in _t("analytics/chartdata.py") + _t("analytics/report.py") + _t("ui/static/js/backtest.js")


def test_tick_days_three_everywhere():
    js = _t("ui/static/js/market.js")
    # asset-modes spec M1: the 3-day checkbox became a one-day picker (last 10 trading days not yet downloaded)
    assert "TICK_DAYS" not in js and "Add 3-day tick data" not in _t("ui/templates/market.html") + js
    assert 'id="tick-day"' in _t("ui/templates/market.html") and "/api/data/fine/options" in js
    assert "day: str | None" in _t("api/routes/markets.py")
    assert not re.search(r"\b5[- ]day|last 5", js + _t("ui/templates/market.html"))


def test_real_panel_has_no_hint_text():
    js, html = _t("ui/static/js/market.js"), _t("ui/templates/market.html")
    assert "mix-hint" not in html and "Real data sets symbols" not in html + js
    assert "Fetch" in html and "Edit stocks" in js
    assert re.search(r"downloaded", js)
