"""Spec asset-modes M3/M4 (acceptance 7, 9): the cTrader client, token file and depth collector against a local fake."""

import asyncio
import json
import os
from functools import partial

import pandas as pd
import pytest

from fakector import Fake
from stm.marketdata import fxdata
from stm.marketdata.ctrader import client as ct
from stm.marketdata.ctrader import depth, pb, tokens

CREDS = {"client_id": "cid", "client_secret": "SECRET-XYZ", "access_token": "AT1", "refresh_token": "RT1", "account_id": None}


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 40))


# -- framing / decoding ------------------------------------------------------------------------

def test_frame_is_length_prefixed_protomessage_and_roundtrips():
    req = pb.M["OAApplicationAuthReq"](payloadType=pb.PT["APP_AUTH_REQ"], clientId="a", clientSecret="b")
    raw = ct.frame(pb.PT["APP_AUTH_REQ"], req, "m1")
    assert int.from_bytes(raw[:4], "big") == len(raw) - 4

    async def back():
        r = asyncio.StreamReader()
        r.feed_data(raw[:3])                               # a frame split over reads still decodes
        r.feed_data(raw[3:])
        return await ct.read_frame(r)
    ptype, msg, mid = run(back())
    assert (ptype, mid, msg.clientId, msg.clientSecret) == (2100, "m1", "a", "b")


def test_read_frame_on_closed_stream_is_disconnected():
    async def go():
        r = asyncio.StreamReader()
        r.feed_data(b"\x00\x00")
        r.feed_eof()
        await ct.read_frame(r)
    with pytest.raises(ct.Disconnected):
        run(go())


def test_delta_decoding_newest_first_first_absolute():
    T = pb.M["OATickData"]
    got = ct.decode_ticks([T(timestamp=1_000_300, tick=110_030), T(timestamp=-200, tick=-10), T(timestamp=-100, tick=5)])
    assert got == [(1_000_000, 110_025), (1_000_100, 110_020), (1_000_300, 110_030)]
    assert ct.decode_ticks([]) == []


# -- session, paging, token rotation -------------------------------------------------------------

def test_open_session_authenticates_and_picks_the_demo_account():
    async def go():
        f = await Fake().start()
        try:
            c, acct = await ct.open_session(dict(CREDS), host="127.0.0.1", port=f.port, tls=False, demo=True)
            ids = await c.symbols(acct)
            await c.close()
            return acct, ids, [t for t, _ in f.seen]
        finally:
            await f.stop()
    acct, ids, seen = run(go())
    assert acct == 777 and ids == {"EURUSD": 11, "USDJPY": 12}
    assert seen[:3] == [pb.PT["APP_AUTH_REQ"], pb.PT["ACCOUNTS_BY_TOKEN_REQ"], pb.PT["ACCOUNT_AUTH_REQ"]]


def test_tick_paging_hasmore_dedupes_and_paces_to_5_per_second():
    async def go():
        f = await Fake(page=3).start()
        f.ticks[(11, pb.QUOTE_BID)] = [(1_000 + 10 * i, 110_000 + i) for i in range(10)]
        try:
            c, acct = await ct.open_session(dict(CREDS), host="127.0.0.1", port=f.port, tls=False)
            rows = await c.tick_data(acct, 11, pb.QUOTE_BID, 0, 5_000)
            await c.close()
            return rows, f.tick_times
        finally:
            await f.stop()
    rows, times = run(go())
    assert rows == [(1_000 + 10 * i, 110_000 + i) for i in range(10)]                  # complete, ordered, no duplicate
    assert len(times) >= 4
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert min(gaps) >= 0.17, gaps                                                      # <= 5 historical requests / s


def test_tick_retry_after_is_honoured():
    waits = []

    async def rec(s):
        waits.append(s)
        await asyncio.sleep(0)

    async def go():
        f = await Fake(page=50, block_first_tick=7).start()
        f.ticks[(11, pb.QUOTE_ASK)] = [(1_000, 110_000), (1_010, 110_001)]
        try:
            c, acct = await ct.open_session(dict(CREDS), host="127.0.0.1", port=f.port, tls=False)
            rows = await c.tick_data(acct, 11, pb.QUOTE_ASK, 0, 5_000, sleep=rec)
            await c.close()
            return rows, len(f.tick_times)
        finally:
            await f.stop()
    rows, n = run(go())
    assert 7.0 in waits and n == 2 and len(rows) == 2


def test_token_rotation_saves_the_new_pair_atomically_and_never_logs_it(tmp_path, capsys, caplog, monkeypatch):
    path = tmp_path / ".stm" / "ctrader_tokens.json"
    replaced = []
    real_replace = os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: (replaced.append((str(a), str(b))), real_replace(a, b))[1])
    creds = {**CREDS, "access_token": "EXPIRED", "refresh_token": "RT1"}

    async def go():
        f = await Fake(valid_access=("AT-OTHER",), refresh_to=("AT2", "RT2")).start()
        try:
            c, _ = await ct.open_session(creds, host="127.0.0.1", port=f.port, tls=False, save=partial(tokens.save, path=path))
            await c.close()
        finally:
            await f.stop()
    run(go())
    assert json.loads(path.read_text()) == {"access_token": "AT2", "refresh_token": "RT2"}
    assert replaced and replaced[0][1] == str(path) and os.path.dirname(replaced[0][0]) == str(path.parent)  # temp file beside the target
    assert [p.name for p in path.parent.iterdir()] == ["ctrader_tokens.json"]
    out = capsys.readouterr()
    assert not any(t in out.out + out.err + caplog.text for t in ("AT2", "RT2", "RT1", "SECRET-XYZ"))
    assert creds["access_token"] == "AT2"


def test_token_file_wins_over_env_and_missing_vars_raise(tmp_path):
    p = tmp_path / "t.json"
    env = {"CTRADER_CLIENT_ID": "i", "CTRADER_CLIENT_SECRET": "s", "CTRADER_ACCESS_TOKEN": "envA",
           "CTRADER_REFRESH_TOKEN": "envR", "CTRADER_ACCOUNT_ID": "42"}
    assert tokens.load(env, p)["access_token"] == "envA" and tokens.load(env, p)["account_id"] == 42
    tokens.save("fileA", "fileR", p)
    got = tokens.load(env, p)
    assert (got["access_token"], got["refresh_token"], got["client_id"]) == ("fileA", "fileR", "i")
    p.write_text("{broken")                                                              # corrupt file: env still works
    assert tokens.load(env, p)["access_token"] == "envA"
    with pytest.raises(tokens.CredentialsMissing, match="CTRADER_CLIENT_ID"):
        tokens.require(tokens.load({}, tmp_path / "none.json"), "client_id")


def test_heartbeat_is_sent_periodically():
    async def go():
        f = await Fake().start()
        try:
            c, _ = await ct.open_session(dict(CREDS), host="127.0.0.1", port=f.port, tls=False, heartbeat=0.1)
            await asyncio.sleep(0.55)
            await c.close()
            return f.heartbeats
        finally:
            await f.stop()
    assert run(go()) >= 3
    assert ct.HEARTBEAT <= 10


# -- fx tick download through the fake ------------------------------------------------------------

def test_fetch_day_ctrader_merges_bid_ask_and_stores_parquet(tmp_path):
    day = "2025-11-21"
    start, end = fxdata.window(day)
    t0 = int(start.timestamp() * 1000) + 60_000

    async def factory(creds, **kw):
        f = await Fake(page=2).start()
        f.ticks[(11, pb.QUOTE_BID)] = [(t0, 110_000), (t0 + 1000, 110_002), (t0 + 3000, 110_001)]
        f.ticks[(11, pb.QUOTE_ASK)] = [(t0, 110_020), (t0 + 2000, 110_022)]
        return await ct.open_session(dict(creds), host="127.0.0.1", port=f.port, tls=False)

    out = fxdata.fetch_day(tmp_path, "ctrader", ["EURUSD"], day, creds=dict(CREDS), session_factory=factory, log=lambda m: None)
    assert out["done"] == 1 and not out["failed"]
    df = pd.read_parquet(tmp_path / "ctrader" / "EURUSD" / "ticks" / f"{day}.parquet")
    assert list(df.columns) == ["ts", "bid", "ask"] and len(df) == 4
    assert df["bid"].tolist() == pytest.approx([1.10000, 1.10002, 1.10002, 1.10001])
    assert df["ask"].tolist() == pytest.approx([1.10020, 1.10020, 1.10022, 1.10022])
    again = fxdata.fetch_day(tmp_path, "ctrader", ["EURUSD"], day, creds=dict(CREDS), session_factory=factory, log=lambda m: None)
    assert again["skipped"] == 1 and again["done"] == 0


# -- depth collector -------------------------------------------------------------------------------

def _depth_ev(sym, new=(), deleted=()):
    ev = pb.M["OADepthEvent"](payloadType=pb.PT["DEPTH_EVENT"], ctidTraderAccountId=777, symbolId=sym)
    for i, side, px, size in new:
        q = ev.newQuotes.add(id=i, size=size)
        setattr(q, side, px)
    ev.deletedQuotes.extend(deleted)
    return ev


def _spot(send_fn, sym):
    return send_fn(pb.PT["SPOT_EVENT"], pb.M["OASpotEvent"](payloadType=pb.PT["SPOT_EVENT"], ctidTraderAccountId=777,
                                                            symbolId=sym, bid=110_000, ask=110_020))


def _collector(tmp_path, port, **kw):
    return depth.Collector(tmp_path, ["EURUSD"], dict(CREDS), host="127.0.0.1", port=port, tls=False, heartbeat=0.2,
                           flush_every=0.2, log=lambda m: None, **kw)


def test_depth_add_replace_delete_and_clean_shutdown(tmp_path):
    async def go():
        f = await Fake().start()

        async def on_spot(send, ids):
            await _spot(send, 11)

        async def on_depth(send, ids):
            await send(pb.PT["DEPTH_EVENT"], _depth_ev(11, [(1, "bid", 110_000, 100_000), (2, "ask", 110_020, 200_000)]))
            await send(pb.PT["DEPTH_EVENT"], _depth_ev(11, [(1, "bid", 110_001, 150_000)]))          # same id: replace
            await send(pb.PT["DEPTH_EVENT"], _depth_ev(11, deleted=[2]))
            await send(pb.PT["DEPTH_EVENT"], _depth_ev(12, [(9, "bid", 1, 1)]))                      # not collected
        f.on_spot_sub, f.on_depth_sub = on_spot, on_depth
        c = _collector(tmp_path, f.port)
        task = asyncio.create_task(c.run())
        for _ in range(100):
            await asyncio.sleep(0.05)
            if c.events_seen >= 3:
                break
        c.stop.set()
        await asyncio.wait_for(task, 10)                                           # exits by itself and flushes
        await f.stop()
        return c
    c = run(go())
    assert c.verified and c.books["EURUSD"] == {1: ("bid", 110_001, 150_000)}
    files = list((tmp_path / "ctrader" / "EURUSD" / "depth").glob("*.parquet"))
    assert len(files) == 1
    df = pd.read_parquet(files[0])
    assert list(df.columns) == ["ts", "op", "id", "side", "price", "size"] and len(df) == 4
    assert df["op"].tolist() == ["add", "add", "add", "del"] and df["id"].tolist() == [1, 2, 1, 2]
    assert df["price"].iloc[0] == pytest.approx(1.10000) and df["side"].iloc[-1] == "ask"
    assert not (tmp_path / "ctrader" / "EURUSD" / "depth" / "gaps.json").exists()


def test_depth_reconnect_rebuilds_book_and_records_gap(tmp_path):
    async def go():
        f = await Fake().start()
        n = {"sub": 0}

        async def on_spot(send, ids):
            await _spot(send, 11)

        async def on_depth(send, ids):
            n["sub"] += 1
            if n["sub"] == 1:
                await send(pb.PT["DEPTH_EVENT"], _depth_ev(11, [(1, "bid", 110_000, 1), (2, "ask", 110_020, 1)]))
            else:
                await send(pb.PT["DEPTH_EVENT"], _depth_ev(11, [(5, "bid", 110_005, 1)]))
        f.on_spot_sub, f.on_depth_sub = on_spot, on_depth
        c = _collector(tmp_path, f.port)
        task = asyncio.create_task(c.run())
        while c.events_seen < 1:
            await asyncio.sleep(0.05)
        f.drop_all()
        for _ in range(200):
            await asyncio.sleep(0.05)
            if f.connections >= 2 and c.events_seen >= 2:
                break
        c.stop.set()
        await asyncio.wait_for(task, 10)
        await f.stop()
        return c, f.connections
    c, conns = run(go())
    assert conns == 2
    assert c.books["EURUSD"] == {5: ("bid", 110_005, 1)}                   # ids 1 and 2 are gone: rebuilt from empty
    g = json.loads((tmp_path / "ctrader" / "EURUSD" / "depth" / "gaps.json").read_text())["gaps"]
    assert len(g) == 1 and g[0]["start"] and g[0]["end"] and g[0]["start"] <= g[0]["end"]


def test_depth_unit_mismatch_is_an_error_not_a_guess(tmp_path):
    async def go():
        f = await Fake().start()

        async def on_spot(send, ids):
            await _spot(send, 11)

        async def on_depth(send, ids):
            await send(pb.PT["DEPTH_EVENT"], _depth_ev(11, [(1, "bid", 110_000 * 1000, 1)]))
        f.on_spot_sub, f.on_depth_sub = on_spot, on_depth
        try:
            await _collector(tmp_path, f.port).run()
        finally:
            await f.stop()
    with pytest.raises(depth.CollectorError, match="price unit"):
        run(go())


def test_depth_symbol_not_offered_is_a_clear_error(tmp_path):
    async def go():
        f = await Fake(symbols={"GBPUSD": 1}).start()
        try:
            await _collector(tmp_path, f.port).run()
        finally:
            await f.stop()
    with pytest.raises(depth.CollectorError, match="not offered"):
        run(go())


# -- token file ACL and the login exchange ------------------------------------------------------------

@pytest.mark.skipif(os.name != "nt", reason="icacls")
def test_token_file_is_current_user_only(tmp_path):
    import subprocess
    p = tokens.save("A", "R", tmp_path / ".stm" / "t.json")
    out = subprocess.run(["icacls", str(p)], capture_output=True, text=True).stdout
    entries = [ln for ln in out.splitlines() if "(" in ln and ":" in ln]
    assert len(entries) == 1 and os.environ["USERNAME"].lower() in entries[0].lower()


def test_login_exchange_saves_the_pair_and_rejects_a_bad_code(tmp_path, monkeypatch, capsys):
    import http.server
    import threading

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            ok = "code=GOOD" in self.path
            body = json.dumps({"accessToken": "ATX", "refreshToken": "RTX"} if ok else {"errorCode": "ACCESS_DENIED"}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(tokens, "TOKEN_URL", f"http://127.0.0.1:{srv.server_port}/apps/token")
    path = tmp_path / "t.json"
    tokens.exchange_code({"client_id": "i", "client_secret": "s"}, "GOOD", "http://localhost/cb", path)
    assert json.loads(path.read_text()) == {"access_token": "ATX", "refresh_token": "RTX"}
    with pytest.raises(RuntimeError, match="ACCESS_DENIED"):
        tokens.exchange_code({"client_id": "i", "client_secret": "s"}, "BAD", "http://localhost/cb", tmp_path / "u.json")
    assert not (tmp_path / "u.json").exists()
    srv.shutdown()
    out = capsys.readouterr()
    assert "ATX" not in out.out + out.err
