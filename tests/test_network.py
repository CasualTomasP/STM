"""Spec asset-modes acceptance 12: real network checks. Run with `pytest -m network` (keys in the environment)."""

import asyncio
import os
import re
import urllib.request

import pandas as pd
import pytest

from stm.marketdata import alpaca, dukascopy
from stm.marketdata.ctrader import client as ct
from stm.marketdata.ctrader import pb, tokens

pytestmark = pytest.mark.network

RAW = "https://raw.githubusercontent.com/spotware/openapi-proto-messages/main/"


def test_pb_field_numbers_and_payload_types_match_spotware_protos():
    text = {n: urllib.request.urlopen(RAW + n, timeout=30).read().decode() for n in
            ("OpenApiMessages.proto", "OpenApiCommonMessages.proto", "OpenApiModelMessages.proto", "OpenApiCommonModelMessages.proto")}
    allp = "\n".join(text.values())
    msgs = {m.group(1): {f.group(3): (int(f.group(4)), f.group(1)) for f in
                         re.finditer(r"(required|optional|repeated)\s+([\w.]+)\s+(\w+)\s*=\s*(\d+)", m.group(2))}
            for m in re.finditer(r"message\s+(\w+)\s*\{(.*?)\n\}", allp, re.S)}
    lab = {"r": "required", "o": "optional", "p": "repeated"}
    for name, fields in pb._SPEC.items():
        up = "ProtoMessage" if name == "Message" else "Proto" + name if not name.startswith("OA") else "ProtoOA" + name[2:]
        assert up in msgs, up
        for fname, num, _typ, label in fields:
            assert fname in msgs[up], (up, fname)
            assert msgs[up][fname][0] == num, (up, fname)
            if lab[label] == "repeated":
                assert msgs[up][fname][1] == "repeated", (up, fname)
    for key, num in pb.PT.items():
        assert re.search(rf"=\s*{num}\s*;", allp), (key, num)


@pytest.mark.skipif(not any(os.environ.get(k) for k in ("ALPACA_KEY", "APCA_API_KEY_ID")), reason="no Alpaca keys")
def test_alpaca_quotes_one_symbol_one_minute():
    client = alpaca.Client(*alpaca.get_keys())
    day = pd.Timestamp("2025-11-20")                                   # a fixed past trading day (SIP history)
    a = pd.Timestamp(f"{day:%Y-%m-%d} 10:00", tz="America/New_York").tz_convert("UTC")
    rows = client.quotes("SPY", a.strftime("%Y-%m-%dT%H:%M:%SZ"), (a + pd.Timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ"))
    df = alpaca.quotes_frame(rows)
    assert 0 < len(df) <= 61 and (df["ask"] >= df["bid"]).all() and df["ts"].dt.microsecond.eq(0).all()


@pytest.mark.skipif(not all(os.environ.get(k) for k in ("CTRADER_CLIENT_ID", "CTRADER_CLIENT_SECRET", "CTRADER_ACCESS_TOKEN",
                                                         "CTRADER_REFRESH_TOKEN")), reason="no cTrader credentials")
def test_ctrader_demo_session_symbols_and_ticks():
    async def go():
        c, acct = await ct.open_session(tokens.load(), demo=True)
        try:
            ids = await c.symbols(acct)
            assert "EURUSD" in ids
            end = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000) - 3_600_000
            return await c.tick_data(acct, ids["EURUSD"], pb.QUOTE_BID, end - 60_000, end)
        finally:
            await c.close()
    rows = asyncio.run(go())
    assert rows and all(0.5 < p / ct.PRICE_SCALE < 2.0 for _, p in rows) and rows == sorted(rows)


def test_dukascopy_one_hour_of_eurusd():
    hour = pd.Timestamp("2025-11-20 10:00", tz="UTC")
    df = dukascopy.fetch_hours("EURUSD", hour, hour + pd.Timedelta(hours=1))
    assert len(df) > 100 and (df["ask"] >= df["bid"]).all() and df["bid"].between(0.9, 1.5).all()
