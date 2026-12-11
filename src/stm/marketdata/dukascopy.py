"""Dukascopy .bi5 tick downloader: opt-in, personal use only.

Off by default: it runs only when the caller passes accepted=True (CLI: `--source dukascopy`). The terms of use
(https://www.dukascopy.com/swiss/english/legal-pages/terms-of-use/, read 2026-11-29) license downloads "ONLY for your
own personal, non-commercial use" and do not allow building a database or using bots; an automated downloader that
keeps a local tick store conflicts with them as written. The data is never shipped in `dist` or redistributed.
"""

from __future__ import annotations

import lzma
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://datafeed.dukascopy.com/datafeed"
RECORD = struct.Struct(">3i2f")      # ms since the hour, ask, bid (integers), ask volume, bid volume
TERMS = ("Dukascopy tick data: the terms of use license downloads \"ONLY for your own personal, non-commercial use\" "
         "(4(i)) and state that data \"may not be used to construct a database of any kind\" and that no scraper, robot or "
         "bot may be used (3). An automated download kept in a local tick store conflicts with them as written. Use it "
         "only for yourself, never redistribute it. Source: https://www.dukascopy.com/swiss/english/legal-pages/terms-of-use/")


class DukascopyRefused(RuntimeError):
    pass


def warn_once(root: Path) -> str | None:
    """The terms warning the first time this folder downloads from Dukascopy, then None (marker file)."""
    marker = Path(root) / "dukascopy" / ".terms_shown"
    if marker.is_file():
        return None
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("shown\n", encoding="utf-8")
    return TERMS


def point(pair: str) -> float:
    return 1e3 if pair.upper().endswith("JPY") else 1e5


def hour_url(pair: str, hour: pd.Timestamp) -> str:
    return f"{BASE}/{pair.upper()}/{hour.year}/{hour.month - 1:02d}/{hour.day:02d}/{hour.hour:02d}h_ticks.bi5"


def decode_bi5(data: bytes, hour: pd.Timestamp, pair: str) -> pd.DataFrame:
    """ts (UTC), bid, ask of one hourly file; an empty file means no ticks that hour."""
    cols = {"ts": pd.Series(dtype="datetime64[ns, UTC]"), "bid": pd.Series(dtype="float64"), "ask": pd.Series(dtype="float64")}
    if not data:
        return pd.DataFrame(cols)
    raw = lzma.decompress(data)
    n = len(raw) // RECORD.size
    if n == 0:
        return pd.DataFrame(cols)
    rec = list(RECORD.iter_unpack(raw[:n * RECORD.size]))
    ms = pd.to_timedelta([r[0] for r in rec], unit="ms")
    pt = point(pair)
    return pd.DataFrame({"ts": (hour + ms).as_unit("ns"), "bid": [r[2] / pt for r in rec], "ask": [r[1] / pt for r in rec]})


def fetch_hours(pair: str, start: pd.Timestamp, end: pd.Timestamp, *, opener=urllib.request.urlopen, sleep=time.sleep,
                log=print, should_stop=lambda: False) -> pd.DataFrame | None:
    """Ticks of [start, end) (UTC); None when should_stop turned true. 404 / empty = no ticks that hour."""
    parts = []
    for hour in pd.date_range(start.floor("h"), end, freq="h", inclusive="left"):
        if should_stop():
            return None
        try:
            with opener(urllib.request.Request(hour_url(pair, hour), headers={"User-Agent": "stm"}), timeout=60) as r:
                data = r.read()
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise RuntimeError(f"Dukascopy HTTP {exc.code} for {pair} {hour:%Y-%m-%d %H}h") from None
            data = b""
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            raise RuntimeError(f"cannot reach Dukascopy ({pair} {hour:%Y-%m-%d %H}h)") from None
        parts.append(decode_bi5(data, hour, pair))
        sleep(0.3)
    df = pd.concat(parts, ignore_index=True) if parts else decode_bi5(b"", start, pair)
    df = df[(df["ts"] >= start) & (df["ts"] < end)]
    return df.sort_values("ts", kind="stable").reset_index(drop=True)
