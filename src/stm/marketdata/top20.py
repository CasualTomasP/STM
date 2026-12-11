"""`stm data top20`: the 20 largest US stocks by market cap (SEC EDGAR shares outstanding x latest Alpaca close),
written into defaults/datasets.yaml (symbols + the real-us-stocks list) with the comments kept."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from importlib import resources

import pandas as pd

from stm.marketdata import alpaca

UA = {"User-Agent": "stm-backtester admin@localhost"}
FRAMES = "https://data.sec.gov/api/xbrl/frames/dei/EntityCommonStockSharesOutstanding/shares/CY{y}Q{q}I.json"
TICKERS = "https://www.sec.gov/files/company_tickers.json"
FIRST_BAR = ("2016-01-04T00:00:00Z", "2016-01-05T00:00:00Z")     # a stock with no bar on the first trading day listed later
PRESET = "real-us-stocks"
N = 20
POOL = 1500                  # CIKs with the most shares are priced; a 20-stock top needs far fewer
BATCH = 200


class Top20Error(RuntimeError):
    pass


def _get(url: str, headers: dict | None = None) -> dict | None:
    """JSON from a URL; None on HTTP 404 (quarter not published yet); Top20Error on any other failure."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers or UA), timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise Top20Error(f"SEC EDGAR HTTP {exc.code} for {url}") from None
    except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as exc:
        raise Top20Error(f"cannot reach SEC EDGAR ({url}): {exc}") from None


def shares_by_cik(get=_get, today: datetime | None = None) -> dict[int, float]:
    """Shares outstanding per CIK (all share classes summed) from the latest quarter EDGAR has published."""
    t = today or datetime.now(timezone.utc)
    y, q = t.year, (t.month - 1) // 3 + 1
    for _ in range(8):
        data = get(FRAMES.format(y=y, q=q))
        if data and data.get("data"):
            out: dict[int, float] = {}
            for r in data["data"]:
                out[int(r["cik"])] = out.get(int(r["cik"]), 0.0) + float(r["val"])
            return out
        y, q = (y - 1, 4) if q == 1 else (y, q - 1)
    raise Top20Error("no EDGAR shares-outstanding quarter found")


def ticker_by_cik(get=_get) -> dict[int, str]:
    """One Alpaca ticker per CIK: the first in EDGAR's list (ordered by size, so GOOGL beats GOOG)."""
    data = get(TICKERS)
    if not data:
        raise Top20Error("SEC ticker list unavailable")
    out: dict[int, str] = {}
    for r in data.values():
        out.setdefault(int(r["cik_str"]), r["ticker"].upper().replace("-", "."))
    return out


def latest_closes(client, tickers: list[str]) -> dict[str, float]:
    out = {}
    for i in range(0, len(tickers), BATCH):
        snap = client.get("/v2/stocks/snapshots", {"symbols": ",".join(tickers[i:i + BATCH]), "feed": "sip"})
        for s, v in snap.items():
            bar = v.get("dailyBar") or v.get("prevDailyBar")
            if bar:
                out[s] = float(bar["c"])
    return out


def ranking(shares: dict[int, float], tickers: dict[int, str], client) -> list[tuple[str, float]]:
    """(ticker, market cap) by cap, largest first."""
    pool = sorted((c for c in shares if c in tickers), key=shares.get, reverse=True)[:POOL]
    px = latest_closes(client, [tickers[c] for c in pool])
    return sorted(((tickers[c], shares[c] * px[tickers[c]]) for c in pool if tickers[c] in px), key=lambda x: -x[1])


def pick(ranked: list[tuple[str, float]], client) -> list[str]:
    """The first N of the ranking whose Alpaca 1Day history reaches back to the first trading day of 2016."""
    out = []
    for t, _ in ranked:
        if not client.bars(t, "1Day", *FIRST_BAR).empty:
            out.append(t)
            if len(out) == N:
                return out
    raise Top20Error(f"only {len(out)} stocks with history back to 2016 found")


def rewrite(text: str, new: list[str]) -> str:
    """Stock lines of `symbols` and the PRESET list replaced by `new`; other lines and comments untouched."""
    line = re.compile(r"^  ([A-Z.]+):\s+\{source: alpaca\b.*$")
    keep = {m[1]: m[0] for m in map(line.match, text.splitlines()) if m and m[1] != "SPY"}
    lines, done = [], False
    for x in text.splitlines():
        m = line.match(x)
        if m and m[1] != "SPY":
            if not done:
                lines += [keep.get(t) or f"  {t + ':':<7} {{source: alpaca, vendor: {t}, session: us}}" for t in new]
                done = True
            continue
        lines.append(x)
    out = "\n".join(lines) + ("\n" if text.endswith("\n") else "")
    pat = re.compile(rf"(  {PRESET}:\n(?:    .*\n)*?    symbols: )\[[^\]]*\]")
    if not done or not pat.search(out):
        raise Top20Error("datasets.yaml has no stock lines or no real-us-stocks list to rewrite")
    return pat.sub(lambda m: f"{m[1]}[{', '.join(new)}]", out, count=1)


def run(client, dry_run: bool, log=print, get=_get) -> tuple[list[str], list[str]]:
    """Compute the top 20, rewrite datasets.yaml unless dry_run. Returns (added, removed). Nothing is written on error."""
    path = resources.files("stm").joinpath("defaults", "datasets.yaml")
    text = path.read_text(encoding="utf-8")
    old = re.search(rf"  {PRESET}:\n(?:    .*\n)*?    symbols: \[([^\]]*)\]", text)[1].replace(" ", "").split(",")
    new = pick(ranking(shares_by_cik(get), ticker_by_cik(get), client), client)
    added, removed = [t for t in new if t not in old], [t for t in old if t not in new]
    log(f"top {N}: {', '.join(new)}")
    log(f"added: {', '.join(added) or '-'}; removed: {', '.join(removed) or '-'}")
    if not dry_run:
        path.write_text(rewrite(text, new), encoding="utf-8")
    return added, removed
