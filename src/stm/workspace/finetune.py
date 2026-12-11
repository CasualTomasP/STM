"""Fine-tune of a saved run: replay its last 5 sessions tick by tick on downloaded trades and compare the trades.

The run is re-run with the same strategy, profile and market (closed bars before the window, so the strategy has its
history and positions carry over); only the last 5 sessions use intrabar steps with tick replay. The original run
is never changed: the output lives in db/runs/<run_id>/fine_tune/.
"""

from __future__ import annotations

import json
from bisect import bisect_left
from dataclasses import replace

import pandas as pd

from stm.workspace import runs as runstore
from stm.workspace.fileio import clean

SESSIONS = 5
COLS = ["status", "symbol", "side", "entry_time", "exit_time", "entry_price", "bar_entry_price", "exit_price",
        "bar_exit_price", "qty", "pnl", "bar_pnl", "r", "bar_r", "exit_reason"]


def out_dir(store, run_id: str):
    return runstore.run_dir(store, run_id) / "fine_tune"


def _check(store, run_id: str) -> tuple[dict, dict]:
    from stm.generator import storage

    conf = runstore.load_config(store, run_id)
    meta = storage.load_meta(store, conf["market_id"])
    if meta.get("kind") != "real" or "alpaca" not in ((meta.get("real") or {}).get("sources") or []):
        raise ValueError("Needs real US data: fine-tune replays trades of Alpaca symbols (US stocks / ETFs)")
    return conf, meta


def prepare(store, cfg, run_id: str, mode: str = "per_second"):
    """Validate now (ValueError = HTTP 400), return `execute(ctx=None)`: the job that downloads, replays and stores."""
    if mode not in ("per_second", "fast"):
        raise ValueError(f"decision_mode must be per_second or fast, got {mode!r}")
    conf, meta = _check(store, run_id)

    def execute(ctx=None):
        from stm.engine.risk.profile import RiskProfile
        from stm.engine.runner import Engine, RunConfig
        from stm.generator import storage
        from stm.marketdata import build as mdbuild
        from stm.strategies import registry

        say = ctx.progress if ctx else (lambda *a, **k: None)
        cancelled = (lambda: ctx.cancelled) if ctx else (lambda: False)
        mkt = storage.load(store, conf["market_id"])
        rc = conf["run_config"]
        syms = [s for s in conf["symbols"] if s != "INDEX"]
        ref = mkt.bars[conf["symbols"][0]]["timestamp"].iloc[int(rc.get("start_bar") or 0):rc.get("end_bar") or None]
        days = sorted({pd.Timestamp(x).strftime("%Y-%m-%d") for x in ref})[-SESSIONS:]
        first = days[0]
        names = list(syms)
        bench = (mdbuild.datasets()["presets"].get((meta.get("real") or {}).get("preset"), {}) or {}).get("benchmark")
        if bench and "INDEX" in mkt.bars and bench not in names:
            names.append(bench)
        # phase 1: trades of the window (days that are stored are skipped, so a retry resumes)
        got = mdbuild.fetch_fine(store.market_data_dir, names, day_list=days, should_stop=cancelled,
                                 progress=lambda s, d, i, n: say(0.45 * i / max(n, 1), f"Downloading trades ({i + 1} of {n})"))
        if got["stopped"]:
            return None
        # phase 2: replay
        strategy = registry.create(conf["strategy"], (conf["params"] or None) if "+" not in conf["strategy"] else None, store)
        base = RunConfig(**{k: v for k, v in rc.items() if k in RunConfig.__dataclass_fields__})
        run_cfg = replace(base, intrabar=True, decision_mode=mode, tick_from=first, trades_root=str(store.market_data_dir),
                          intrabar_from=base.intrabar_from if base.intrabar else first)
        eng = Engine(mkt, strategy, RiskProfile.from_dict(conf["risk_profile"]), run_cfg)
        eng.progress = lambda day: say(0.5, f"Replaying ticks ({names[0]}, {day})")
        res = eng.run()
        if cancelled():
            return None
        say(0.95, "comparing")
        bar = pd.read_csv(runstore.run_dir(store, run_id) / "trades.csv")
        bar = bar[bar["entry_time"].astype(str) >= first]
        fine = res.trades[res.trades["entry_time"] >= pd.Timestamp(first)].copy()
        fine["entry_time"] = fine["entry_time"].astype(str)
        fine["exit_time"] = fine["exit_time"].astype(str)
        rows = _pair(bar, fine)
        chart = _chart(mkt, conf["symbols"], first, rows)
        out = clean({"run_id": run_id, "mode": mode, "window": {"from": first, "to": days[-1], "days": days},
                     "used_ticks": bool(res.config.get("used_ticks")), "notes": res.notes,
                     "counts": {k: sum(1 for r in rows if r["status"] == k) for k in ("paired", "new", "dropped")},
                     "rows": rows, "chart": chart})
        d = out_dir(store, run_id)
        d.mkdir(exist_ok=True)
        pd.DataFrame(rows, columns=COLS).to_csv(d / "trades.csv", index=False, lineterminator="\n")
        (d / "result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        (d / "chart.html").write_text(chart_html(out), encoding="utf-8")
        return out

    return execute


def _pair(bar: pd.DataFrame, fine: pd.DataFrame) -> list[dict]:
    """Pair by symbol + entry bar (+ n-th trade of that bar). Unpaired fine trades are `new`, unpaired bar trades `dropped`."""
    def keyed(df):
        seen, out = {}, {}
        for r in df.to_dict("records"):
            k = (r["symbol"], str(r["entry_time"]))
            seen[k] = seen.get(k, 0) + 1
            out[(*k, seen[k])] = r
        return out

    b, f = keyed(bar), keyed(fine)
    rows = []

    def row(status, fr, br):
        pick = lambda r, c: None if r is None else r.get(c)
        return {"status": status, "symbol": (fr or br)["symbol"], "side": (fr or br)["side"],
                "entry_time": str((fr or br)["entry_time"]), "exit_time": None if fr is None else str(fr["exit_time"]),
                "entry_price": pick(fr, "entry_price"), "bar_entry_price": pick(br, "entry_price"),
                "exit_price": pick(fr, "exit_price"), "bar_exit_price": pick(br, "exit_price"),
                "qty": pick(fr, "qty") if fr is not None else pick(br, "qty"),
                "pnl": pick(fr, "pnl"), "bar_pnl": pick(br, "pnl"), "r": pick(fr, "r"), "bar_r": pick(br, "r"),
                "exit_reason": pick(fr, "exit_reason")}

    for k, fr in f.items():
        rows.append(row("paired" if k in b else "new", fr, b.get(k)))
    rows += [row("dropped", None, br) for k, br in b.items() if k not in f]
    rows.sort(key=lambda r: (r["entry_time"], r["symbol"]))
    return rows


def _chart(mkt, symbols: list[str], first: str, rows: list[dict]) -> dict:
    """Price line per symbol over the window plus bar-level and fine-tuned entry / exit markers."""
    series = {}
    for s in symbols:
        if s == "INDEX":
            continue
        df = mkt.bars[s]
        df = df[df["timestamp"] >= pd.Timestamp(first)]
        series[s] = {"t": [str(x) for x in df["timestamp"]], "c": [float(x) for x in df["close"]]}
    marks = []
    for r in rows:
        for kind, px, t in (("fine", r["entry_price"], r["entry_time"]), ("bar", r["bar_entry_price"], r["entry_time"])):
            if px is not None and not (isinstance(px, float) and px != px):
                marks.append({"symbol": r["symbol"], "kind": kind, "type": "entry", "t": t, "price": float(px)})
        if r["exit_price"] is not None and r["exit_time"]:
            marks.append({"symbol": r["symbol"], "kind": "fine", "type": "exit", "t": r["exit_time"], "price": float(r["exit_price"])})
    return {"series": series, "markers": marks}


def chart_html(out: dict) -> str:
    """Stand-alone HTML: one price chart per symbol (hollow circle = bar-level entry, filled triangle = fine-tuned
    entry, square = fine-tuned exit) and the trade table."""
    from html import escape

    w, h = 900, 220
    parts = []
    for sym, sr in out["chart"]["series"].items():
        c = sr["c"]
        if not c:
            continue
        lo, hi = min(c), max(c)
        span = (hi - lo) or 1.0
        n = max(len(c) - 1, 1)
        idx = {t: i for i, t in enumerate(sr["t"])}
        x = lambda t: 10 + (w - 20) * min(idx.get(t, bisect_left(sr["t"], t)), n) / n
        y = lambda p: 10 + (h - 20) * (hi - p) / span
        pts = " ".join(f"{10 + (w - 20) * i / n:.1f},{y(p):.1f}" for i, p in enumerate(c))
        shapes = []
        for m in out["chart"]["markers"]:
            if m["symbol"] != sym:
                continue
            cx, cy = x(m["t"]), y(m["price"])
            if m["kind"] == "bar":
                shapes.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="none" stroke="#a1a1aa" stroke-width="1.5"/>')
            elif m["type"] == "entry":
                shapes.append(f'<polygon points="{cx:.1f},{cy - 6:.1f} {cx - 5:.1f},{cy + 4:.1f} {cx + 5:.1f},{cy + 4:.1f}" fill="#60a5fa"/>')
            else:
                shapes.append(f'<rect x="{cx - 4:.1f}" y="{cy - 4:.1f}" width="8" height="8" fill="#ececf0"/>')
        parts.append(f'<h2>{escape(sym)}</h2><svg viewBox="0 0 {w} {h}" role="img" aria-label="Price of {escape(sym)} with trades" '
                     f'style="width:100%;background:#17171c"><polyline points="{pts}" fill="none" stroke="#71717a" stroke-width="1.5"/>'
                     + "".join(shapes) + "</svg>")
    head = "".join(f"<th>{c}</th>" for c in ("status", "symbol", "entry", "fine price", "bar price", "R", "P&amp;L"))
    body = "".join(
        f"<tr><td>{r['status']}</td><td>{escape(r['symbol'])}</td><td>{escape(str(r['entry_time']))}</td>"
        f"<td>{'' if r['entry_price'] is None else round(r['entry_price'], 4)}</td>"
        f"<td>{'' if r['bar_entry_price'] is None else round(r['bar_entry_price'], 4)}</td>"
        f"<td>{'' if r['r'] is None else round(r['r'], 2)}</td><td>{'' if r['pnl'] is None else round(r['pnl'], 2)}</td></tr>"
        for r in out["rows"])
    win = out["window"]
    return ("<!doctype html><meta charset='utf-8'><title>Fine-tune " + escape(out["run_id"]) + "</title>"
            "<style>body{background:#0f0f12;color:#ececf0;font:14px sans-serif;margin:24px}table{border-collapse:collapse}"
            "td,th{padding:4px 10px;border-bottom:1px solid #2a2a31;text-align:left}h2{font-size:15px}</style>"
            f"<h1>Fine-tune {escape(out['run_id'])}: {win['from']} .. {win['to']} ({escape(out['mode'])})</h1>"
            "<p>Hollow circle: bar-level entry. Filled triangle: fine-tuned entry. Square: fine-tuned exit.</p>"
            + "".join(parts) + f"<h2>Trades</h2><table><tr>{head}</tr>{body}</table>")


def load(store, run_id: str) -> dict:
    f = out_dir(store, run_id) / "result.json"
    if not f.is_file():
        raise LookupError(f"run {run_id!r} has no fine-tune result yet")
    return json.loads(f.read_text(encoding="utf-8"))
