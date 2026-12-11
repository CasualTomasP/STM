"""Shock injection: gap shocks, news gaps, trading halts, liquidity crunches and
correlations jumping toward 1 in crashes.

Random shocks (process.shocks = True) come from the seed; explicit events can be
injected at a given trading day, e.g. {"type": "gap", "day": 500, "size": -0.15}:

  gap        overnight gap of `size` (log) on day `day`; market-wide (every symbol,
             scaled by its beta) unless `symbols` lists some
  halt       no trading for `days` days (bars stay flat with zero volume; the
             price move during the halt shows up as a gap at the reopen)
  liquidity  volume x `level` (e.g. 0.2) and spreads / slippage x 1/level for `days` days
  corr       market-factor loading forced to `level` for `days` days: the diffusion part of
             two stocks then correlates at about level^2; earnings and news gaps stay
             idiosyncratic, so realised pairwise correlation is lower (level 0.95 -> ~0.65,
             ~0.85 with earnings and random shocks off)

Halted bars have volume 0 and liquidity 0; the engine fills nothing on them.
"""

from __future__ import annotations

import numpy as np

EVENT_TYPES = ("gap", "halt", "liquidity", "corr")


def validate_events(events, n_days: int, symbols: list[str]) -> list[dict]:
    out = []
    for i, ev in enumerate(events or ()):
        ev = dict(ev)
        typ = ev.get("type")
        if typ not in EVENT_TYPES:
            raise ValueError(f"shock {i}: type must be one of {', '.join(EVENT_TYPES)}")
        try:
            day = int(ev.get("day"))
        except (TypeError, ValueError):
            raise ValueError(f"shock {i}: 'day' (trading-day index) is required") from None
        if not 0 <= day < n_days:
            raise ValueError(f"shock {i}: day {day} outside 0..{n_days - 1}")
        unknown = set(ev) - {"type", "day", "size", "days", "level", "symbols"}
        if unknown:
            raise ValueError(f"shock {i}: unknown key(s) {', '.join(sorted(unknown))}")
        syms = ev.get("symbols", "all")
        if isinstance(syms, str) and syms != "all":
            syms = [s for s in syms.replace(";", ",").replace("+", ",").split(",") if s]
        if syms != "all":
            bad = [s for s in syms if s not in symbols and s != "INDEX"]
            if bad:
                raise ValueError(f"shock {i}: unknown symbol(s) {', '.join(bad)}")
        if typ == "gap" and "size" not in ev:
            raise ValueError(f"shock {i}: gap needs 'size' (log return, e.g. -0.15)")
        if typ in ("liquidity", "corr") and "level" not in ev:
            raise ValueError(f"shock {i}: {typ} needs 'level'")
        if typ == "corr" and not 0 <= float(ev["level"]) < 1:
            raise ValueError(f"shock {i}: corr level must be in [0, 1)")
        if typ == "liquidity" and not 0 < float(ev["level"]) <= 1:
            raise ValueError(f"shock {i}: liquidity level must be in (0, 1]")
        out.append({"type": typ, "day": day, "size": float(ev.get("size", 0.0)),
                    "days": float(ev.get("days", 1.0)), "level": float(ev.get("level", 0.0)), "symbols": syms})
    return out


def _span(ev, nd: int) -> tuple[int, int]:
    return ev["day"], min(nd, ev["day"] + max(1, int(round(ev["days"]))))


def market_gaps(nd: int, process, events: list[dict], rng: np.random.Generator) -> tuple[np.ndarray, list]:
    """Market-wide gap shocks per day (random + injected)."""
    gap = np.zeros(nd)
    random_gaps = []
    if process.shocks:
        k = rng.poisson(process.gap_shock_rate * nd / 252.0)
        days = rng.integers(1, nd, k) if nd > 1 else np.array([], dtype=int)
        sizes = process.gap_shock_mean + process.gap_shock_sd * rng.standard_normal(k)
        np.add.at(gap, days, sizes)
        random_gaps = [{"day": int(d), "size": round(float(s), 4)} for d, s in zip(days, sizes)]
    for ev in events:
        if ev["symbols"] == "all" and ev["type"] == "gap":
            gap[ev["day"]] += ev["size"]
    return gap, random_gaps


def market_conditions(nd: int, process, events: list[dict], rng: np.random.Generator,
                      market_crash_day: np.ndarray, market_h: np.ndarray) -> dict:
    """Day-level liquidity factor and correlation override for the whole market."""
    liq = np.ones(nd)
    corr = np.full(nd, np.nan)
    if process.shocks:
        stressed = market_crash_day | (market_h > 2.5)
        f = process.crunch_factor * np.exp(0.3 * rng.standard_normal(nd))
        if process.liquidity_crunch:
            liq = np.where(stressed, np.clip(f, 0.05, 1.0), liq)
        corr = np.where(market_crash_day, process.crash_corr, corr)
    for ev in events:
        if ev["symbols"] != "all":
            continue
        d0, d1 = _span(ev, nd)
        if ev["type"] == "liquidity":
            liq[d0:d1] = np.minimum(liq[d0:d1], ev["level"])
        elif ev["type"] == "corr":
            corr[d0:d1] = ev["level"]
    return {"liquidity": liq, "corr": corr}


def symbol_layer(sym: str, nd: int, bpd: int, process, events: list[dict], rng: np.random.Generator) -> dict:
    """Per-symbol news gaps, halts (per bar) and liquidity overrides (per day)."""
    gap = np.zeros(nd)
    halt = np.zeros(nd * bpd, dtype=bool)
    liq = np.ones(nd)
    n_halts = 0
    if process.shocks:
        k = rng.poisson(process.news_gap_rate * nd / 252.0)
        days = rng.integers(1, nd, k) if nd > 1 else np.array([], dtype=int)
        np.add.at(gap, days, process.news_gap_mean + process.news_gap_sd * rng.standard_normal(k))
        kh = rng.poisson(process.halt_rate * nd / 252.0)
        for _ in range(kh):
            d = int(rng.integers(1, nd)) if nd > 1 else 0
            length = max(1, int(round(rng.exponential(process.halt_days) * bpd)))
            start = d * bpd + int(rng.integers(0, bpd))
            halt[start:start + length] = True
            n_halts += 1
    for ev in events:
        if ev["symbols"] == "all":
            if ev["type"] != "halt":
                continue          # market-wide gap / liquidity / corr are handled by market_layer
        elif sym not in ev["symbols"]:
            continue
        d0, d1 = _span(ev, nd)
        if ev["type"] == "gap":
            gap[ev["day"]] += ev["size"]
        elif ev["type"] == "halt":
            halt[d0 * bpd: d1 * bpd] = True
            n_halts += 1
        elif ev["type"] == "liquidity":
            liq[d0:d1] = np.minimum(liq[d0:d1], ev["level"])
    halt[0] = False
    return {"gap": gap, "halt": halt, "liquidity": liq, "halts": n_halts}


def apply_to_bars(cols: dict[str, np.ndarray], halt: np.ndarray, liq_bar: np.ndarray) -> dict[str, np.ndarray]:
    """Flatten halted bars at the last traded close, cut volume by liquidity and add a
    `liquidity` column (1 normal, < 1 thin, 0 halted)."""
    o, h, lo, c = (cols[k].copy() for k in ("open", "high", "low", "close"))
    liq = np.clip(liq_bar, 0.0, 1.0)
    vol = cols["volume"].astype(float) * liq
    tc = cols["trade_count"].astype(float) * liq
    vwap = cols["vwap"].copy()
    if halt.any():
        last = c[0]
        for i in range(len(c)):
            if halt[i]:
                o[i] = h[i] = lo[i] = c[i] = vwap[i] = last
            else:
                last = c[i]
    liquidity = np.where(halt, 0.0, liq)
    out = dict(cols)
    out.update(open=o, high=h, low=lo, close=c, vwap=vwap,
               volume=np.where(halt, 0, np.maximum(np.round(vol), 1)).astype(np.int64),
               trade_count=np.where(halt, 0, np.maximum(np.round(tc), 1)).astype(np.int64),
               liquidity=np.round(liquidity, 4))
    return out
