"""Calibrate a preset from any daily OHLCV CSV (used for statistics only, never replayed).

Fits:
- regimes: bars labelled by trailing 60-day return / volatility (crash = large
  drawdown in a high-vol window), then per-regime drift, volatility, mean
  run length and transition frequencies;
- GARCH(1,1) alpha / beta by Gaussian quasi-maximum likelihood (grid search);
- Student-t degrees of freedom from the kurtosis of GARCH-standardised returns;
- jump intensity / size from |standardised return| > 4;
- overnight gap share of variance (needs an `open` column);
- mean-reversion strength in Range from the lag-1 autocorrelation of log
  price deviations from a 60-day moving average.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from stm.generator.regimes import REGIMES, RegimeSpec
from stm.generator.scenarios import ProcessSpec, Scenario

TD = 252


def read_ohlcv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    if "close" not in cols:
        for alt in ("adj close", "adj_close", "price"):
            if alt in cols:
                cols["close"] = cols[alt]
                break
    if "close" not in cols:
        raise ValueError("CSV needs a 'close' column")
    out = pd.DataFrame({"close": pd.to_numeric(df[cols["close"]], errors="coerce")})
    for c in ("open", "high", "low", "volume"):
        if c in cols:
            out[c] = pd.to_numeric(df[cols[c]], errors="coerce")
    for tcol in ("timestamp", "date", "time", "datetime"):
        if tcol in cols:
            out["timestamp"] = pd.to_datetime(df[cols[tcol]], errors="coerce")
            out = out.sort_values("timestamp")
            break
    out = out.dropna(subset=["close"])
    out = out[out["close"] > 0].reset_index(drop=True)
    if len(out) < 300:
        raise ValueError(f"need at least 300 bars to calibrate, got {len(out)}")
    return out


def _garch_fit_fast(r: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Coarse grid then a fine grid around the best point (keeps calibration ~1 s)."""
    r = r - r.mean()
    var0 = r.var()

    def ll(a, b):
        w = var0 * (1 - a - b)
        h = np.empty(len(r))
        h[0] = var0
        rr = r ** 2
        for t in range(1, len(r)):
            h[t] = w + a * rr[t - 1] + b * h[t - 1]
        return -0.5 * np.sum(np.log(h) + rr / h), h

    best = (-math.inf, 0.05, 0.9)
    for a in (0.02, 0.05, 0.08, 0.12, 0.18, 0.25):
        for b in (0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.96):
            if a + b < 0.995:
                v, _ = ll(a, b)
                if v > best[0]:
                    best = (v, a, b)
    _, a0, b0 = best
    for a in np.clip(a0 + np.arange(-0.03, 0.031, 0.01), 0.005, 0.4):
        for b in np.clip(b0 + np.arange(-0.04, 0.041, 0.01), 0.3, 0.985):
            if a + b < 0.995:
                v, _ = ll(a, b)
                if v > best[0]:
                    best = (v, a, b)
    _, a, b = best
    _, h = ll(a, b)
    return float(a), float(b), r / np.sqrt(h)


def label_regimes(close: np.ndarray, window: int = 60, *, centered: bool = True) -> np.ndarray:
    """Regime labels for calibration. Centred windows (offline: the data is only
    used for statistics) avoid the lag of trailing windows; crashes are marked as
    whole episodes (sharp 20-day fall into a deep drawdown)."""
    lp = pd.Series(np.log(close))
    r = lp.diff()
    half = window // 2
    if centered:
        ret_w = (lp.shift(-half) - lp.shift(half)).to_numpy()
        vol_w = r.rolling(window, center=True, min_periods=window // 2).std().to_numpy() * math.sqrt(TD)
        fall = (lp.shift(-10) - lp.shift(10)).to_numpy()
    else:
        ret_w = lp.diff(window).to_numpy()
        vol_w = r.rolling(window).std().to_numpy() * math.sqrt(TD)
        fall = lp.diff(20).to_numpy()
    peak = np.maximum.accumulate(close)
    dd = close / peak - 1.0
    med_vol = np.nanmedian(vol_w)
    ann = ret_w * TD / window
    lab = np.full(len(close), "range", dtype=object)
    lab[ann > 0.08] = "bull"
    lab[ann < -0.08] = "bear"
    lab[np.isnan(ret_w)] = "range"
    lab = _merge_short_runs(lab, min_len=20)
    crash_core = (fall < -0.15) & (vol_w > 1.5 * med_vol)
    crash = np.zeros(len(close), dtype=bool)
    for i in np.flatnonzero(crash_core):
        lo, hi = max(0, i - 10), min(len(close), i + 10)
        crash[lo:hi] = True
    crash &= (dd < -0.05) | (np.arange(len(close)) < 0)
    lab[crash] = "crash"
    return lab


def _merge_short_runs(lab: np.ndarray, min_len: int) -> np.ndarray:
    out = lab.copy()
    for _ in range(3):
        starts = np.concatenate(([0], np.flatnonzero(out[1:] != out[:-1]) + 1))
        ends = np.concatenate((starts[1:], [len(out)]))
        changed = False
        for s, e in zip(starts, ends):
            if e - s < min_len and s > 0:
                out[s:e] = out[s - 1]
                changed = True
        if not changed:
            break
    return out


def calibrate(df: pd.DataFrame, name: str) -> tuple[Scenario, dict]:
    close = df["close"].to_numpy(float)
    lp = np.log(close)
    r = np.diff(lp)
    labels = label_regimes(close)[1:]

    a, b, z = _garch_fit_fast(r)
    zc = z[np.isfinite(z)]
    kurt = float(np.mean((zc - zc.mean()) ** 4) / np.var(zc) ** 2)
    dof = float(np.clip(4.0 + 6.0 / max(kurt - 3.0, 0.2), 3.0, 30.0))
    big = np.abs(zc) > 4.0
    years = len(r) / TD
    jump_int = float(big.sum() / years)
    jump_sizes = r[np.isfinite(z)][big]

    gap_share = 0.2
    if "open" in df and df["open"].notna().all():
        o = df["open"].to_numpy(float)
        gap = np.log(o[1:] / close[:-1])
        tot = r.var()
        if tot > 0:
            gap_share = float(np.clip(gap.var() / tot, 0.0, 0.8))

    # mean reversion: AR(1) of deviation from 60-day MA in range bars
    ma = pd.Series(lp).rolling(60).mean().to_numpy()
    dev = lp - ma
    in_range = np.concatenate(([False], labels == "range"))
    ok = np.isfinite(dev) & in_range
    idx = np.flatnonzero(ok[1:] & ok[:-1]) + 1
    mr = 0.0
    if len(idx) > 50:
        x, y = dev[idx - 1], dev[idx]
        phi = float(np.dot(x - x.mean(), y - y.mean()) / np.dot(x - x.mean(), x - x.mean()))
        if 0 < phi < 1:
            mr = float(np.clip(-math.log(phi) * TD, 0.0, 30.0))

    from stm.generator.scenarios import PRESETS

    prior = PRESETS["regime_mix"]
    runs: dict[str, list[int]] = {k: [] for k in REGIMES}
    trans: dict[str, dict[str, int]] = {k: {} for k in REGIMES}
    cur, length = labels[0], 0
    for lab in labels:
        if lab == cur:
            length += 1
        else:
            runs[cur].append(length)
            trans[cur][lab] = trans[cur].get(lab, 0) + 1
            cur, length = lab, 1
    runs[cur].append(length)
    jm = float(np.mean(jump_sizes)) if len(jump_sizes) else -0.01
    js = float(np.std(jump_sizes)) if len(jump_sizes) > 1 else 0.03
    specs: dict[str, RegimeSpec] = {}
    stats = {}
    k_prior = 3.0        # pseudo-visits of the prior regime
    for k in REGIMES:
        m = labels == k
        pr = prior.regimes[k]
        visits = len([x for x in runs[k] if x > 0]) if m.any() else 0
        w = visits / (visits + k_prior)
        if m.sum() >= 5:
            rk = r[m]
            d_drift = float(np.expm1(rk.mean() + 0.5 * rk.var()) * TD)
            d_vol = float(rk.std() * math.sqrt(TD))
            d_len = float(np.mean(runs[k]))
        else:
            d_drift, d_vol, d_len, w = pr.drift, pr.vol, pr.mean_len, 0.0
        drift = w * d_drift + (1 - w) * pr.drift if k != "range" else pr.drift   # range = no trend by definition
        vol = w * d_vol + (1 - w) * pr.vol
        mean_len = w * d_len + (1 - w) * pr.mean_len
        min_len = int(max(1, min(pr.min_len, mean_len)))
        jint = w * jump_int * (3.0 if k == "crash" else 1.0) + (1 - w) * pr.jump_intensity
        specs[k] = RegimeSpec(drift=round(drift, 4), vol=round(max(vol, 0.01), 4),
                              mean_len=round(max(mean_len, min_len), 1), min_len=min_len,
                              jump_intensity=round(jint, 3),
                              jump_mean=round(w * jm + (1 - w) * pr.jump_mean, 4),
                              jump_sd=round(w * js + (1 - w) * pr.jump_sd, 4),
                              mr_strength=round(w * mr + (1 - w) * pr.mr_strength, 3) if k == "range" else 0.0)
        stats[k] = {"share": float(m.mean()), "bars": int(m.sum()), "visits": visits, "data_weight": round(w, 3),
                    "data_drift": round(d_drift, 4), "data_vol": round(d_vol, 4), "data_mean_len": round(d_len, 1)}
    transitions = {}
    for src in REGIMES:
        prow = prior.transitions.get(src, {})
        row = {}
        for dst in REGIMES:
            if dst == src:
                continue
            c = trans[src].get(dst, 0) + 2.0 * prow.get(dst, 0.0)
            if c > 0:
                row[dst] = round(c, 3)
        if row:
            transitions[src] = row
    process = ProcessSpec(vol_model="garch", garch_alpha=round(a, 3), garch_beta=round(b, 3), dof=round(dof, 2),
                          gap_share=round(gap_share, 3)).validate()
    scen = Scenario(name=name, description=f"Calibrated from {len(close)} bars", regimes=specs,
                    transitions=transitions, process=process)
    report = {"index_drift": float(np.expm1(r.mean() + 0.5 * r.var()) * TD), "bars": int(len(close)), "years": years, "garch_alpha": a, "garch_beta": b,
              "kurtosis_std_resid": kurt, "dof": dof, "jumps_per_year": jump_int, "gap_share": gap_share,
              "range_mr_strength": mr, "regimes": stats}
    return scen, report


# --- universe calibration ------------------------------------------------------------

SECTORS = {
    "tech": ["AAPL", "AMAT", "AMD", "AVGO", "CRWD", "CSCO", "IBM", "INTC", "LRCX", "MSFT", "MU", "NVDA",
             "ORCL", "PANW", "PLTR", "TXN"],
    "communication": ["GOOGL", "META", "NFLX", "DIS"],
    "consumer": ["AMZN", "TSLA", "HD", "COST", "WMT", "KO", "PG", "PM"],
    "health": ["ABBV", "AMGN", "GILD", "JNJ", "LLY", "MRK", "TMO", "UNH"],
    "financials": ["BAC", "BRK.B", "GS", "JPM", "MA", "MS", "V", "WFC"],
    "energy_industrial": ["CAT", "CVX", "GE", "LIN", "RTX", "XOM"],
}


def _pct(x, lo=10, hi=90):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    return (float(np.percentile(x, lo)), float(np.percentile(x, hi))) if len(x) else (math.nan, math.nan)


def calibrate_universe(index_df: pd.DataFrame, stocks: dict[str, pd.DataFrame], name: str,
                       sectors: dict[str, list[str]] | None = None, *, earnings: bool = True,
                       min_members: int = 5) -> tuple[Scenario, dict]:
    """Preset from an index series (regimes, GARCH, tails, jumps, MR) plus a set
    of stocks (volatility vs index, market / sector correlation, earnings gaps,
    regime agreement, price and volume ranges). `earnings=False` (indexes) skips the earnings layer;
    `min_members` is the fewest members with 250+ overlapping bars."""
    from dataclasses import replace

    scen, rep = calibrate(index_df, name)
    sectors = SECTORS if sectors is None else sectors
    sector_of = {s: k for k, v in sectors.items() for s in v}

    def dated(df):
        if "timestamp" not in df:
            raise ValueError("universe calibration needs a timestamp column in every CSV")
        d = df.copy()
        d["date"] = pd.to_datetime(d["timestamp"], utc=True).dt.tz_convert(None).dt.normalize()
        return d.drop_duplicates("date").set_index("date")

    idx = dated(index_df)
    idx_r = np.log(idx["close"]).diff()
    idx_vol = float(idx_r.std() * math.sqrt(TD))
    idx_lab = pd.Series(label_regimes(idx["close"].to_numpy(float)), index=idx.index)

    per = {}
    resid = {}
    for sym, df in stocks.items():
        d = dated(df)
        r = np.log(d["close"]).diff()
        j = pd.concat([r.rename("s"), idx_r.rename("m")], axis=1).dropna()
        if len(j) < 250:
            continue
        rho = float(j["s"].corr(j["m"]))
        rho_total = rho
        beta = float(j["s"].cov(j["m"]) / j["m"].var())
        absr = np.abs(j["s"].to_numpy(float) - j["s"].mean())
        abs_ac = float(np.corrcoef(absr[:-1], absr[1:])[0, 1])
        vol = float(j["s"].std() * math.sqrt(TD))
        resid[sym] = (j["s"] - beta * j["m"]) / (j["s"] - beta * j["m"]).std()
        gaps = None
        vol_ex = vol
        if earnings and "open" in d and d["open"].notna().all():
            gs = np.log(d["open"] / d["close"].shift())
            g = gs.dropna().to_numpy(float)
            gaps = g
            # volatility without the earnings days (the generator adds earnings gaps separately)
            k_e = max(1, len(g) // 63)
            earn_days = gs.abs().nlargest(k_e).index
            keep = ~j.index.isin(earn_days)
            ex = j["s"][keep]
            vol_ex = float(ex.std() * math.sqrt(TD))
            rho = float(ex.corr(j["m"][keep]))                     # diffusive correlation (no earnings days)
            beta = float(ex.cov(j["m"][keep]) / j["m"][keep].var())
        lab = pd.Series(label_regimes(d["close"].to_numpy(float)), index=d.index)
        common = lab.index.intersection(idx_lab.index)
        agree = float((lab.loc[common] == idx_lab.loc[common]).mean())
        rr = j["s"].to_numpy(float)
        sd0 = np.std(rr)
        a, b, z = _garch_fit_fast(np.clip(rr, -4 * sd0, 4 * sd0))   # GARCH of the diffusion, not the earnings jumps
        zc = z[np.isfinite(z)]
        kurt = float(np.mean((zc - zc.mean()) ** 4) / np.var(zc) ** 2)
        ann_drift = float(np.expm1(rr.mean() + 0.5 * rr.var()) * TD)
        per[sym] = {"rho": rho, "rho_total": rho_total, "abs_autocorr": abs_ac, "beta": beta, "vol": vol,
                    "vol_ex_earnings": vol_ex,
                    "vol_ratio": vol_ex / idx_vol, "agree": agree,
                    "garch_alpha": a, "garch_beta": b, "dof": float(np.clip(4 + 6 / max(kurt - 3, 0.2), 3, 30)),
                    "drift": ann_drift, "first_close": float(d["close"].iloc[0]),
                    "volume": _median_volume(d),
                    "gaps": gaps, "sector": sector_of.get(sym, "other")}
    if len(per) < min_members:
        raise ValueError(f"need at least {min_members} symbol(s) with 250+ overlapping bars")

    # sector loading: corr(i,j | same sector) = rho_i rho_j + s_i s_j  ->  s_i from residual correlation
    sec_load = {}
    for sym, p in per.items():
        peers = [o for o, q in per.items() if o != sym and q["sector"] == p["sector"]]
        vals = []
        for o in peers:
            c = pd.concat([resid[sym], resid[o]], axis=1).dropna()
            if len(c) > 250:
                vals.append(float(c.iloc[:, 0].corr(c.iloc[:, 1])) * math.sqrt(1 - p["rho"] ** 2)
                            * math.sqrt(1 - per[o]["rho"] ** 2))
        sec_load[sym] = math.sqrt(max(np.mean(vals), 0.0)) if vals else 0.0

    # earnings gaps: the largest ~1/63 of absolute overnight gaps per stock
    earn = []
    normal_gap = []
    for p in per.values():
        g = p["gaps"]
        if g is None or len(g) < 250:
            continue
        k = max(1, len(g) // 63)
        order = np.argsort(np.abs(g))
        earn.extend(g[order[-k:]].tolist())
        normal_gap.extend(g[order[:-k]].tolist())
    # robust: median of squared top gaps (a few crash-day gaps would dominate a mean)
    earn_sd = float(np.sqrt(max(np.median(np.square(earn)) - np.mean(np.square(normal_gap)), 1e-6))) if earn else 0.035

    p_same = sum(v["share"] ** 2 for v in rep["regimes"].values())
    agree = float(np.median([p["agree"] for p in per.values()]))
    deviation_raw = float((1 - agree) / max(1 - p_same, 1e-6))
    deviation = float(np.clip(deviation_raw, 0.0, 0.6))   # label noise inflates the raw value

    rho_lo, rho_hi = _pct([p["rho"] for p in per.values()])
    s_lo, s_hi = _pct(list(sec_load.values()))
    s_hi = min(s_hi, math.sqrt(max(1 - rho_hi ** 2 - 1e-3, 0.0)) - 1e-3)
    s_lo = min(s_lo, s_hi)
    vr_lo, vr_hi = _pct([p["vol_ratio"] for p in per.values()], 20, 80)
    idx_drift = rep.get("index_drift") or float(np.expm1(idx_r.mean() + 0.5 * idx_r.var()) * TD)
    dm = np.array([p["drift"] / idx_drift for p in per.values()]) if idx_drift > 0 else np.array([1.0])
    # survivorship: today's large caps beat the index in hindsight; keep the spread, centre it on 1
    dm_median = float(np.median(dm))
    dm = dm / dm_median if dm_median > 0 else dm
    dm_lo, dm_hi = _pct(dm, 20, 80)
    pr_lo, pr_hi = _pct([p["first_close"] for p in per.values()])
    v_lo, v_hi = _pct([p["volume"] for p in per.values()])
    if not (v_lo > 0 and v_hi >= v_lo):                  # no volume in the data (no volume column)
        v_lo, v_hi = 3e5, 5e6
    ga = float(np.median([p["garch_alpha"] for p in per.values()] + [rep["garch_alpha"]]))
    gb = float(np.median([p["garch_beta"] for p in per.values()] + [rep["garch_beta"]]))
    if ga + gb >= 0.995:
        gb = 0.994 - ga
    dof = float(np.median([p["dof"] for p in per.values()] + [rep["dof"]]))

    process = replace(
        scen.process,
        garch_alpha=round(ga, 3), garch_beta=round(gb, 3), dof=round(dof, 2),
        earnings=earnings, earnings_every=63, earnings_sd=round(earn_sd, 4),
        factor_model=True, market_corr=(round(rho_lo, 3), round(rho_hi, 3)),
        sector_corr=(round(max(s_lo, 0.0), 3), round(max(s_hi, 0.0), 3)), sectors=max(1, len(sectors)),
        regime_deviation=round(deviation, 3), index_vol_mult=1.0,
        vol_mult_range=(round(vr_lo, 3), round(vr_hi, 3)),
        drift_mult_range=(round(max(dm_lo, 0.05), 3), round(max(dm_hi, dm_lo, 0.05), 3)),
        price_range=(round(pr_lo, 2), round(pr_hi, 2)),
        volume_range=(float(round(v_lo, -3)), float(round(v_hi, -3))),
    ).validate()
    scen = replace(scen, process=process,
                   description=f"Calibrated from an index + {len(per)} stocks ({rep['years']:.1f} years of daily bars)")
    target_corr = float(np.median([p["rho_total"] for p in per.values()]))
    target_absac = float(np.median([p["abs_autocorr"] for p in per.values()]))
    scen, matching = _moment_match(scen, target_corr, target_absac, years=min(rep["years"], 10.0))
    universe = {
        "stocks": len(per), "median_vol_pct": float(np.median([p["vol"] for p in per.values()]) * 100),
        "index_vol_pct": idx_vol * 100, "median_corr": float(np.median([p["rho"] for p in per.values()])),
        "median_beta": float(np.median([p["beta"] for p in per.values()])),
        "median_sector_loading": float(np.median(list(sec_load.values()))),
        "regime_agreement": agree, "regime_deviation": deviation, "regime_deviation_raw": deviation_raw, "earnings_sd": earn_sd,
        "raw_median_drift_vs_index": dm_median,
        "garch_alpha": ga, "garch_beta": gb, "dof": dof,
        "per_stock": {s: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items() if k != "gaps"}
                      | {"sector_loading": round(sec_load[s], 4)} for s, p in per.items()},
    }
    universe["moment_matching"] = matching
    rep = {**rep, "universe": universe}
    return scen, rep


def _median_volume(d: pd.DataFrame) -> float:
    v = d["volume"].to_numpy(float) if "volume" in d else np.zeros(0)
    v = v[v > 0]
    return float(np.median(v)) if len(v) else math.nan


# --- asset-class presets from downloaded real data (stm data calibrate) -----------------------

def calibrate_real(root, preset: str) -> tuple[Scenario, dict, str]:
    """Calibrate the synthetic preset paired with a real-data preset (datasets.yaml `synthetic`) from the stored
    daily bars. Returns (scenario, report, name). stocks: index + members; one symbol: the symbol alone
    with members pinned to it."""
    from dataclasses import replace

    from stm.marketdata import build, sessions

    ds = build.datasets()
    if preset not in ds["presets"]:
        raise ValueError(f"unknown real-data preset {preset!r}; use one of {', '.join(ds['presets'])}")
    p = ds["presets"][preset]
    name, klass, bench = p.get("synthetic"), p["class"], p.get("benchmark")
    if not name:
        raise ValueError(f"preset {preset!r} has no synthetic preset to calibrate")
    sess = sessions.get(p["session"])

    def load(sym: str) -> pd.DataFrame:
        try:
            df = build._load_local(root, ds["symbols"][sym], sym, "1Day", sess)
        except build.DataMissing as exc:
            raise ValueError(str(exc)) from None
        return df.reset_index()

    syms = list(p["symbols"])
    if bench:                                    # a benchmark plus members (stocks: all symbols; indexes: the others)
        members = [s for s in syms if s != bench]
        scen, rep = calibrate_universe(load(bench), {s: load(s) for s in members}, name,
                                       None if klass == "stocks" else {"index": members},
                                       earnings=klass == "stocks", min_members=5 if klass == "stocks" else 1)
    else:                                          # a single index: members are the index itself
        df = load(syms[0])
        scen, rep = calibrate(df, name)
        vol = _median_volume(df)
        pr = replace(scen.process, earnings=False, factor_model=True, market_corr=(0.95, 0.95), sector_corr=(0.0, 0.0),
                     sectors=1, regime_deviation=0.0, index_vol_mult=1.0, vol_mult_range=(1.0, 1.0),
                     drift_mult_range=(1.0, 1.0), price_range=(float(df["close"].iloc[0]),) * 2,
                     volume_range=(vol, vol) if vol > 0 else (3e5, 5e6)).validate()
        scen = replace(scen, process=pr, description=f"{syms[0]} calibrated from {rep['years']:.1f} years of daily bars")
    rep["real_preset"] = preset
    return scen, rep, name


def _moment_match(scen: Scenario, target_corr: float, target_absac: float, *, years: float,
                  iterations: int = 3, symbols: int = 30) -> tuple[Scenario, list[dict]]:
    """Indirect inference: generate, measure median stock-index correlation and
    |r| autocorrelation, rescale the market loading and GARCH alpha, repeat."""
    from dataclasses import replace

    from stm.generator.universe import MarketSpec, generate

    log = []
    for it in range(iterations):
        m = generate(MarketSpec(preset=scen.name, symbols=symbols, years=years, seed=9000 + it), scenario=scen)
        ir = np.diff(np.log(m.bars["INDEX"]["close"].to_numpy(float)))
        corrs, acs = [], []
        for s in m.symbols[1:]:
            r = np.diff(np.log(m.bars[s]["close"].to_numpy(float)))
            corrs.append(np.corrcoef(r, ir)[0, 1])
            a = np.abs(r - r.mean())
            acs.append(np.corrcoef(a[:-1], a[1:])[0, 1])
        gc, ga = float(np.median(corrs)), float(np.median(acs))
        pr = scen.process
        log.append({"iteration": it, "corr": gc, "abs_autocorr": ga, "market_corr": list(pr.market_corr),
                    "garch_alpha": pr.garch_alpha, "garch_beta": pr.garch_beta})
        if abs(gc - target_corr) < 0.01 and abs(ga - target_absac) < 0.01:
            break
        k = target_corr / gc if gc > 0 else 1.0
        lo, hi = pr.market_corr
        s_hi = pr.sector_corr[1]
        hi_new = min(hi * k, math.sqrt(max(1 - s_hi ** 2, 0.0)) - 0.01)
        lo_new = min(lo * k, hi_new)
        persist = pr.garch_alpha + pr.garch_beta
        a_new = float(np.clip(pr.garch_alpha * (target_absac / ga if ga > 0 else 1.0), 0.02, 0.3))
        b_new = max(min(persist, 0.99) - a_new, 0.3)
        pr = replace(pr, market_corr=(round(lo_new, 3), round(hi_new, 3)), garch_alpha=round(a_new, 3),
                     garch_beta=round(b_new, 3)).validate()
        scen = replace(scen, process=pr)
    log.append({"target_corr": target_corr, "target_abs_autocorr": target_absac})
    return scen, log
