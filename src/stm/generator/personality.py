"""Per-seed market personality.

With `randomize` > 0 every seed draws its own variant of the preset from
realistic ranges (scaled by `randomize`, 1.0 = the spread seen across real
stocks and the estimation uncertainty of the calibration):

- a market-wide volatility level and per-regime volatility, drift and length;
- transition probabilities (Dirichlet around the preset's rows);
- GARCH reaction / persistence, tail thickness, correlation level,
  regime-deviation share, earnings-gap size, jump rates.

So the same preset gives a calm bull decade for one seed and a volatile,
bear-heavy one for another; the same seed always gives the same market.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np



# sd of the annual drift draw per regime (estimation uncertainty of ~10 years of data)
_DRIFT_SD = {"bull": 0.05, "bear": 0.06, "range": 0.03, "crash": 0.3}
# sd of the log length factor: crashes stay short (no real crash lasted months at crash speed)
_LEN_SD = {"bull": 0.30, "bear": 0.25, "range": 0.30, "crash": 0.15}


def personalize(scen, rng: np.random.Generator, strength: float):
    """Return (scenario variant, draws dict). strength 0 returns the scenario unchanged."""
    if strength <= 0:
        return scen, {}
    s = float(strength)
    draws: dict = {}
    vol_level = math.exp(s * 0.20 * rng.standard_normal())       # calm vs. volatile market
    draws["vol_level"] = vol_level
    regs = {}
    for name, rs in scen.regimes.items():
        d_drift = s * _DRIFT_SD.get(name, 0.05) * rng.standard_normal()
        f_vol = vol_level * math.exp(s * 0.10 * rng.standard_normal())
        f_len = math.exp(s * _LEN_SD.get(name, 0.3) * rng.standard_normal())
        f_jump = math.exp(s * 0.50 * rng.standard_normal())
        mean_len = max(rs.mean_len * f_len, rs.min_len)
        regs[name] = replace(rs, drift=rs.drift + d_drift, vol=max(rs.vol * f_vol, 0.01),
                             mean_len=round(mean_len, 2), jump_intensity=rs.jump_intensity * f_jump)
        draws[name] = {"drift": regs[name].drift, "vol": regs[name].vol, "mean_len": regs[name].mean_len,
                       "jump_intensity": regs[name].jump_intensity}
    trans = {}
    conc = 40.0 / s
    for src, row in scen.transitions.items():
        keys = [k for k, v in row.items() if v > 0]
        if not keys:
            continue
        w = np.array([row[k] for k in keys], dtype=float)
        p = rng.dirichlet(w / w.sum() * conc + 1e-3)
        trans[src] = {k: float(v) for k, v in zip(keys, p)}
    draws["transitions"] = trans

    pr = scen.process
    persist = pr.garch_alpha + pr.garch_beta
    persist = float(np.clip(persist + s * 0.01 * rng.standard_normal(), 0.90, 0.985))
    alpha = float(np.clip(pr.garch_alpha * math.exp(s * 0.25 * rng.standard_normal()), 0.02, 0.25))
    beta = max(persist - alpha, 0.5)
    dof = None if pr.dof is None else float(np.clip(pr.dof + s * 1.2 * rng.standard_normal(), 3.5, 12.0))
    shift = s * 0.06 * rng.standard_normal()
    lo, hi = pr.market_corr
    s_hi = pr.sector_corr[1]
    cap = math.sqrt(max(1 - s_hi ** 2, 0.0)) - 0.02
    mc = (float(np.clip(lo + shift, 0.05, cap)), float(np.clip(hi + shift, 0.05, cap)))
    mc = (min(mc), max(mc))
    dev = float(np.clip(pr.regime_deviation * math.exp(s * 0.3 * rng.standard_normal()), 0.0, 0.8))
    earn = pr.earnings_sd * math.exp(s * 0.25 * rng.standard_normal())
    process = replace(pr, garch_alpha=round(alpha, 4), garch_beta=round(beta, 4), dof=dof, market_corr=mc,
                      regime_deviation=dev, earnings_sd=earn).validate()
    draws["process"] = {"garch_alpha": process.garch_alpha, "garch_beta": process.garch_beta, "dof": dof,
                        "market_corr": list(mc), "regime_deviation": dev, "earnings_sd": earn}
    start = scen.start
    if scen.start is None or len(regs) > 1:
        names = list(regs)
        wts = np.array([regs[n].mean_len for n in names])
        start = names[int(rng.choice(len(names), p=wts / wts.sum()))] if not scen.script else scen.start
    draws["start"] = start
    return replace(scen, regimes=regs, transitions=trans or scen.transitions, process=process, start=start), draws


