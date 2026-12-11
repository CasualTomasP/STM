"""Market = synthetic INDEX (market factor) + N symbols.

Generator v2:
- the market regime chain (Markov or scripted) drives the INDEX;
- each symbol follows the market regime except during deviation episodes,
  when it follows its own chain (so a stock and the market can disagree);
- shocks follow a factor model: z_i = rho_m * z_market + rho_s * z_sector
  + sqrt(1 - rho_m^2 - rho_s^2) * z_own, giving realistic correlations and
  betas; market jumps reach every symbol scaled by its beta;
- volatility clustering (GARCH / SV), jumps, OU mean reversion in Range and
  scheduled earnings gaps come from the preset's process settings.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from stm import __version__
from stm.generator import labels as mlabels
from stm.generator import candles, personality, regimes, scenarios, shocks, stylized
from stm.generator.processes import innovations

INDEX_SYMBOL = "INDEX"
MAX_SYMBOLS = 200
MAX_YEARS = 50
MAX_INTRADAY_YEARS = 1.0      # intraday bars (1Hour ... 1Min) only for markets of a year or less
ONE_SESSION_YEARS = 1.0 / candles.TRADING_DAYS     # `years` of a one-session (intraday) market
MAX_BARS_PER_SYMBOL = 2_000_000
INDEX_VOL_MULT = 0.8


@dataclass(frozen=True)
class MarketSpec:
    preset: str = "realistic"
    symbols: int = 10
    years: float = 10
    seed: int = 42
    timeframe: str = "1Day"
    start: str = "2015-01-02"
    options: dict = field(default_factory=dict)   # process overrides, e.g. {"vol_model": "sv", "jumps": False}
    script: tuple = ()                           # scripted segments (overrides the preset's script)
    shocks: tuple = ()                           # injected shock events (see generator/shocks.py)

    def __post_init__(self):
        object.__setattr__(self, "options", dict(self.options or {}))
        object.__setattr__(self, "script", tuple(dict(s) for s in (self.script or ())))
        object.__setattr__(self, "shocks", tuple(dict(s) for s in (self.shocks or ())))

    def scenario(self, store=None) -> scenarios.Scenario:
        return scenarios.get(self.preset, store)

    def validate(self, store=None) -> "MarketSpec":
        scen = self.scenario(store)
        scen.process.with_options(self.options)
        candles.session_layout(self.timeframe, scen.process.session)
        top = len(candles.FX_MAJORS) if scen.process.session == "fx" else MAX_SYMBOLS
        if not isinstance(self.symbols, int) or not 1 <= self.symbols <= top:
            raise ValueError(f"symbols must be an integer 1..{top}")
        if not 0 < float(self.years) <= MAX_YEARS:
            raise ValueError(f"years must be > 0 and <= {MAX_YEARS}")
        if self.timeframe != "1Day" and float(self.years) > MAX_INTRADAY_YEARS:
            raise ValueError(f"intraday timeframes ({self.timeframe}) are for markets of {MAX_INTRADAY_YEARS:g} year "
                             "or less; use 1Day for longer markets")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        try:
            pd.Timestamp(self.start)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"invalid start date {self.start!r}") from exc
        if self.n_days < (1 if self.timeframe != "1Day" else 2):
            raise ValueError("market must cover at least 2 trading days (intraday: one session)")
        if self.n_bars > MAX_BARS_PER_SYMBOL:
            raise ValueError(f"{self.n_bars:,} bars per symbol exceeds {MAX_BARS_PER_SYMBOL:,}; "
                             "use fewer years or a larger timeframe")
        if self.script:
            regimes.scripted_chain(list(self.script), 1, scen.regimes, scen.transitions,
                                   np.random.default_rng(0))
        shocks.validate_events(self.shocks, self.n_days, self.symbol_names)
        return self

    @property
    def n_days(self) -> int:
        return int(round(float(self.years) * candles.TRADING_DAYS))

    @property
    def session_name(self) -> str:
        sc = scenarios.PRESETS.get(self.preset)
        return sc.process.session if sc else "us"

    @property
    def n_bars(self) -> int:
        return self.n_days * candles.session_layout(self.timeframe, self.session_name).bars_per_day

    @property
    def symbol_names(self) -> list[str]:
        if self.session_name == "fx":
            return list(candles.FX_MAJORS[:self.symbols])
        width = max(2, len(str(self.symbols)))
        return [f"SYM{i:0{width}d}" for i in range(1, self.symbols + 1)]

    def market_id(self, store=None) -> str:
        """Deterministic id: same spec (and same preset content) -> same id and data."""
        canon = asdict(self)
        canon["years"] = float(self.years)
        canon["start"] = pd.Timestamp(self.start).strftime("%Y-%m-%d")
        canon["script"] = [dict(s) for s in self.script]
        canon["shocks"] = [dict(s) for s in self.shocks]
        canon["scenario"] = self.scenario(store).to_dict()
        canon["generator"] = 2
        blob = json.dumps(canon, sort_keys=True, default=str).encode()
        digest = hashlib.sha1(blob).hexdigest()[:6]
        years = f"{float(self.years):g}".replace(".", "p")
        return f"{self.preset}-{self.seed}-{self.symbols}s-{years}y-{self.timeframe}-{digest}"


@dataclass
class Market:
    id: str
    spec: MarketSpec
    bars: dict[str, pd.DataFrame]
    regimes: dict[str, pd.DataFrame]
    meta: dict = field(default_factory=dict)
    subbars: dict[str, pd.DataFrame] = field(default_factory=dict)   # symbol -> bar, k, open, high, low, close, volume
    ticks: dict[str, pd.DataFrame] = field(default_factory=dict)     # one-session synthetic: symbol -> ts, price, size
    quotes: dict[str, pd.DataFrame] = field(default_factory=dict)    # one-session: symbol -> ts, bid, ask (market time)

    @property
    def symbols(self) -> list[str]:
        return list(self.bars)


def _regime_arrays(labels: np.ndarray, overrides: dict[str, np.ndarray] | None,
                   scen: scenarios.Scenario, jump_scale: float = 1.0) -> candles.RegimeArrays:
    k = len(regimes.REGIMES)
    tab = {f: np.zeros(k) for f in regimes.OVERRIDE_FIELDS}
    for name, rs in scen.regimes.items():
        i = regimes.REGIME_INDEX[name]
        for f in regimes.OVERRIDE_FIELDS:
            tab[f][i] = getattr(rs, f)
    arr = {f: tab[f][labels] for f in regimes.OVERRIDE_FIELDS}
    if overrides:
        for f, ov in overrides.items():
            m = ~np.isnan(ov)
            if m.any():
                arr[f] = arr[f].copy()
                arr[f][m] = ov[m]
    return candles.RegimeArrays(mu=arr["drift"], sigma=arr["vol"], jump_intensity=arr["jump_intensity"] * jump_scale,
                                jump_mean=arr["jump_mean"], jump_sd=arr["jump_sd"], mr=arr["mr_strength"])


def _subbar_table(frame: pd.DataFrame, pts: np.ndarray) -> pd.DataFrame:
    """Sub-bars of every bar from its bridge points: o = previous point (bar open first), c = point, h / l = the two,
    clipped into the stored bar (shocks may have changed it); volume split evenly."""
    n, k = pts.shape
    o_bar, h_bar, l_bar, v_bar = (frame[c].to_numpy(float) for c in ("open", "high", "low", "volume"))
    c = np.clip(pts, l_bar[:, None], h_bar[:, None])
    c[:, -1] = frame["close"].to_numpy(float)
    o = np.concatenate((o_bar[:, None], c[:, :-1]), axis=1)
    return pd.DataFrame({"bar": np.repeat(np.arange(n), k), "k": np.tile(np.arange(k), n),
                         "open": o.ravel(), "high": np.maximum(o, c).ravel(), "low": np.minimum(o, c).ravel(),
                         "close": c.ravel(), "volume": np.repeat(v_bar / k, k)})


def _daily_logret(close: np.ndarray, bpd: int) -> np.ndarray:
    c = close[bpd - 1::bpd] if bpd > 1 and len(close) > bpd else close
    return np.diff(np.log(c))


def generate(spec: MarketSpec, store=None, scenario: scenarios.Scenario | None = None) -> Market:
    """Generate a market. `scenario` overrides the preset lookup (used by calibration)."""
    from dataclasses import replace as _replace

    if scenario is None:
        spec.validate(store)
    scen = scenario or spec.scenario(store)
    process = scen.process.with_options(spec.options)
    scen = _replace(scen, process=process)
    fx = process.session == "fx"
    session = candles.session_layout(spec.timeframe, process.session)
    bpd = session.bars_per_day
    days = candles.trading_days(spec.start, spec.n_days)
    ts = candles.timestamps(days, session)
    n = spec.n_bars
    nd = spec.n_days

    # streams: 0 market chain, 1 index, 2 sector factors, 3 personality + shocks, 4.. symbols (in order)
    seqs = np.random.SeedSequence(spec.seed).spawn(4 + spec.symbols)
    p_seq, shock_seq = seqs[3].spawn(2)
    draws = {}
    if process.randomize > 0:
        scen, draws = personality.personalize(scen, np.random.default_rng(p_seq), process.randomize)
        process = scen.process
    script = list(spec.script or scen.script)
    events = shocks.validate_events(spec.shocks, nd, spec.symbol_names)
    shock_rng = np.random.default_rng(shock_seq)

    chain_rng = np.random.default_rng(seqs[0])
    if script:
        m_labels, m_over = regimes.scripted_chain(script, n, scen.regimes, scen.transitions, chain_rng,
                                                  bars_per_day=bpd)
    else:
        m_labels = regimes.simulate_chain(n, scen.regimes, scen.transitions, chain_rng,
                                          start=scen.start, bars_per_day=bpd)
        m_over = None
    crash_i = regimes.REGIME_INDEX["crash"]
    first = np.arange(nd) * bpd
    crash_day = m_labels[first] == crash_i

    # market factor = INDEX (market-wide gap shocks are part of its path)
    m_gap, random_gaps = shocks.market_gaps(nd, process, events, shock_rng)
    irng = np.random.default_rng(seqs[1])
    z_m_bar = innovations(irng, n, process.dof)
    z_m_gap = innovations(irng, n, process.dof)
    m_ra = _regime_arrays(m_labels, m_over, scen)

    def gap_comp(rate, mean, sd, scale=1.0):
        # random shocks add risk, not expected return: compensate them in the drift (like jumps)
        if not process.shocks or rate <= 0:
            return 0.0
        return rate * (np.exp(scale * mean + 0.5 * (scale * sd) ** 2) - 1.0)

    m_ra.mu = m_ra.mu - gap_comp(process.gap_shock_rate, process.gap_shock_mean, process.gap_shock_sd)
    idx_params = candles.PathParams(start_price=1000.0, vol_mult=process.index_vol_mult, base_volume=50_000_000.0,
                                  tick=process.tick)
    idx_path = candles.simulate_path(m_ra, idx_params, process, session, z_m_bar, z_m_gap, irng, extra_gap=m_gap)
    mkt = shocks.market_conditions(nd, process, events, shock_rng, crash_day, idx_path.vol_mult)
    corr_bar = np.repeat(mkt["corr"], bpd)
    stressed_bar = ~np.isnan(corr_bar)

    srng = np.random.default_rng(seqs[2])
    n_sec = max(1, process.sectors)
    z_s_bar = innovations(srng, (n_sec, n), process.dof)
    z_s_gap = innovations(srng, (n_sec, n), process.dof)

    bars: dict[str, pd.DataFrame] = {}
    regs: dict[str, pd.DataFrame] = {}
    sym_meta: dict[str, dict] = {}
    bars_per_year = candles.TRADING_DAYS * bpd
    cats = list(regimes.REGIMES)
    true_cats = list(mlabels.TRUE_REGIMES)
    columns = list(candles.BAR_COLUMNS) + ["liquidity"]
    subbars: dict[str, pd.DataFrame] = {}

    def finish(sym, path, params, labels, rng, extra, halt=None, liq_day=None):
        pts_out: dict = {}
        cols = candles.build_bars(path, params, session, rng, pts_out)
        liq_bar = np.repeat(liq_day if liq_day is not None else np.ones(nd), bpd)
        cols = shocks.apply_to_bars(cols, halt if halt is not None else np.zeros(n, dtype=bool), liq_bar)
        frame = pd.DataFrame({"timestamp": ts, **cols})[columns]
        bars[sym] = frame
        subbars[sym] = _subbar_table(frame, pts_out["pts"])
        close = frame["close"].to_numpy()
        # true regime = what the price did (docs/knowledge.md section 7); the hidden generator chain is kept as `state`
        lab = mlabels.label_bars(frame)
        regs[sym] = pd.DataFrame({"timestamp": ts, "regime": pd.Categorical(lab, categories=true_cats),
                                  "state": pd.Categorical.from_codes(labels, categories=cats)})
        daily = mlabels.daily_closes(ts, close)[1] if bpd > 1 and nd >= 30 else close
        sym_meta[sym] = {
            "params": {k: v for k, v in asdict(params).items()},
            **extra,
            "first_close": float(frame["close"].iloc[0]),
            "last_close": float(frame["close"].iloc[-1]),
            # intraday: checked on daily closes (minute returns are dominated by gaps / session effects)
            "realism": stylized.realism_checks(daily, candles.TRADING_DAYS if daily is not close or bpd == 1
                                               else bars_per_year),
            "regimes": mlabels.summary(ts, lab),
        }

    finish(INDEX_SYMBOL, idx_path, idx_params, m_labels, irng, {"role": "market factor"}, liq_day=mkt["liquidity"])
    idx_ret = _daily_logret(bars[INDEX_SYMBOL]["close"].to_numpy(float), bpd)

    # compensation for market jumps passed to symbols (keeps their arithmetic drift)
    def market_jump_comp(beta):
        if not process.jumps or beta == 0:
            return None
        lam = m_ra.jump_intensity
        return lam * (np.exp(beta * m_ra.jump_mean + 0.5 * (beta * m_ra.jump_sd) ** 2) - 1.0)

    total_halts = 0
    for i, sym in enumerate(spec.symbol_names):
        rng = np.random.default_rng(seqs[4 + i])
        start_price = float(np.round(np.exp(rng.uniform(*np.log(process.price_range))), 2))
        if fx:
            start_price = candles.FX_START[sym]
        drift_mult = float(rng.uniform(*process.drift_mult_range))
        vol_mult = float(rng.uniform(*process.vol_mult_range))
        base_volume = float(np.round(np.exp(rng.uniform(*np.log(process.volume_range))), -3))
        rho_m = float(rng.uniform(*process.market_corr))
        rho_s = float(rng.uniform(*process.sector_corr))
        sector = int(rng.integers(0, n_sec))
        earn_off = int(rng.integers(1, process.earnings_every))
        own_chain = regimes.simulate_chain(n, scen.regimes, scen.transitions, rng, bars_per_day=bpd)
        mask = regimes.deviation_mask(n, process.regime_deviation if len(scen.regimes) > 1 else 0.0,
                                      process.deviation_len, rng, bpd)
        if process.shocks:
            mask &= m_labels != crash_i            # in a market crash everything falls together
        labels = np.where(mask, own_chain, m_labels).astype(np.int8)
        over = None
        if m_over is not None:
            over = {f: np.where(mask, np.nan, v) for f, v in m_over.items()}
        z_own_bar = innovations(rng, n, process.dof)
        z_own_gap = innovations(rng, n, process.dof)
        if process.factor_model:
            rm = np.where(stressed_bar, corr_bar, rho_m) if stressed_bar.any() else rho_m
            rs = rho_s * np.sqrt(np.maximum(1.0 - np.square(rm), 0.0) / max(1.0 - rho_m ** 2, 1e-9))
            w_own = np.sqrt(np.maximum(1.0 - np.square(rm) - np.square(rs), 0.0))
            z_bar = rm * z_m_bar + rs * z_s_bar[sector] + w_own * z_own_bar
            z_gap = rm * z_m_gap + rs * z_s_gap[sector] + w_own * z_own_gap
            beta_j = rho_m * vol_mult / process.index_vol_mult
            jump_scale = 1.0 - rho_m ** 2
        else:
            z_bar, z_gap, beta_j, jump_scale = z_own_bar, z_own_gap, 0.0, 1.0
        ra = _regime_arrays(labels, over, scen, jump_scale)
        mcomp = market_jump_comp(beta_j)
        if mcomp is not None:
            ra.mu = ra.mu - mcomp / max(drift_mult, 1e-9)   # compensation survives the drift multiplier
        g_scale = beta_j if process.factor_model else 1.0
        shock_comp = (gap_comp(process.gap_shock_rate, process.gap_shock_mean, process.gap_shock_sd, g_scale)
                      + gap_comp(process.news_gap_rate, process.news_gap_mean, process.news_gap_sd))
        if shock_comp:
            ra.mu = ra.mu - shock_comp / max(drift_mult, 1e-9)
        sl = shocks.symbol_layer(sym, nd, bpd, process, events, rng)
        extra_gap = sl["gap"] + (beta_j if process.factor_model else 1.0) * m_gap
        params = candles.PathParams(start_price=start_price, drift_mult=drift_mult, vol_mult=vol_mult,
                                    base_volume=base_volume, tick=candles.fx_tick(sym) if fx else process.tick,
                                    earnings_offset=earn_off if process.earnings else None)
        path = candles.simulate_path(ra, params, process, session, z_bar, z_gap, rng,
                                     market_jumps=idx_path.jumps if beta_j else None, beta=beta_j,
                                     market_h=idx_path.vol_mult if process.factor_model else None,
                                     market_h_weight=rho_m ** 2 + rho_s ** 2 if process.factor_model else 0.0,
                                     extra_gap=extra_gap)
        sret = _daily_logret(np.exp(path.log_close), bpd)
        beta_emp = float(np.cov(sret, idx_ret)[0, 1] / np.var(idx_ret, ddof=1)) if np.var(idx_ret) > 0 else None
        corr_emp = float(np.corrcoef(sret, idx_ret)[0, 1]) if np.std(sret) > 0 and np.std(idx_ret) > 0 else None
        total_halts += sl["halts"]
        finish(sym, path, params, labels, rng, {
            "sector": sector, "market_corr": rho_m if process.factor_model else 0.0,
            "sector_corr": rho_s if process.factor_model else 0.0,
            "beta": beta_emp, "corr_with_index": corr_emp,
            "regime_deviation_share": float(mask.mean()),
            "regime_agreement": float((labels == m_labels).mean()),
            "halts": sl["halts"], "halted_bars": int(sl["halt"].sum()),
            "news_gaps": int((sl["gap"] != 0).sum()),
        }, halt=sl["halt"], liq_day=np.minimum(mkt["liquidity"], sl["liquidity"]))

    names = spec.symbol_names
    summary = regimes.summarize(m_labels)          # hidden generator state of the market
    if fx:                                         # the market factor drives the pairs but is not a tradeable or shown series
        for d in (bars, regs, subbars):
            d.pop(INDEX_SYMBOL)
    meta = {
        "id": spec.market_id(store) if scenario is None else f"{scen.name}-{spec.seed}-candidate",
        "kind": "synthetic",
        "format_version": 4,              # 4: true regimes from the price path (labels.py), state = hidden chain
        "labels_version": mlabels.VERSION,
        "generator": f"stm {__version__} / generator v2",
        "created": datetime.now().replace(microsecond=0).isoformat(),
        "spec": {**asdict(spec), "script": [dict(s) for s in spec.script], "shocks": [dict(s) for s in spec.shocks]},
        "scenario": scen.to_dict(),
        "process": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(process).items()},
        "personality": draws,
        "shocks": {
            "events": events, "market_gaps": random_gaps,
            "crunch_days": int((mkt["liquidity"] < 1).sum()),
            "corr_spike_days": int((~np.isnan(mkt["corr"])).sum()),
            "halts": total_halts,
        },
        "script_used": script,
        "timeframe": spec.timeframe,
        "bars_per_day": bpd,
        "bars_per_year": bars_per_year,
        "n_bars": n,
        "n_days": nd,
        "first_timestamp": ts[0].isoformat(),
        "last_timestamp": ts[-1].isoformat(),
        "symbols": ([] if fx else [INDEX_SYMBOL]) + names,
        "regimes": sym_meta[names[0] if fx else INDEX_SYMBOL]["regimes"],     # true regimes of the INDEX (labels.py)
        "state_regimes": {k: {"share": v["share"], "mean_len_bars": v["mean_len"], "visits": v["visits"]}
                    for k, v in summary.items()},
        "per_symbol": {k: v for k, v in sym_meta.items() if not (fx and k == INDEX_SYMBOL)},
        "asset": "forex" if fx else "stocks",
        "mode": "intraday" if nd == 1 else "daily",
    }
    if fx:
        meta["session"] = {"id": "fx", "tz": "America/New_York", "shift_hours": 7, "close_min": candles.FX_MINUTES,
                           "close_by_day": {}, "days_per_year": candles.TRADING_DAYS}
    return Market(id=meta["id"], spec=spec, bars=bars, regimes=regs, meta=meta, subbars=subbars)
