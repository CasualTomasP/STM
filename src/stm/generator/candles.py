"""Calendar, timeframes and price path -> OHLCV bars.

Per bar:  log return = (mu + ou - jump_comp - h * sigma^2 / 2) * tau
                       + sqrt(h) * sigma * sqrt((1 - g) * tau) * z
          + overnight gap (first bar of a session): sqrt(h) * sigma * sqrt(g / 252) * z_gap
          + jumps (Poisson, per day) + scheduled earnings gaps
h is the volatility multiplier (GARCH(1,1) or log-normal stochastic vol,
updated once per day, mean 1); ou is the Ornstein-Uhlenbeck pull toward a
slowly moving anchor (mean-reversion strength per regime). The jump
compensation keeps mu the arithmetic drift (zero drift = martingale prices).

Only h, the OU term and the anchor are sequential; they are updated in a
plain-float loop over days, everything else is vectorised. The intrabar path
is a Brownian bridge from open to close, so High >= max(O, C), Low <= min(O, C).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from stm.generator.processes import brownian_bridge

TRADING_DAYS = 252
SESSION_MINUTES = 390          # 09:30 - 16:00
SESSION_OPEN = pd.Timedelta(hours=9, minutes=30)

# timeframe -> (bar minutes, intrabar sub-steps)
TIMEFRAMES: dict[str, tuple[int, int]] = {
    "1Day": (390, 32),
    "1Hour": (60, 16),
    "15Min": (15, 8),
    "5Min": (5, 6),
    "1Min": (1, 4),
}

# Volume model, calibrated 2026-11-24 on Alpaca SIP data of 21 US large caps (1Min 2023-26, 1Day 2016-26).
# Intraday share curve per session minute: decay from the open, ramp into the close, auction prints at both ends.
_MIN = np.arange(SESSION_MINUTES, dtype=float)
VOLUME_CURVE = 0.518 + 1.38 * np.exp(-_MIN / 50.0) + 3.754 * np.exp(-(SESSION_MINUTES - 1 - _MIN) / 10.5)
VOLUME_CURVE[0] += 8.03
VOLUME_CURVE[-1] += 7.14
VOLUME_CURVE /= VOLUME_CURVE.mean()
# bar level: (log-volume slope on |bar return| / sd, residual sd, residual lag-1 autocorrelation within the day)
VOLUME_BAR = {"1Hour": (0.13, 0.45, 0.8), "15Min": (0.16, 0.31, 0.45),
              "5Min": (0.175, 0.37, 0.33), "1Min": (0.25, 0.49, 0.30)}
VOLUME_DAY_SLOPE = 0.215                      # daily log-volume per unit |day return| / sd
VOLUME_VOL_ELASTICITY = 0.38                  # log-volume per log of the day's volatility (vs the path median)
VOLUME_PANIC = 0.05                           # extra log-volume per sigma of a fall beyond 2 sigma
VOLUME_DAY_NOISE = ((0.7, 0.25), (0.99, 0.25))  # day-level AR(1) (phi, sd): fast and slow (tuned to real)
TRADE_SIZE = 48.0                             # median shares per trade

# forex: 24 h session in market time (New York local + 7 h: 00:00 = the 17:00 rollover), activity by UTC hour
# (Asia ramp, London open 07-08, New York / overlap 12-16, trough 21-23; knowledge 6)
FX_MINUTES = 1440
FX_MAJORS = ("EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD")
FX_START = {"EURUSD": 1.08, "GBPUSD": 1.27, "USDJPY": 150.0, "USDCHF": 0.88, "AUDUSD": 0.66, "USDCAD": 1.36,
            "NZDUSD": 0.61}


def fx_tick(sym: str) -> float:
    """Half a pipette: mid prices of bid / ask on the pipette grid sit on this grid."""
    return 0.0005 if sym.endswith("JPY") else 0.000005


def _fx_curve() -> np.ndarray:
    u = (np.arange(FX_MINUTES) / 60.0 - 2.0) % 24.0          # UTC hour (winter time) of each market minute
    g = lambda c, w: np.exp(-0.5 * (((u - c + 12.0) % 24.0 - 12.0) / w) ** 2)
    c = 0.2 + 0.35 * g(3.0, 2.5) + 0.9 * g(8.0, 1.5) + 1.3 * g(14.5, 2.0)
    return c / c.mean()


FX_CURVE = _fx_curve()

BAR_COLUMNS =("timestamp", "open", "high", "low", "close", "volume", "trade_count", "vwap")


@dataclass(frozen=True)
class Session:
    timeframe: str
    offsets: np.ndarray     # minutes after the session open for each bar start
    durations: np.ndarray   # minutes in each bar
    substeps: int
    minutes: int = SESSION_MINUTES    # session length
    open_min: int = 570               # session open, minutes after market midnight (fx: 0)
    curve: np.ndarray | None = None   # intraday activity share per session minute (None: the US curve)

    @property
    def bars_per_day(self) -> int:
        return len(self.offsets)


def session_layout(timeframe: str, session: str = "us") -> Session:
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"unknown timeframe {timeframe!r}; use one of {', '.join(TIMEFRAMES)}")
    minutes, substeps = TIMEFRAMES[timeframe]
    if session == "fx":
        if timeframe == "1Day":
            raise ValueError("forex markets are intraday only (1Hour, 15Min, 5Min or 1Min)")
        offsets = np.arange(0, FX_MINUTES, minutes)
        return Session(timeframe, offsets.astype(int), np.minimum(minutes, FX_MINUTES - offsets).astype(int), substeps,
                       FX_MINUTES, 0, FX_CURVE)
    offsets = np.arange(0, SESSION_MINUTES, minutes)
    durations = np.minimum(minutes, SESSION_MINUTES - offsets)
    return Session(timeframe, offsets.astype(int), durations.astype(int), substeps)


def trading_days(start, n_days: int) -> pd.DatetimeIndex:
    """Weekdays from `start` (rolled forward to a weekday); no holidays."""
    return pd.bdate_range(start=pd.Timestamp(start), periods=n_days)


def timestamps(days: pd.DatetimeIndex, session: Session) -> pd.DatetimeIndex:
    if session.timeframe == "1Day":
        return pd.DatetimeIndex(days.normalize())
    base = np.repeat(days.normalize().values, session.bars_per_day)
    offs = np.tile(session.offsets, len(days)).astype("timedelta64[m]")
    return pd.DatetimeIndex(base + np.timedelta64(pd.Timedelta(minutes=session.open_min)) + offs)


@dataclass(frozen=True)
class PathParams:
    start_price: float
    drift_mult: float = 1.0
    vol_mult: float = 1.0
    base_volume: float = 1_000_000.0
    tick: float = 0.01
    earnings_offset: int | None = None   # day offset of the first earnings gap (None = no earnings)


@dataclass
class RegimeArrays:
    """Per-bar process parameters (after regime lookup and script overrides)."""
    mu: np.ndarray
    sigma: np.ndarray
    jump_intensity: np.ndarray
    jump_mean: np.ndarray
    jump_sd: np.ndarray
    mr: np.ndarray


@dataclass
class PathResult:
    log_close: np.ndarray
    gap: np.ndarray            # per bar (non-zero on session opens)
    ret: np.ndarray            # intraday part per bar
    intraday_sd: np.ndarray    # per bar, after the vol multiplier
    vol_mult: np.ndarray       # h per day
    jumps: np.ndarray          # log jump per day (systematic + own)


def simulate_path(ra: RegimeArrays, params: PathParams, process, session: Session,
                  z_bar: np.ndarray, z_gap: np.ndarray, rng: np.random.Generator,
                  market_jumps: np.ndarray | None = None, beta: float = 0.0,
                  market_h: np.ndarray | None = None, market_h_weight: float = 0.0,
                  extra_gap: np.ndarray | None = None) -> PathResult:
    """Price path of one symbol from unit-variance shocks z_bar / z_gap (already
    combined with the factor model by the caller)."""
    n = len(ra.mu)
    bpd = session.bars_per_day
    if n == 0 or n % bpd:
        raise ValueError("bar count must be a whole, non-zero number of sessions")
    nd = n // bpd
    g = process.gap_share
    mu = ra.mu * params.drift_mult
    sigma = ra.sigma * params.vol_mult
    tau = np.tile(session.durations, nd).astype(float) / session.minutes / TRADING_DAYS

    # jumps: Poisson count per day from the regime at the session open
    first = np.arange(nd) * bpd
    lam_d = ra.jump_intensity[first] if process.jumps else np.zeros(nd)
    counts = rng.poisson(lam_d / TRADING_DAYS)
    jsize = counts * ra.jump_mean[first] + np.sqrt(counts) * ra.jump_sd[first] * rng.standard_normal(nd)
    jumps = np.where(counts > 0, jsize, 0.0)
    if market_jumps is not None and beta:
        jumps = jumps + beta * market_jumps
    jump_bar = first + rng.integers(0, bpd, nd)
    # compensation so jumps don't change the arithmetic drift
    comp = (ra.jump_intensity * (np.exp(ra.jump_mean + 0.5 * ra.jump_sd ** 2) - 1.0)) if process.jumps \
        else np.zeros(n)

    # earnings gaps (scheduled, idiosyncratic)
    earn = np.zeros(nd)
    if process.earnings and params.earnings_offset is not None:
        days = np.arange(nd)
        hit = (days >= params.earnings_offset) & ((days - params.earnings_offset) % process.earnings_every == 0)
        hit[0] = False
        earn[hit] = process.earnings_sd * rng.standard_normal(int(hit.sum()))

    # vectorised components
    c1 = (mu - comp) * tau
    c2 = 0.5 * sigma ** 2 * (1.0 - g) * tau          # convexity of the intraday part
    sd_bar = sigma * np.sqrt((1.0 - g) * tau)
    c3 = sd_bar * z_bar
    sd_gap = sigma[first] * math.sqrt(g / TRADING_DAYS)
    G = sd_gap * z_gap[first]
    G[0] = 0.0
    S1 = c1.reshape(nd, bpd).sum(1)
    S2 = c2.reshape(nd, bpd).sum(1)
    S3 = c3.reshape(nd, bpd).sum(1)
    T = tau.reshape(nd, bpd).sum(1)
    gap_var = np.where(np.arange(nd) > 0, sd_gap ** 2, 0.0)
    sd_day = np.sqrt((sd_bar ** 2).reshape(nd, bpd).sum(1) + gap_var)
    Z = np.divide(S3 + G, sd_day, out=np.zeros(nd), where=sd_day > 0)
    G2 = (0.5 * sd_gap ** 2) * (np.arange(nd) > 0)   # convexity of the gap term
    mr_d = ra.mr[first]
    J = jumps
    E = earn if extra_gap is None else earn + extra_gap

    # sequential day loop (plain floats)
    h_d = np.empty(nd)
    ou_d = np.empty(nd)
    model = process.vol_model
    a, b = process.garch_alpha, process.garch_beta
    omega = 1.0 - a - b
    phi, eta = process.sv_phi, process.sv_eta
    lmean = -0.5 * eta ** 2 / (1.0 - phi ** 2) if model == "sv" else 0.0
    loggvar = lmean
    h = 1.0
    lp = math.log(params.start_price)
    anchor = lp
    k_anchor = 1.0 - math.exp(-math.log(2.0) / max(process.anchor_halflife, 1e-6))
    S1l, S2l, S3l, Gl, G2l, Tl, Zl, Jl, El, MRl = (x.tolist() for x in (S1, S2, S3, G, G2, T, Z, J, E, mr_d))
    mh = market_h.tolist() if market_h is not None and market_h_weight > 0 else None
    wm = market_h_weight
    h_own = 1.0
    for d in range(nd):
        # volatility regimes are largely market-wide: blend the market's state with the own one
        h = wm * mh[d] + (1.0 - wm) * h_own if mh is not None else h_own
        ou = -MRl[d] * (lp - anchor) if MRl[d] > 0 else 0.0
        sh = math.sqrt(h)
        day = S1l[d] + ou * Tl[d] - h * (S2l[d] + G2l[d]) + sh * (S3l[d] + Gl[d]) + Jl[d] + El[d]
        h_d[d] = h
        ou_d[d] = ou
        lp += day
        anchor += (lp - anchor) * k_anchor
        z = Zl[d]
        if model == "garch":
            h_own = omega + a * h_own * z * z + b * h_own
        elif model == "sv":
            loggvar = lmean + phi * (loggvar - lmean) + eta * rng.standard_normal()
            h_own = math.exp(loggvar)
        h_own = min(max(h_own, 0.05), 25.0)

    hb = np.repeat(h_d, bpd)
    oub = np.repeat(ou_d, bpd)
    ret = c1 + oub * tau - hb * c2 + np.sqrt(hb) * c3
    np.add.at(ret, jump_bar, J)
    gap = np.zeros(n)
    gap[first] = np.sqrt(h_d) * G - h_d * G2 + E
    log_close = math.log(params.start_price) + np.cumsum(gap + ret)
    return PathResult(log_close, gap, ret, np.sqrt(hb) * sd_bar, h_d, J)


def build_bars(path: PathResult, params: PathParams, session: Session, rng: np.random.Generator,
               points_out: dict | None = None) -> dict[str, np.ndarray]:
    """OHLCV + VWAP + trade count from a simulated path. `points_out` (optional) receives the tick-rounded
    bridge points (n bars x substeps) for the intrabar sub-bar table; it draws no random numbers."""
    n = len(path.ret)
    bpd = session.bars_per_day
    log_p0 = math.log(params.start_price)
    log_close = path.log_close
    log_open = np.concatenate(([log_p0], log_close[:-1])) + path.gap
    # bridge from open to close; jumps are part of ret and may sit anywhere in the bar
    bridge = brownian_bridge(rng, path.ret, np.maximum(path.intraday_sd, 1e-12), session.substeps)
    lpath = log_open[:, None] + bridge
    log_high = np.maximum(log_open, lpath.max(axis=1))
    log_low = np.minimum(log_open, lpath.min(axis=1))
    vwap = np.exp(lpath).mean(axis=1)

    tick = params.tick
    if points_out is not None:
        points_out["pts"] = _round_tick(np.exp(lpath), tick)
    o = _round_tick(np.exp(log_open), tick)
    c = _round_tick(np.exp(log_close), tick)
    h = np.maximum(_round_tick(np.exp(log_high), tick), np.maximum(o, c))
    lo = np.minimum(_round_tick(np.exp(log_low), tick), np.minimum(o, c))
    vwap = np.clip(np.round(vwap, 4), lo, h)

    volume = params.base_volume * _volume_factor(path, session, rng)
    volume = np.maximum(np.round(volume), 1).astype(np.int64)
    avg_trade = TRADE_SIZE * np.exp(rng.normal(0.0, 0.2, n))
    trade_count = np.maximum(np.round(volume / avg_trade), 1).astype(np.int64)
    return {"open": o, "high": h, "low": lo, "close": c,
            "volume": volume, "trade_count": trade_count, "vwap": vwap}


def _ar1(rng: np.random.Generator, rows: int, cols: int, phi: float, sd: float) -> np.ndarray:
    """Stationary AR(1) along axis 1 with marginal sd `sd`, mean -sd^2/2 (exp of it has mean 1)."""
    z = rng.normal(0.0, sd, (rows, cols))
    k = math.sqrt(1.0 - phi * phi)
    for j in range(1, cols):
        z[:, j] = phi * z[:, j - 1] + k * z[:, j]
    return z - 0.5 * sd * sd


def _log_mean_exp_abs(a: float) -> float:
    """log E[exp(a |z|)], z standard normal: keeps the activity term mean 1."""
    return a * a / 2.0 + math.log(1.0 + math.erf(a / math.sqrt(2.0)))


def _volume_factor(path: PathResult, session: Session, rng: np.random.Generator) -> np.ndarray:
    """Volume per bar as a multiple of the mean daily volume: intraday share x day level x bar level."""
    bpd = session.bars_per_day
    nd = len(path.ret) // bpd
    share = np.tile(np.add.reduceat(VOLUME_CURVE if session.curve is None else session.curve, session.offsets)
                    / session.minutes, nd)
    sd = np.maximum(path.intraday_sd, 1e-12).reshape(nd, bpd)
    day_ret = (path.ret + path.gap).reshape(nd, bpd).sum(axis=1)
    sd_day = np.sqrt((sd ** 2).sum(axis=1))
    z = day_ret / sd_day
    z = z / (np.median(np.abs(z)) / 0.6745)       # robust sd 1 (the gap and jumps are not in sd)
    a = VOLUME_DAY_SLOPE
    log_day = a * np.minimum(np.abs(z), 10.0) - _log_mean_exp_abs(a)
    log_day += VOLUME_VOL_ELASTICITY * np.log(sd_day / np.median(sd_day))   # busier (more volatile) markets trade more
    # panic selling: falls beyond 2 sigma draw extra volume (crash capitulation spikes)
    log_day += VOLUME_PANIC * np.clip(-z - 2.0, 0.0, 8.0)
    for phi, s in VOLUME_DAY_NOISE:
        log_day += _ar1(rng, 1, nd, phi, s)[0]
    log_v = np.repeat(log_day, bpd)
    if bpd > 1:
        a, s, phi = VOLUME_BAR[session.timeframe]
        xb = np.minimum(np.abs(path.ret.reshape(nd, bpd)) / sd, 10.0)
        log_v += (a * xb - _log_mean_exp_abs(a) + _ar1(rng, nd, bpd, phi, s)).ravel()
    return share * np.exp(log_v)


def _round_tick(x: np.ndarray, tick: float) -> np.ndarray:
    return np.maximum(np.round(np.round(x / tick) * tick, 10), tick)
