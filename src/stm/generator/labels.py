"""Market-type labels (the "true regime") from a realised OHLCV path (docs/knowledge.md section 7).

Four regimes, each recognised by its chart structure and its key indicator (on daily bars):

- Bull (uptrend): a staircase up: higher highs and higher lows; the close stays above the 200-day
  SMA and the 200-day SMA slopes up (pullbacks often bounce off the 50-day SMA).
- Bear (downtrend): 20 % or more below the recent peak; death cross (the 50-day SMA below the
  200-day SMA) with both averages sloping down (rallies fail at the 50- or 200-day line); the
  staircase is not going up (lower highs and lower lows).
- Crash (capitulation): a sudden, near-vertical plunge (-12 % within a week or -20 % within a month,
  for index-like volatility) with panic selling (a red bar with volume 2x its 50-day average or more)
  and the 14-day RSI deep in oversold territory (below 30). Overrides everything.
- Range (sideways / consolidation): ADX(14) below 20 with the moving averages flat and tangled
  together (the 50- and 200-day SMAs within a few % of each other); also every stretch that is
  none of the above.

`label_days` is the true regime (generator ground truth, never seen by a strategy), dated with hindsight: a bull run starts at its low and ends on its
  top, a bear run starts at its peak and ends on its bottom, a crash runs from the peak to the low;
  runs shorter than `min_days` join their neighbours.

Crash sizes, the staircase swing and the tangle band hold for index-like volatility (16 % a year); a
more volatile series needs proportionally larger moves. The 20 % bear threshold is the same for every
series. The generator's hidden state (the regime chain that drives drift and volatility) is kept
separately as `state`; these labels describe what the price actually did.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

BULL, BEAR, RANGE, CRASH = "bull", "bear", "range", "crash"
VERSION = 10  # bump when the rules change: saved markets are relabelled when opened
TRUE_REGIMES: tuple[str, ...] = (BULL, RANGE, BEAR, CRASH)
# labels written by 1.3.0 (correction / rally) read as what they are now: pauses = range
DIRECTION = {BULL: BULL, RANGE: RANGE, BEAR: BEAR, CRASH: CRASH, "correction": RANGE, "rally": RANGE}


@dataclass(frozen=True)
class Rules:
    fast_ma: int = 50              # the 50-day SMA ...
    slow_ma: int = 200             # ... and the 200-day SMA
    fast_slope_days: int = 10      # slope of the 50-day SMA over 10 days
    slow_slope_days: int = 20      # slope of the 200-day SMA over 20 days
    flat_pct: float = 0.5          # an SMA moving less than this over its slope window is flat
    tangle_pct: float = 3.0        # SMAs at most this far apart are tangled (scaled)
    adx_len: int = 14
    adx_max: float = 20.0          # sideways: ADX below 20 (no trend strength)
    swing_pct: float = 5.0         # staircase: swing highs / lows at least 5 % apart (scaled) ...
    step_days: int = 21            # ... or, without such swings, this month's high / low vs last month's
    step_pct: float = 1.0          # each step at least 1 % (scaled) above / below the one before
    bear_pct: float = 20.0         # bear: 20 % or more below the recent peak ...
    peak_days: int = 252           # ... the highest close of the last year
    rsi_len: int = 14
    crash_rsi: float = 30.0        # crash: RSI below 30 within the last week ...
    crash_rsi_days: int = 5
    crash_pct: float = 12.0        # ... -12 % within crash_fast_days (a week) ...
    crash_fast_days: int = 5
    crash_big_pct: float = 20.0    # ... or -20 % within crash_days (a month) ...
    crash_days: int = 21
    volume_len: int = 50           # ... with a red volume spike: 2x the 50-day average volume
    volume_spike: float = 2.0
    crash_merge_days: int = 5      # crash legs this close together are one crash
    ref_vol: float = 0.16          # sizes above are for index-like volatility
    min_days: int = 10             # true labels: shorter runs (except crashes) join their neighbours
    warmup_days: int = 50          # true labels: averages start from 50 days (expanding before 200)


RULES = Rules()
MIN_REGIME_DAYS = 60    # below this the regime rules mean nothing: everything is range
FULL_DAYS = 400         # from this the rules are used as written


def scaled_rules(days: int, rules: Rules = RULES) -> Rules | None:
    """Rules with the day-length lookbacks shrunk for a short history (None below MIN_REGIME_DAYS).
    ADX / RSI lengths, crash windows and all % thresholds stay (they are physical time / size)."""
    if days < MIN_REGIME_DAYS:
        return None
    if days >= FULL_DAYS:
        return rules
    s = days / FULL_DAYS

    def sc(x, floor):
        return max(floor, round(x * s))

    fast = sc(rules.fast_ma, 5)
    return replace(rules, fast_ma=fast, slow_ma=sc(rules.slow_ma, 20), fast_slope_days=sc(rules.fast_slope_days, 3),
                   slow_slope_days=sc(rules.slow_slope_days, 5), peak_days=sc(rules.peak_days, 20),
                   step_days=sc(rules.step_days, 5), volume_len=sc(rules.volume_len, 10),
                   warmup_days=max(fast, round(rules.warmup_days * s)), min_days=sc(rules.min_days, 3))


# ---------------------------------------------------------------- helpers

def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) runs of True."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _label_runs(lab: np.ndarray) -> list[tuple[str, int, int]]:
    out, s = [], 0
    for i in range(1, len(lab) + 1):
        if i == len(lab) or lab[i] != lab[s]:
            out.append((lab[s], s, i))
            s = i
    return out


def normal_vol(c: np.ndarray) -> float:
    """Typical annualised volatility of the series (median of 60-day windows of daily returns)."""
    c = np.asarray(c, dtype=float)
    r = np.diff(np.log(c))
    if len(r) < 20:
        return float(np.std(r) * np.sqrt(252)) if len(r) > 1 else 0.0
    rv = pd.Series(r).rolling(min(60, len(r)), min_periods=20).std().to_numpy()
    v = np.nanmedian(rv)
    return float(v * np.sqrt(252)) if np.isfinite(v) else 0.0


def vol_scale(c: np.ndarray, rules: Rules = RULES) -> float:
    """1 for index-like volatility (16 %), proportionally more for a more volatile series."""
    return max(1.0, normal_vol(c) / rules.ref_vol)


def staircase(c: np.ndarray, pct, step=0.0) -> np.ndarray:
    """+1 where the staircase goes up (higher highs and higher lows), -1 down (lower highs and lower
    lows), 0 otherwise. Causal: swing highs / lows are confirmed once price has turned `pct` % from
    them; a new high (low) beyond the last swing high (low) counts as the next step at once.
    A step counts when it is at least `step` % beyond the one before. `pct` and `step` may be scalars or
    per-bar arrays."""
    c = np.asarray(c, dtype=float)
    n = len(c)
    out = np.zeros(n, dtype=np.int8)
    th = np.broadcast_to(np.asarray(pct, dtype=float) / 100.0, (n,))
    mg = np.broadcast_to(np.asarray(step, dtype=float) / 100.0, (n,))
    peaks: list[float] = []
    troughs: list[float] = []
    state = 0
    hi = lo = ext = 0
    for t in range(n):
        x = c[t]
        if not np.isfinite(x):
            continue
        if state == 0:
            if x > c[hi]:
                hi = t
            if x < c[lo]:
                lo = t
            if x >= c[lo] * (1 + th[t]):
                troughs.append(c[lo])
                state, ext = 1, t
            elif x <= c[hi] * (1 - th[t]):
                peaks.append(c[hi])
                state, ext = -1, t
        elif state == 1:
            if x >= c[ext]:
                ext = t
            elif x <= c[ext] * (1 - th[t]):
                peaks.append(c[ext])
                state, ext = -1, t
        else:
            if x <= c[ext]:
                ext = t
            elif x >= c[ext] * (1 + th[t]):
                troughs.append(c[ext])
                state, ext = 1, t
        if peaks and x > peaks[-1]:
            h1, h0 = x, peaks[-1]
        elif len(peaks) >= 2:
            h1, h0 = peaks[-1], peaks[-2]
        else:
            continue
        if troughs and x < troughs[-1]:
            l1, l0 = x, troughs[-1]
        elif len(troughs) >= 2:
            l1, l0 = troughs[-1], troughs[-2]
        else:
            continue
        up, dn = 1 + mg[t], 1 - mg[t]
        if h1 > h0 * up and l1 > l0 * up:
            out[t] = 1
        elif h1 < h0 * dn and l1 < l0 * dn:
            out[t] = -1
    return out


def monthly_steps(c: np.ndarray, days: int = 21, step=0.0) -> np.ndarray:
    """+1 where the high and the low of the last `days` closes are above those of the `days` before, two
    steps in a row (three months, each at least `step` % higher), -1 for three months each lower, 0
    otherwise. Causal."""
    s = pd.Series(np.asarray(c, dtype=float))
    hi = s.rolling(days, min_periods=days).max()
    lo = s.rolling(days, min_periods=days).min()
    h1, h2, l1, l2 = hi.shift(days), hi.shift(2 * days), lo.shift(days), lo.shift(2 * days)
    u = 1 + np.asarray(step, dtype=float) / 100.0
    d = 1 - np.asarray(step, dtype=float) / 100.0
    with np.errstate(invalid="ignore"):
        up = (hi > h1 * u) & (h1 > h2 * u) & (lo > l1 * u) & (l1 > l2 * u)
        dn = (hi < h1 * d) & (h1 < h2 * d) & (lo < l1 * d) & (l1 < l2 * d)
    return np.where(up, 1, np.where(dn, -1, 0)).astype(np.int8)


# ---------------------------------------------------------------- the rules

@dataclass
class Features:
    sma_fast: np.ndarray
    sma_slow: np.ndarray
    crash: np.ndarray      # plunge + panic volume + oversold RSI
    bear: np.ndarray       # -20 % from the peak + death cross + both averages falling
    side: np.ndarray       # ADX < 20 + flat, tangled averages
    bull: np.ndarray       # staircase up + above a rising 200-day SMA
    hold_bull: np.ndarray  # a bull run goes on (not below a falling 200-day SMA)
    hold_bear: np.ndarray  # a bear run goes on (not above a rising 200-day SMA)
    ready: np.ndarray      # averages and ADX available


def features(o, h, lo, c, v=None, rules: Rules = RULES, k=1.0, *, strict: bool = True) -> Features:
    """Rule inputs per bar, causal. k: volatility scale (scalar or per bar). strict=False lets the
    averages start after `warmup_days` (expanding until the full window is available)."""
    from stm.indicators.momentum import rsi
    from stm.indicators.trend import adx

    r = rules
    o, h, lo, c = (np.asarray(x, dtype=float) for x in (o, h, lo, c))
    n = len(c)
    k = np.broadcast_to(np.asarray(k, dtype=float), (n,))
    s = pd.Series(c)
    mp = (lambda w: w) if strict else (lambda w: min(w, r.warmup_days))
    f = s.rolling(r.fast_ma, min_periods=mp(r.fast_ma)).mean()
    sl = s.rolling(r.slow_ma, min_periods=mp(r.slow_ma)).mean()
    f_slope = (f / f.shift(r.fast_slope_days) - 1.0).to_numpy()
    s_slope = (sl / sl.shift(r.slow_slope_days) - 1.0).to_numpy()
    f, sl = f.to_numpy(), sl.to_numpy()
    a = adx(h, lo, c, r.adx_len).adx if n > 1 else np.full(n, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        # crash: near-vertical plunge, panic volume, RSI deep oversold
        fast = c / s.rolling(r.crash_fast_days + 1, min_periods=1).max().to_numpy() - 1.0
        big = c / s.rolling(r.crash_days + 1, min_periods=1).max().to_numpy() - 1.0
        plunge = (fast <= -r.crash_pct * k / 100.0) | (big <= -r.crash_big_pct * k / 100.0)
        rs = rsi(c, r.rsi_len) if n > r.rsi_len else np.full(n, np.nan)
        oversold = pd.Series(rs).rolling(r.crash_rsi_days, min_periods=1).min().to_numpy() < r.crash_rsi
        if v is None:
            panic = np.ones(n, dtype=bool)          # no volume data: plunge + RSI only
        else:
            vol = pd.Series(np.asarray(v, dtype=float))
            avg = vol.rolling(r.volume_len, min_periods=min(20, r.volume_len)).mean().shift(1)
            prev = np.concatenate(([np.nan], c[:-1]))
            red = (c < o) | (c < prev)
            spike = red & ((vol / avg).to_numpy() >= r.volume_spike)
            panic = pd.Series(spike).rolling(r.crash_days + 1, min_periods=1).max().to_numpy() > 0
        crash = plunge & oversold & panic
        # bear: 20 % below the recent peak, death cross, both averages sloping down, staircase not up
        stairs = staircase(c, r.swing_pct * k, r.step_pct * k)
        stairs = np.where(stairs != 0, stairs, monthly_steps(c, r.step_days, r.step_pct * k))   # smooth trends
        dd = c / s.rolling(r.peak_days, min_periods=1).max().to_numpy() - 1.0
        bear = (dd <= -r.bear_pct / 100.0) & (f < sl) & (f_slope < 0) & (s_slope < 0) & (stairs <= 0)
        # sideways: no trend strength, averages flat and tangled together
        flat = r.flat_pct / 100.0
        side = ((a < r.adx_max) & (np.abs(f_slope) < flat) & (np.abs(s_slope) < flat)
                & (np.abs(f / sl - 1.0) < r.tangle_pct * k / 100.0))
        # bull: staircase up, above a rising 200-day SMA
        bull = (stairs > 0) & (c > sl) & (s_slope > flat / 2)
        hold_bull = ~((c < sl) & (s_slope <= 0))
        hold_bear = ~((c > sl) & (s_slope >= 0))
    ready = ~(np.isnan(sl) | np.isnan(s_slope) | np.isnan(f_slope) | np.isnan(a))
    return Features(f, sl, crash, bear, side & ready, bull & ready, hold_bull, hold_bear, ready)


def classify(ft: Features) -> np.ndarray:
    """Causal label per bar from the rule features (None during warmup).
    Priority: crash > bear > range (sideways rule) > bull; otherwise a bull / bear run goes on while
    price has not crossed its 200-day SMA against it, else range."""
    n = len(ft.ready)
    out = np.full(n, None, dtype=object)
    prev = None
    for t in range(n):
        if ft.crash[t]:
            lab = CRASH
        elif not ft.ready[t]:
            lab = None
        elif ft.bear[t]:
            lab = BEAR
        elif ft.side[t]:
            lab = RANGE
        elif ft.bull[t]:
            lab = BULL
        elif prev == BULL and ft.hold_bull[t]:
            lab = BULL
        elif prev == BEAR and ft.hold_bear[t]:
            lab = BEAR
        else:
            lab = RANGE
        out[t] = lab
        prev = lab
    return out


# ---------------------------------------------------------------- true labels (hindsight)

def crash_episodes(c: np.ndarray, crash: np.ndarray, rules: Rules = RULES) -> np.ndarray:
    """Crash days dated with hindsight: from the peak before the plunge to the low; legs with a short
    bounce in between are one crash."""
    c = np.asarray(c, dtype=float)
    n = len(c)
    out = np.zeros(n, dtype=bool)
    for s, e in _runs(crash):
        a = max(0, s - rules.crash_days)
        peak = a + int(np.argmax(c[a:s + 1]))
        b = min(n, e + rules.crash_merge_days)
        trough = s + int(np.argmin(c[s:b]))
        out[peak + 1:trough + 1] = True
    runs = _runs(out)
    for (_, e1), (s2, _) in zip(runs, runs[1:]):
        if s2 - e1 <= rules.crash_merge_days:
            out[e1:s2] = True
    return out


def _absorb_short(lab: np.ndarray, min_days: int) -> np.ndarray:
    """Runs shorter than min_days (crashes excepted) take the label of their longer non-crash neighbour."""
    lab = lab.copy()
    for _ in range(4):
        changed = False
        runs = _label_runs(lab)
        for i, (g, s, e) in enumerate(runs):
            if g == CRASH or e - s >= min_days:
                continue
            cands = [r for r in (runs[i - 1] if i else None, runs[i + 1] if i + 1 < len(runs) else None)
                     if r is not None and r[0] != CRASH]
            if not cands:
                continue
            new = max(cands, key=lambda r: r[2] - r[1])[0]
            if new != g:
                lab[s:e] = new
                changed = True
        if not changed:
            break
    return lab


def _date_runs(lab: np.ndarray, c: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Hindsight dating: each bull run ends on its top and each bear run on its bottom (what follows is
    range); then each run starts at its low (bull) / peak (bear) inside the range stretch before it.
    Days in `keep` (sideways by rule, crashes) are never taken over."""
    lab = lab.copy()
    for g, s, e in _label_runs(lab):
        if g == BULL:
            lab[s + int(np.argmax(c[s:e])) + 1:e] = RANGE
        elif g == BEAR:
            lab[s + int(np.argmin(c[s:e])) + 1:e] = RANGE
    for g, s, e in _label_runs(lab):
        if g not in (BULL, BEAR) or s == 0:
            continue
        j = s
        while j > 0 and lab[j - 1] == RANGE and not keep[j - 1]:
            j -= 1
        if j == s:
            continue
        seg = c[j:s + 1]
        x = j + int(np.argmin(seg) if g == BULL else np.argmax(seg))
        lab[x + 1:s] = g
    return lab


def label_days(o, h, lo, c, v=None, rules: Rules = RULES) -> np.ndarray:
    """True regime per day (hindsight)."""
    c = np.asarray(c, dtype=float)
    n = len(c)
    if n == 0:
        return np.zeros(0, dtype=object)
    rules = scaled_rules(n, rules)
    if rules is None:
        return np.full(n, RANGE, dtype=object)
    k = vol_scale(c, rules)
    ft = features(o, h, lo, c, v, rules, k, strict=False)
    lab = classify(ft)
    lab[lab == None] = RANGE                                   # noqa: E711
    crash = crash_episodes(c, ft.crash, rules)
    lab[lab == CRASH] = RANGE
    lab = _absorb_short(lab, rules.min_days)
    lab = _date_runs(lab, c, ft.side | crash)
    lab[crash] = CRASH
    lab = _absorb_short(lab, rules.min_days)
    return lab


# ---------------------------------------------------------------- bars <-> days

def daily_closes(timestamps, close) -> tuple[np.ndarray, np.ndarray]:
    """(day code per bar, last close per day)."""
    days = pd.DatetimeIndex(timestamps).normalize()
    codes, uniq = pd.factorize(days, sort=True)
    last = np.zeros(len(uniq), dtype=np.int64)
    np.maximum.at(last, codes, np.arange(len(codes)))
    return codes, np.asarray(close, dtype=float)[last]


def daily_bars(bars: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(day code per bar, daily open / high / low / close / volume)."""
    codes, close = daily_closes(bars["timestamp"], bars["close"])
    g = pd.DataFrame({k: bars[k].to_numpy(float) for k in ("open", "high", "low") if k in bars})
    g["code"] = codes
    grp = g.groupby("code", sort=True)
    out = {"close": close}
    for key, how in (("open", "first"), ("high", "max"), ("low", "min")):
        out[key] = grp[key].agg(how).to_numpy() if key in g else close
    if "volume" in bars:
        out["volume"] = pd.Series(bars["volume"].to_numpy(float)).groupby(codes).sum().to_numpy()
    return codes, out


def label_bars(bars: pd.DataFrame, rules: Rules = RULES) -> np.ndarray:
    """True regime per bar from an OHLCV frame (timestamp, open, high, low, close, volume); intraday
    bars take their day's label."""
    if len(bars) == 0:
        return np.zeros(0, dtype=object)
    codes, d = daily_bars(bars)
    lab = label_days(d["open"], d["high"], d["low"], d["close"], d.get("volume"), rules)
    return lab[codes]


def symbol_quality(bars: pd.DataFrame, forex: bool, days_per_year: float) -> tuple[np.ndarray, dict]:
    """(true label per bar, {"regimes": summary, "realism": checks on daily closes}); forex is all range."""
    from stm.generator import stylized

    lab = np.full(len(bars), RANGE, dtype=object) if forex else label_bars(bars)
    daily = daily_closes(bars["timestamp"], bars["close"])[1]
    return lab, {"regimes": summary(bars["timestamp"], lab), "realism": stylized.realism_checks(daily, days_per_year)}


def summary(timestamps, labels) -> dict:
    """Share of bars, number of episodes and mean episode length in trading days per label."""
    codes, _ = daily_closes(timestamps, np.zeros(len(labels)))
    day_lab = pd.Series(np.asarray(labels, dtype=object)).groupby(codes).last().to_numpy()
    nd = len(day_lab)
    out = {}
    lab = np.asarray(labels, dtype=object)
    for g in TRUE_REGIMES:
        runs = _runs(day_lab == g)
        out[g] = {"share": float((lab == g).mean()) if len(lab) else 0.0, "episodes": len(runs),
                  "mean_len_days": float(np.mean([e - s for s, e in runs])) if runs else 0.0}
    out["days"] = nd
    out["too_short"] = nd < MIN_REGIME_DAYS
    sr = scaled_rules(nd)
    out["windows"] = {"fast": sr.fast_ma, "slow": sr.slow_ma} if sr else None
    return out


def table(regimes: dict | None) -> list[dict]:
    """Rows {name, share, episodes, length, unit} from a regime summary in either format:
    labels.summary() (episodes, mean_len_days) or the pre-1.2 hidden-state one (visits, mean_len_bars)."""
    rows = []
    if (regimes or {}).get("too_short"):
        return rows
    for name in TRUE_REGIMES:
        r = (regimes or {}).get(name)
        if not isinstance(r, dict):
            continue
        n = r.get("episodes", r.get("visits", 0)) or 0
        if not n:
            continue
        days = "mean_len_days" in r
        rows.append({"name": name, "share": float(r.get("share", 0.0)), "episodes": int(n),
                     "length": float(r["mean_len_days"] if days else r.get("mean_len_bars", 0.0)),
                     "unit": "days" if days else "bars"})
    return rows
