"""Hidden regime chain (Bull / Bear / Range / Crash).

A semi-Markov chain: each visit to a regime lasts min_len + a geometric number
of bars so that the mean length equals mean_len; the next regime is drawn from
the transition row of the current regime (self-transitions are not allowed).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

REGIMES: tuple[str, ...] = ("bull", "bear", "range", "crash")
REGIME_INDEX: dict[str, int] = {name: i for i, name in enumerate(REGIMES)}


@dataclass(frozen=True)
class RegimeSpec:
    drift: float               # annual drift (arithmetic: prices are a martingale when 0)
    vol: float                 # annual volatility
    mean_len: float            # mean visit length in trading days
    min_len: int               # minimum visit length in trading days
    jump_intensity: float = 0.0  # Poisson jumps per year
    jump_mean: float = -0.01     # mean log jump size
    jump_sd: float = 0.03        # sd of log jump size
    mr_strength: float = 0.0     # Ornstein-Uhlenbeck pull toward the anchor (per year)

    def __post_init__(self) -> None:
        if self.vol < 0:
            raise ValueError("vol must be >= 0")
        if self.min_len < 1:
            raise ValueError("min_len must be >= 1")
        if self.mean_len < self.min_len:
            raise ValueError("mean_len must be >= min_len")
        if self.jump_intensity < 0 or self.jump_sd < 0 or self.mr_strength < 0:
            raise ValueError("jump_intensity, jump_sd and mr_strength must be >= 0")

    def to_dict(self) -> dict:
        return asdict(self)


def validate_transitions(
    specs: dict[str, RegimeSpec], transitions: dict[str, dict[str, float]]
) -> dict[str, dict[str, float]]:
    """Check names, drop zero weights, normalise each row to sum 1."""
    for name in specs:
        if name not in REGIME_INDEX:
            raise ValueError(f"unknown regime {name!r}")
    out: dict[str, dict[str, float]] = {}
    for src, row in transitions.items():
        if src not in specs:
            raise ValueError(f"transition from regime {src!r} that has no spec")
        clean = {}
        for dst, w in row.items():
            if dst not in specs:
                raise ValueError(f"transition {src}->{dst}: {dst!r} has no spec")
            if dst == src:
                raise ValueError(f"self-transition {src}->{src} not allowed; use mean_len")
            if w < 0:
                raise ValueError(f"negative transition weight {src}->{dst}")
            if w > 0:
                clean[dst] = float(w)
        total = sum(clean.values())
        if clean:
            out[src] = {k: v / total for k, v in clean.items()}
    return out


def _visit_length(spec: RegimeSpec, scale: int, rng: np.random.Generator) -> int:
    lo = spec.min_len * scale
    mean = spec.mean_len * scale
    extra_mean = mean - lo + 1.0
    return int(lo - 1 + rng.geometric(1.0 / extra_mean))


def simulate_chain(
    n_bars: int,
    specs: dict[str, RegimeSpec],
    transitions: dict[str, dict[str, float]],
    rng: np.random.Generator,
    *,
    start: str | None = None,
    bars_per_day: int = 1,
) -> np.ndarray:
    """Return an int8 array of regime indices (into REGIMES), length n_bars."""
    if n_bars <= 0:
        return np.zeros(0, dtype=np.int8)
    rows = validate_transitions(specs, transitions)
    names = [n for n in REGIMES if n in specs]
    if not names:
        raise ValueError("at least one regime spec is required")
    if start is None:
        # start in proportion to mean length (rough stationary weight)
        w = np.array([specs[n].mean_len for n in names], dtype=float)
        current = names[int(rng.choice(len(names), p=w / w.sum()))]
    else:
        if start not in specs:
            raise ValueError(f"start regime {start!r} has no spec")
        current = start

    out = np.empty(n_bars, dtype=np.int8)
    pos = 0
    while pos < n_bars:
        row = rows.get(current)
        if not row:  # absorbing regime: stays for the rest of the history
            out[pos:] = REGIME_INDEX[current]
            break
        length = _visit_length(specs[current], bars_per_day, rng)
        out[pos:pos + length] = REGIME_INDEX[current]
        pos += length
        dsts = list(row)
        current = dsts[int(rng.choice(len(dsts), p=np.array([row[d] for d in dsts])))]
    return out


def run_lengths(labels: np.ndarray) -> list[tuple[int, int]]:
    """List of (regime index, length) runs."""
    if len(labels) == 0:
        return []
    change = np.flatnonzero(np.diff(labels)) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(labels)]))
    return [(int(labels[s]), int(e - s)) for s, e in zip(starts, ends)]


def summarize(labels: np.ndarray, *, drop_edges: bool = False) -> dict[str, dict[str, float]]:
    """Share of bars and mean run length per regime.

    drop_edges=True ignores the first and last run (truncated by the window),
    which gives an unbiased mean length when testing the chain.
    """
    runs = run_lengths(labels)
    n = len(labels)
    stats_runs = runs[1:-1] if drop_edges and len(runs) > 2 else runs
    out: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(REGIMES):
        lens = [length for r, length in stats_runs if r == idx]
        bars = int(np.sum(labels == idx)) if n else 0
        out[name] = {
            "share": bars / n if n else 0.0,
            "mean_len": float(np.mean(lens)) if lens else 0.0,
            "visits": len([1 for r, _ in runs if r == idx]),
        }
    return out


OVERRIDE_FIELDS = ("drift", "vol", "jump_intensity", "jump_mean", "jump_sd", "mr_strength")


def scripted_chain(
    script: list[dict],
    n_bars: int,
    specs: dict[str, RegimeSpec],
    transitions: dict[str, dict[str, float]],
    rng: np.random.Generator,
    *,
    bars_per_day: int = 1,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Regimes from a script of segments [{"regime": "bull", "days": 250, "drift": 0.3, ...}].

    Segments are played in order; after the script the Markov chain continues
    from the last scripted regime. Returns (labels, overrides) where overrides
    maps field -> per-bar array (NaN where the regime spec applies)."""
    labels = np.empty(n_bars, dtype=np.int8)
    overrides = {f: np.full(n_bars, np.nan) for f in OVERRIDE_FIELDS}
    pos = 0
    last = None
    for i, seg in enumerate(script):
        name = seg.get("regime")
        if name not in REGIME_INDEX:
            raise ValueError(f"script segment {i}: unknown regime {name!r}")
        if name not in specs:
            raise ValueError(f"script segment {i}: regime {name!r} has no spec in this preset")
        days = seg.get("days", seg.get("bars"))
        if not isinstance(days, (int, float)) or days <= 0:
            raise ValueError(f"script segment {i}: 'days' must be > 0")
        unknown = set(seg) - {"regime", "days", "bars"} - set(OVERRIDE_FIELDS)
        if unknown:
            raise ValueError(f"script segment {i}: unknown key(s) {', '.join(sorted(unknown))}")
        length = int(round(days)) * bars_per_day
        end = min(n_bars, pos + length)
        labels[pos:end] = REGIME_INDEX[name]
        for f in OVERRIDE_FIELDS:
            if f in seg:
                overrides[f][pos:end] = float(seg[f])
        pos, last = end, name
        if pos >= n_bars:
            break
    if pos < n_bars:
        rows = validate_transitions(specs, transitions)
        nxt = None
        if last is not None and rows.get(last):
            row = rows[last]
            dsts = list(row)
            nxt = dsts[int(rng.choice(len(dsts), p=np.array([row[d] for d in dsts])))]
        rest = simulate_chain(n_bars - pos, specs, transitions, rng,
                              start=nxt or last, bars_per_day=bars_per_day)
        labels[pos:] = rest
    return labels, overrides


def deviation_mask(n_bars: int, share: float, mean_len_days: float, rng: np.random.Generator,
                   bars_per_day: int = 1) -> np.ndarray:
    """On/off episodes (on = symbol follows its own regime chain) covering about `share` of bars."""
    if share <= 0 or n_bars == 0:
        return np.zeros(n_bars, dtype=bool)
    share = min(share, 0.95)
    on_len = mean_len_days * bars_per_day
    off_len = on_len * (1.0 - share) / share
    out = np.zeros(n_bars, dtype=bool)
    pos = 0
    state = rng.random() < share
    while pos < n_bars:
        mean = on_len if state else off_len
        length = max(1, int(rng.geometric(1.0 / max(mean, 1.0))))
        out[pos:pos + length] = state
        pos += length
        state = not state
    return out
