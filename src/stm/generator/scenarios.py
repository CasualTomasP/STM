"""Market presets: regime parameters, transitions, process layers, scripts.

Built-in presets plus custom ones (db/presets/<name>.yaml, e.g. written by
`stm market calibrate`). A scripted preset plays a fixed list of segments
`(regime, days, overrides)` and then continues with the Markov chain.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import yaml

from stm.generator.regimes import OVERRIDE_FIELDS, REGIME_INDEX, RegimeSpec


@dataclass(frozen=True)
class ProcessSpec:
    """Process layers on top of the regime drift / volatility."""
    vol_model: str = "garch"          # garch | sv | none
    garch_alpha: float = 0.07
    garch_beta: float = 0.90
    sv_phi: float = 0.97              # stochastic-vol persistence (daily)
    sv_eta: float = 0.12              # stochastic-vol shock sd (log)
    dof: float | None = 5.0           # Student-t innovations (None = normal)
    gap_share: float = 0.2            # share of daily variance overnight
    jumps: bool = True
    earnings: bool = True
    earnings_every: int = 63          # trading days between scheduled earnings gaps
    earnings_sd: float = 0.035        # sd of the earnings gap (log)
    anchor_halflife: float = 60.0     # days; OU anchor follows price slowly
    factor_model: bool = True
    market_corr: tuple = (0.45, 0.8)  # per-symbol correlation with the market factor (range)
    sector_corr: tuple = (0.15, 0.35)  # per-symbol loading on its sector factor (range)
    sectors: int = 4
    regime_deviation: float = 0.15    # share of time a symbol follows its own regime chain
    deviation_len: float = 40.0       # mean days of a deviation episode
    index_vol_mult: float = 0.8       # INDEX volatility relative to the regime volatility
    vol_mult_range: tuple = (0.85, 1.3)    # symbol volatility relative to the regime volatility
    drift_mult_range: tuple = (0.8, 1.2)   # symbol drift relative to the regime drift
    price_range: tuple = (15.0, 250.0)     # start prices (log-uniform)
    volume_range: tuple = (3e5, 5e6)       # mean shares per day (log-uniform)
    randomize: float = 0.0            # per-seed market personality (0 off, 1 = realistic spread)
    shocks: bool = False              # random shock injection (see generator/shocks.py)
    gap_shock_rate: float = 0.3       # market-wide gap shocks per year
    gap_shock_mean: float = -0.02
    gap_shock_sd: float = 0.04
    news_gap_rate: float = 0.5        # single-stock news gaps per year (besides earnings)
    news_gap_mean: float = -0.01
    news_gap_sd: float = 0.08
    halt_rate: float = 0.15           # trading halts per stock per year
    halt_days: float = 0.5            # mean halt length in trading days
    liquidity_crunch: bool = True     # thin markets in crashes / volatility spikes (with shocks)
    crunch_factor: float = 0.35       # volume multiplier in a crunch (spreads x 1/factor)
    crash_corr: float = 0.9           # correlation with the market during crashes (with shocks)
    tick: float = 0.01                # price grid left out of the market id while 0.01
    session: str = "us"               # us (09:30-16:00) | fx (24 h, intraday only); left out of the market id while us

    def validate(self) -> "ProcessSpec":
        if self.vol_model not in ("garch", "sv", "none"):
            raise ValueError("vol_model must be garch, sv or none")
        if self.garch_alpha < 0 or self.garch_beta < 0 or self.garch_alpha + self.garch_beta >= 0.999:
            raise ValueError("GARCH needs alpha, beta >= 0 and alpha + beta < 0.999")
        if not 0 <= self.sv_phi < 1 or self.sv_eta < 0:
            raise ValueError("stochastic vol needs 0 <= phi < 1 and eta >= 0")
        if self.dof is not None and self.dof <= 2:
            raise ValueError("dof must be > 2 (or None for normal)")
        if not 0 <= self.gap_share < 1:
            raise ValueError("gap_share must be in [0, 1)")
        lo, hi = self.market_corr
        slo, shi = self.sector_corr
        if not (0 <= lo <= hi < 1 and 0 <= slo <= shi < 1 and hi ** 2 + shi ** 2 < 1):
            raise ValueError("correlation ranges must satisfy market^2 + sector^2 < 1")
        if self.sectors < 1 or self.earnings_every < 5:
            raise ValueError("sectors >= 1 and earnings_every >= 5 required")
        if not 0 <= self.regime_deviation < 1:
            raise ValueError("regime_deviation must be in [0, 1)")
        for name in ("vol_mult_range", "drift_mult_range", "price_range", "volume_range"):
            lo2, hi2 = getattr(self, name)
            if not 0 < lo2 <= hi2:
                raise ValueError(f"{name} must be (low, high) with 0 < low <= high")
        if self.index_vol_mult <= 0:
            raise ValueError("index_vol_mult must be > 0")
        if not 0 <= self.randomize <= 3:
            raise ValueError("randomize must be in [0, 3]")
        if not 0 < self.crunch_factor <= 1 or not 0 <= self.crash_corr < 1:
            raise ValueError("crunch_factor must be in (0, 1] and crash_corr in [0, 1)")
        if self.tick <= 0:
            raise ValueError("tick must be > 0")
        if self.session not in ("us", "fx"):
            raise ValueError("session must be us or fx")
        for name in ("gap_shock_rate", "news_gap_rate", "halt_rate", "halt_days", "gap_shock_sd", "news_gap_sd"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        return self

    def with_options(self, options: dict) -> "ProcessSpec":
        names = {f.name: f for f in fields(self)}
        clean = {}
        for k, v in (options or {}).items():
            if k not in names:
                raise ValueError(f"unknown market option {k!r}; options: {', '.join(names)}")
            cur = getattr(self, k)
            if isinstance(cur, bool):
                v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on")
            elif isinstance(cur, tuple):
                v = tuple(float(x) for x in (v if isinstance(v, (list, tuple)) else str(v).split(",")))
            elif k == "dof":
                v = None if v in (None, "none", "None", "") else float(v)
            elif isinstance(cur, int):
                v = int(v)
            elif isinstance(cur, float):
                v = float(v)
            clean[k] = v
        return replace(self, **clean).validate()


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    regimes: dict[str, RegimeSpec]
    transitions: dict[str, dict[str, float]] = field(default_factory=dict)
    start: str | None = None
    process: ProcessSpec = field(default_factory=ProcessSpec)
    script: tuple = ()          # tuple of segment dicts

    def to_dict(self) -> dict:
        process = asdict(self.process)
        if process["tick"] == 0.01:                 # keeps the ids of markets made before `tick` existed
            del process["tick"]
        if process["session"] == "us":
            del process["session"]
        return {
            "name": self.name, "description": self.description,
            "regimes": {k: v.to_dict() for k, v in self.regimes.items()},
            "transitions": self.transitions, "start": self.start,
            "process": process, "script": [dict(s) for s in self.script],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        regs = {}
        for k, v in (d.get("regimes") or {}).items():
            if k not in REGIME_INDEX:
                raise ValueError(f"unknown regime {k!r}")
            regs[k] = RegimeSpec(**v)
        if not regs:
            raise ValueError("preset needs at least one regime")
        proc = d.get("process") or {}
        for key in ("market_corr", "sector_corr", "vol_mult_range", "drift_mult_range", "price_range", "volume_range"):
            if key in proc:
                proc[key] = tuple(proc[key])
        process = ProcessSpec(**proc).validate()
        script = tuple(dict(s) for s in (d.get("script") or ()))
        for i, s in enumerate(script):
            bad = set(s) - {"regime", "days", "bars"} - set(OVERRIDE_FIELDS)
            if bad:
                raise ValueError(f"script segment {i}: unknown key(s) {', '.join(sorted(bad))}")
        return cls(name=d.get("name", "custom"), description=d.get("description", ""), regimes=regs,
                   transitions=d.get("transitions") or {}, start=d.get("start"), process=process,
                   script=script)


# Normal regime set (docs/knowledge.md section 6: mean lengths Bull 120, Bear 60, Range 80, Crash 10)
_BULL = RegimeSpec(drift=0.17, vol=0.14, mean_len=120, min_len=20, jump_intensity=0.5, jump_mean=-0.005, jump_sd=0.025)
_BEAR = RegimeSpec(drift=-0.18, vol=0.24, mean_len=60, min_len=15, jump_intensity=2.0, jump_mean=-0.015, jump_sd=0.035)
_RANGE = RegimeSpec(drift=0.0, vol=0.12, mean_len=80, min_len=15, jump_intensity=0.5, jump_mean=0.0, jump_sd=0.02,
                    mr_strength=8.0)
_CRASH = RegimeSpec(drift=-1.6, vol=0.55, mean_len=10, min_len=3, jump_intensity=12.0, jump_mean=-0.03, jump_sd=0.04)

_MIX_TRANSITIONS = {
    "bull": {"range": 0.55, "bear": 0.35, "crash": 0.10},
    "bear": {"range": 0.40, "bull": 0.40, "crash": 0.20},
    "range": {"bull": 0.50, "bear": 0.40, "crash": 0.10},
    "crash": {"bear": 0.50, "range": 0.30, "bull": 0.20},
}
_ALL = {"bull": _BULL, "bear": _BEAR, "range": _RANGE, "crash": _CRASH}

PRESETS: dict[str, Scenario] = {
    "regime_mix": Scenario(
        "regime_mix", "Default: all four regimes with realistic lengths and transitions.",
        _ALL, _MIX_TRANSITIONS),
    "random_walk": Scenario(
        "random_walk",
        "Null test: zero drift, constant volatility, no jumps, one regime (labelled Range). "
        "Every strategy should lose about its costs here.",
        {"range": RegimeSpec(drift=0.0, vol=0.18, mean_len=1, min_len=1)}, {}, start="range",
        process=ProcessSpec(vol_model="none", jumps=False, earnings=False, regime_deviation=0.0)),
    "steady_bull": Scenario(
        "steady_bull", "Long bull phases with short pauses and rare, shallow pullbacks.",
        {"bull": RegimeSpec(drift=0.20, vol=0.13, mean_len=300, min_len=60, jump_intensity=0.3),
         "range": RegimeSpec(drift=0.02, vol=0.11, mean_len=30, min_len=10, mr_strength=6.0),
         "bear": RegimeSpec(drift=-0.15, vol=0.20, mean_len=25, min_len=10, jump_intensity=1.5)},
        {"bull": {"range": 0.7, "bear": 0.3}, "range": {"bull": 0.9, "bear": 0.1},
         "bear": {"bull": 0.6, "range": 0.4}}, start="bull"),
    "grinding_bear": Scenario(
        "grinding_bear", "Long, slow decline with relief rallies and occasional crashes.",
        {"bear": RegimeSpec(drift=-0.14, vol=0.22, mean_len=250, min_len=60, jump_intensity=2.0, jump_mean=-0.015),
         "range": RegimeSpec(drift=0.0, vol=0.16, mean_len=30, min_len=10, mr_strength=6.0),
         "bull": RegimeSpec(drift=0.15, vol=0.18, mean_len=20, min_len=8),
         "crash": _CRASH},
        {"bear": {"range": 0.5, "bull": 0.3, "crash": 0.2}, "range": {"bear": 0.8, "bull": 0.2},
         "bull": {"bear": 0.8, "range": 0.2}, "crash": {"bear": 0.7, "range": 0.3}}, start="bear"),
    "choppy_range": Scenario(
        "choppy_range", "Mostly sideways (mean-reverting) with short trend bursts in both directions.",
        {"range": RegimeSpec(drift=0.0, vol=0.16, mean_len=250, min_len=40, mr_strength=10.0, jump_intensity=0.5),
         "bull": RegimeSpec(drift=0.25, vol=0.16, mean_len=20, min_len=8),
         "bear": RegimeSpec(drift=-0.25, vol=0.20, mean_len=20, min_len=8, jump_intensity=1.5)},
        {"range": {"bull": 0.5, "bear": 0.5}, "bull": {"range": 0.8, "bear": 0.2},
         "bear": {"range": 0.8, "bull": 0.2}}, start="range"),
    "crash_and_rebound": Scenario(
        "crash_and_rebound", "Scripted: one year of bull market, a sharp crash, a bear leg, a base, then recovery.",
        _ALL, _MIX_TRANSITIONS,
        script=({"regime": "bull", "days": 250}, {"regime": "crash", "days": 15, "drift": -3.0, "vol": 0.8},
                {"regime": "bear", "days": 70}, {"regime": "range", "days": 80},
                {"regime": "bull", "days": 300, "drift": 0.30})),
    "melt_up": Scenario(
        "melt_up", "Scripted: a steady bull market that accelerates into a parabolic melt-up, then breaks.",
        _ALL, _MIX_TRANSITIONS,
        script=({"regime": "bull", "days": 300}, {"regime": "bull", "days": 120, "drift": 0.6, "vol": 0.22},
                {"regime": "bull", "days": 60, "drift": 1.2, "vol": 0.3},
                {"regime": "crash", "days": 12}, {"regime": "bear", "days": 90})),
    "vol_spike": Scenario(
        "vol_spike", "Scripted: calm range, a sudden volatility spike without a clear trend, then calm again.",
        _ALL, _MIX_TRANSITIONS,
        script=({"regime": "range", "days": 200, "vol": 0.10}, {"regime": "range", "days": 40, "vol": 0.65,
                 "jump_intensity": 15.0, "jump_mean": 0.0, "jump_sd": 0.04, "mr_strength": 4.0},
                {"regime": "range", "days": 120, "vol": 0.18}, {"regime": "bull", "days": 200})),
}


def custom_dir(store) -> Path:
    return store.db_dir / "presets"


def load_custom(store) -> dict[str, Scenario]:
    d = custom_dir(store) if store is not None else None
    out: dict[str, Scenario] = {}
    if d is None or not d.is_dir():
        return out
    for f in sorted(d.glob("*.yaml")):
        try:
            data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
            data.setdefault("name", f.stem)
            out[f.stem] = Scenario.from_dict(data)
        except (ValueError, TypeError, yaml.YAMLError):
            continue
    return out


def save_custom(store, scenario: Scenario) -> Path:
    from stm.workspace.store import check_id

    if scenario.name in PRESETS:
        raise ValueError(f"{scenario.name!r} is a built-in preset name")
    check_id(scenario.name, "preset name")
    d = custom_dir(store)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{scenario.name}.yaml"
    path.write_text(yaml.safe_dump(scenario_yaml(scenario), sort_keys=False), encoding="utf-8")
    return path


def scenario_yaml(scenario: Scenario) -> dict:
    data = scenario.to_dict()
    for k, v in data["process"].items():
        if isinstance(v, tuple):
            data["process"][k] = list(v)
    return data


def _load_packaged() -> dict[str, Scenario]:
    """Built-in presets calibrated from real data, shipped as YAML in stm/defaults/presets/."""
    from importlib import resources

    out = {}
    try:
        folder = resources.files("stm").joinpath("defaults", "presets")
        entries = [e for e in folder.iterdir() if e.name.endswith(".yaml")]
    except (FileNotFoundError, NotADirectoryError, OSError):
        return out
    for e in sorted(entries, key=lambda x: x.name):
        data = yaml.safe_load(e.read_text(encoding="utf-8")) or {}
        data.setdefault("name", e.name[:-5])
        out[data["name"]] = Scenario.from_dict(data)
    return out


PRESETS.update(_load_packaged())


def get(name: str, store=None) -> Scenario:
    if name in PRESETS:
        return PRESETS[name]
    custom = load_custom(store)
    if name in custom:
        return custom[name]
    names = list(PRESETS) + list(custom)
    raise ValueError(f"unknown preset {name!r}; available: {', '.join(names)}")


def available(store=None) -> list[str]:
    return list(PRESETS) + [n for n in load_custom(store) if n not in PRESETS]
