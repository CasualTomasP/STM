"""File-based data store: db/ (markets, runs, strategies, risk profiles, logs) and exports/."""

from __future__ import annotations

import re
from pathlib import Path

from stm.config import Config
from stm.workspace import activity, runlog

DB_SUBDIRS: tuple[str, ...] = ("markets", "runs", "strategies", "risk_profiles", "presets")
EXPORT_KINDS: tuple[str, ...] = ("market", "strategy", "runs")

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.@-]{0,127}$")


class StoreError(ValueError):
    pass


def check_id(value: str, what: str = "id") -> str:
    """Reject ids that could escape their folder (path separators, '..', empty)."""
    if not isinstance(value, str) or not _ID_RE.match(value) or ".." in value:
        raise StoreError(f"invalid {what} {value!r}: use letters, digits, _ . @ -")
    return value


class Store:
    def __init__(self, db_dir: Path, exports_dir: Path, market_data_dir: Path | None = None):
        self.db_dir = Path(db_dir)
        self.exports_dir = Path(exports_dir)
        self.market_data_dir = Path(market_data_dir) if market_data_dir else self.db_dir.parent / "market_data"

    @classmethod
    def from_config(cls, cfg: Config) -> "Store":
        return cls(cfg.db_dir, cfg.exports_dir, cfg.market_data_dir)

    # -- layout -----------------------------------------------------------
    def init(self) -> list[Path]:
        """Create all folders; return the ones that did not exist before."""
        created: list[Path] = []
        targets = [self.db_dir / d for d in DB_SUBDIRS] + [
            self.exports_dir / k for k in EXPORT_KINDS
        ]
        for path in targets:
            if not path.is_dir():
                path.mkdir(parents=True, exist_ok=True)
                created.append(path)
        return created

    def missing(self) -> list[Path]:
        targets = [self.db_dir / d for d in DB_SUBDIRS] + [
            self.exports_dir / k for k in EXPORT_KINDS
        ]
        return [p for p in targets if not p.is_dir()]

    # -- db paths ---------------------------------------------------------
    @property
    def markets_dir(self) -> Path:
        return self.db_dir / "markets"

    @property
    def runs_dir(self) -> Path:
        return self.db_dir / "runs"

    @property
    def strategies_dir(self) -> Path:
        return self.db_dir / "strategies"

    @property
    def risk_profiles_dir(self) -> Path:
        return self.db_dir / "risk_profiles"

    @property
    def run_log_path(self) -> Path:
        return self.db_dir / "run_log.csv"

    @property
    def activity_log_path(self) -> Path:
        return self.db_dir / "mcp_activity.log"

    def market_dir(self, market_id: str) -> Path:
        return self.markets_dir / check_id(market_id, "market id")

    def run_dir(self, run_id: str) -> Path:
        if not runlog.RUN_ID_RE.match(run_id or ""):
            raise StoreError(f"invalid run id {run_id!r}; expected r-0001 style")
        return self.runs_dir / run_id

    def strategy_dir(self, strategy_id: str) -> Path:
        return self.strategies_dir / check_id(strategy_id, "strategy id")

    def risk_profile_path(self, name: str) -> Path:
        return self.risk_profiles_dir / f"{check_id(name, 'risk profile name')}.yaml"

    def export_dir(self, kind: str) -> Path:
        if kind not in EXPORT_KINDS:
            raise StoreError(f"unknown export kind {kind!r}; use one of {', '.join(EXPORT_KINDS)}")
        return self.exports_dir / kind

    # -- listings ---------------------------------------------------------
    def list_markets(self) -> list[str]:
        return _list_dirs(self.markets_dir)

    def list_runs(self) -> list[str]:
        return [d for d in _list_dirs(self.runs_dir) if runlog.RUN_ID_RE.match(d)]

    def list_strategies(self) -> list[str]:
        return _list_dirs(self.strategies_dir)

    def list_risk_profiles(self) -> list[str]:
        if not self.risk_profiles_dir.is_dir():
            return []
        return sorted(p.stem for p in self.risk_profiles_dir.glob("*.yaml"))

    # -- run ids ----------------------------------------------------------
    def next_run_id(self) -> str:
        """Next free id, past both the run log and any run folders on disk."""
        n = runlog.max_run_number(self.run_log_path)
        for d in self.list_runs():
            n = max(n, int(runlog.RUN_ID_RE.match(d).group(1)))
        return runlog.format_run_id(n + 1)

    def new_run_dir(self) -> tuple[str, Path]:
        """Reserve the next run id by creating its folder (exclusive)."""
        while True:
            run_id = self.next_run_id()
            path = self.run_dir(run_id)
            try:
                path.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                continue
            return run_id, path

    # -- logs -------------------------------------------------------------
    def log_activity(self, message: str, *, source: str = "app") -> activity.Entry:
        return activity.append(self.activity_log_path, message, source=source)

    def recent_activity(self, n: int = 20) -> list[activity.Entry]:
        return activity.tail(self.activity_log_path, n)


def _list_dirs(path: Path) -> list[str]:
    if not path.is_dir():
        return []
    return sorted(p.name for p in path.iterdir() if p.is_dir())
