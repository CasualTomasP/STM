"""Inputs shared by all robustness tests."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

from stm.robustness.common import Job, JobResult, run_jobs


@dataclass
class SuiteInput:
    home: str                       # app folder
    store: object                   # workspace Store (main process only)
    strategy: str
    params: dict = field(default_factory=dict)
    profile: object = None          # RiskProfile
    dev_market: dict = field(default_factory=dict)   # {"market_id": ...} or MarketSpec fields
    spec: dict = field(default_factory=dict)         # MarketSpec fields for generated test markets
    n_markets: int = 20
    seed_base: int = 1000
    workers: int | None = None
    config: dict = field(default_factory=dict)       # RunConfig fields (capital, short_selling, ...)
    mc_dd_limit: float = 15.0
    progress: Callable[[str, int, int], None] | None = None
    base: JobResult | None = None   # cached dev-market run (trades + daily)

    def job(self, **kw) -> Job:
        base = dict(home=self.home, strategy=self.strategy, params=dict(self.params),
                    profile=self.profile.to_dict() if self.profile is not None else None,
                    market=dict(self.dev_market), config=dict(self.config))
        base.update(kw)
        return Job(**base)

    def run(self, jobs: list[Job], label: str = "") -> list[JobResult]:
        cb = (lambda i, n: self.progress(label, i, n)) if self.progress else None
        return run_jobs(jobs, self.workers, cb)

    def base_run(self) -> JobResult:
        if self.base is None:
            self.base = self.run([self.job(keep=("trades", "daily"))], "base run")[0]
        return self.base

    def market_spec(self, **over) -> dict:
        d = dict(self.spec)
        d.update(over)
        return d

    def with_profile(self, profile) -> "SuiteInput":
        return replace(self, profile=profile, base=None)
