"""Background jobs: long work (generate, backtest, robustness, validate / probe) runs
in a worker thread; progress and the result are polled or streamed over SSE."""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Job:
    id: str
    kind: str
    title: str
    strategy: str = ""              # strategy label(s) the job works on: delete refuses these
    status: str = "queued"          # queued | running | done | error | cancelled
    progress: float = 0.0           # 0..1
    message: str = ""
    result: Any = None
    error: str = ""
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    log: list[str] = field(default_factory=list)
    _version: int = 0

    def to_dict(self, with_result: bool = True) -> dict:
        d = {"id": self.id, "kind": self.kind, "title": self.title, "status": self.status,
             "progress": round(self.progress, 4), "message": self.message, "error": self.error,
             "created": self.created, "started": self.started, "finished": self.finished, "log": self.log[-30:]}
        if with_result and self.status == "done":
            d["result"] = self.result
        return d


class JobContext:
    """Handed to the job function to report progress."""

    def __init__(self, job: Job, cond: threading.Condition):
        self._job = job
        self._cond = cond

    def progress(self, fraction: float | None = None, message: str | None = None) -> None:
        with self._cond:
            if fraction is not None:
                self._job.progress = max(0.0, min(1.0, float(fraction)))
            if message is not None:
                self._job.message = message
            self._job._version += 1
            self._cond.notify_all()

    def log(self, line: str) -> None:
        with self._cond:
            self._job.log.append(line)
            self._job.message = line
            self._job._version += 1
            self._cond.notify_all()

    @property
    def cancelled(self) -> bool:
        return self._job.status == "cancelled"


class JobManager:
    def __init__(self, workers: int = 2, keep: int = 200):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="stm-job")
        self._jobs: dict[str, Job] = {}
        self._cond = threading.Condition()
        self._keep = keep

    def submit(self, kind: str, title: str, fn: Callable[[JobContext], Any], strategy: str = "") -> Job:
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, title=title, strategy=strategy)
        with self._cond:
            self._jobs[job.id] = job
            self._trim()
        ctx = JobContext(job, self._cond)

        def run():
            with self._cond:
                if job.status == "cancelled":
                    return
                job.status, job.started = "running", time.time()
                job._version += 1
                self._cond.notify_all()
            try:
                result = fn(ctx)
                with self._cond:
                    if job.status != "cancelled":
                        job.result, job.status, job.progress = result, "done", 1.0
            except Exception as exc:  # report to the UI
                with self._cond:
                    job.status = "error"
                    job.error = f"{type(exc).__name__}: {exc}"
                    job.log.append(traceback.format_exc(limit=4))
            finally:
                with self._cond:
                    job.finished = time.time()
                    job._version += 1
                    self._cond.notify_all()

        self._pool.submit(run)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        with self._cond:
            jobs = list(self._jobs.values())
        return sorted(jobs, key=lambda j: -j.created)

    def cancel(self, job_id: str) -> bool:
        with self._cond:
            j = self._jobs.get(job_id)
            if j is None or j.status in ("done", "error"):
                return False
            j.status = "cancelled"
            j._version += 1
            self._cond.notify_all()
            return True

    def wait_change(self, job: Job, version: int, timeout: float = 15.0) -> int:
        """Block until the job changes (or timeout); returns the new version."""
        with self._cond:
            self._cond.wait_for(lambda: job._version != version, timeout=timeout)
            return job._version

    def _trim(self) -> None:
        if len(self._jobs) <= self._keep:
            return
        done = [j for j in sorted(self._jobs.values(), key=lambda j: j.created) if j.status in ("done", "error", "cancelled")]
        for j in done[: len(self._jobs) - self._keep]:
            self._jobs.pop(j.id, None)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
