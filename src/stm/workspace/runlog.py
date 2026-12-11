"""Run log (db/run_log.csv): one row per run, read by the Runs screen."""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path

from stm.workspace.fileio import locked, write_atomic

COLUMNS: tuple[str, ...] = (
    "run_id",
    "date",
    "strategy",
    "market",
    "period",
    "net_profit",
    "cagr",
    "max_dd",
    "sharpe",
    "trades",
    "win_rate",
    "verdict",
    "export_status",
    "notes",
    "used_ticks",   # "true" when the run replayed trades; absent/"" in old logs
)

RUN_ID_RE = re.compile(r"^r-(\d{4,})$")


class RunLogError(ValueError):
    pass


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def _write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=COLUMNS, extrasaction="raise")
    writer.writeheader()
    for row in rows:
        writer.writerow({c: row.get(c, "") for c in COLUMNS})
    write_atomic(path, buf.getvalue())


def append_row(path: Path, row: dict[str, object]) -> None:
    unknown = set(row) - set(COLUMNS)
    if unknown:
        raise RunLogError(f"unknown run-log column(s): {', '.join(sorted(unknown))}")
    run_id = str(row.get("run_id", ""))
    if not RUN_ID_RE.match(run_id):
        raise RunLogError(f"invalid run id {run_id!r}; expected r-0001 style")
    with locked(path):   # the app and the MCP process both write the log
        rows = read_rows(path)
        if any(r["run_id"] == run_id for r in rows):
            raise RunLogError(f"run {run_id} already in run log")
        rows.append({c: "" if row.get(c) is None else str(row.get(c, "")) for c in COLUMNS})
        _write_rows(path, rows)


def update_row(path: Path, run_id: str, /, **fields: object) -> None:
    unknown = (set(fields) - set(COLUMNS)) | ({"run_id"} & set(fields))
    if unknown:
        raise RunLogError(f"cannot update column(s): {', '.join(sorted(unknown))}")
    with locked(path):
        rows = read_rows(path)
        for row in rows:
            if row["run_id"] == run_id:
                row.update({k: "" if v is None else str(v) for k, v in fields.items()})
                _write_rows(path, rows)
                return
    raise RunLogError(f"run {run_id} not in run log")


def max_run_number(path: Path) -> int:
    best = 0
    for row in read_rows(path):
        m = RUN_ID_RE.match(row.get("run_id", ""))
        if m:
            best = max(best, int(m.group(1)))
    return best


def format_run_id(n: int) -> str:
    return f"r-{n:04d}"
