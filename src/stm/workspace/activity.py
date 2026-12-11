"""MCP activity log (db/mcp_activity.log), shown under "Recent activity".

One line per entry: ISO-8601 local timestamp, TAB, source, TAB, message.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class Entry:
    time: datetime
    source: str
    message: str

    def short(self) -> str:
        return f"{self.time:%H:%M} {self.message}"


def _clean(text: str) -> str:
    return " ".join(str(text).split())


def append(path: Path, message: str, *, source: str = "app", when: datetime | None = None) -> Entry:
    entry = Entry((when or datetime.now()).replace(microsecond=0), _clean(source), _clean(message))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(f"{entry.time.isoformat()}\t{entry.source}\t{entry.message}\n")
    return entry


def tail(path: Path, n: int = 20) -> list[Entry]:
    """Last n entries, newest first. Malformed lines are skipped."""
    if not path.is_file():
        return []
    out: list[Entry] = []
    for line in reversed(path.read_text(encoding="utf-8").splitlines()):
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        try:
            when = datetime.fromisoformat(parts[0])
        except ValueError:
            continue
        out.append(Entry(when, parts[1], parts[2]))
        if len(out) >= n:
            break
    return out
