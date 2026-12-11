"""Shared file helpers: a cross-process lock, atomic writes and JSON-safe values.

The app (2 job threads + robustness worker processes) and the MCP server process
write the same files in db/, so read-modify-write must be locked and writes atomic.
"""

from __future__ import annotations

import contextlib
import math
import os
import threading
import time
from pathlib import Path

# shortcut: a lock older than this counts as left by a crashed process (holds take milliseconds);
# lock files need a local disk, not a network share. Upgrade to OS file locks if db/ moves to a share.
STALE_LOCK_SECONDS = 5.0


@contextlib.contextmanager
def locked(path: Path, timeout: float = 30.0):
    """Exclusive lock on `path` (via `<path>.lock`) across threads and processes."""
    lock = Path(str(path) + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    end = time.monotonic() + timeout
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except (FileExistsError, PermissionError):   # Windows: PermissionError while the holder deletes it
            try:   # a crashed holder leaves its lock behind; rename first so only one waiter takes it over
                if time.time() - lock.stat().st_mtime > STALE_LOCK_SECONDS:
                    stale = lock.with_name(f"{lock.name}.{os.getpid()}.{threading.get_ident()}.stale")
                    os.replace(lock, stale)
                    stale.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if time.monotonic() > end:
                raise TimeoutError(f"{path.name} is locked by another process ({lock})") from None
            time.sleep(0.02)
    try:
        os.close(fd)
        yield
    finally:
        with contextlib.suppress(OSError):
            lock.unlink()


def write_atomic(path: Path, text: str) -> None:
    """Write via a temp file + rename, so readers never see a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        for attempt in range(50):   # Windows: AV / indexers can hold the file briefly
            try:
                tmp.write_text(text, encoding="utf-8", newline="")
                break
            except PermissionError:
                if attempt == 49:
                    raise
                time.sleep(0.02)
        for attempt in range(50):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:   # Windows: a reader has the target open for a moment
                if attempt == 49:
                    raise
                time.sleep(0.02)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read_text(path: Path) -> str:
    """Read a file that write_atomic may be replacing (Windows: PermissionError for a moment)."""
    for attempt in range(50):
        try:
            return path.read_text(encoding="utf-8")
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.02)


def clean(o):
    """JSON-safe copy (NaN / inf -> None, numpy -> python, dates -> ISO strings)."""
    import numpy as np

    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [clean(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if hasattr(o, "isoformat"):
        return o.isoformat()
    return o
