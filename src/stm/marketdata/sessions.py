"""Trading sessions as plain data, plus the UTC <-> local session time conversion.

Bars are stored in UTC. A market is built on naive *local session time*: exchange local time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Session:
    id: str
    tz: str
    segments: tuple[tuple[int, int], ...]       # (open, close) in minutes after local midnight
    days_per_year: int
    changes: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = ()   # (from date, segments) overrides
    shift_hours: int = 0     # market time = local time + shift (fx: 17:00 New York -> 00:00, so a session is one calendar day)

    def segments_on(self, day) -> tuple[tuple[int, int], ...]:
        day = pd.Timestamp(day).strftime("%Y-%m-%d")
        out = self.segments
        for since, segs in self.changes:
            if day >= since:
                out = segs
        return out

    def close_min(self, day) -> int:
        return self.segments_on(day)[-1][1]


_H = 60
SESSIONS: dict[str, Session] = {s.id: s for s in (
    Session("us", "America/New_York", ((9 * _H + 30, 16 * _H),), 252),
    Session("lse", "Europe/London", ((8 * _H, 16 * _H + 30),), 252),
    # fx: Sun 17:00 - Fri 17:00 New York in 5 sessions (Mon..Fri), each labelled by the day it ends at 17:00 (the rollover)
    Session("fx", "America/New_York", ((0, 24 * _H),), 260, shift_hours=7),
)}


def get(session_id: str) -> Session:
    if session_id not in SESSIONS:
        raise ValueError(f"unknown session {session_id!r}; use one of {', '.join(SESSIONS)}")
    return SESSIONS[session_id]


def to_local(ts: pd.Series, session: Session) -> pd.Series:
    """UTC timestamps -> naive local session time."""
    return ts.dt.tz_convert(session.tz).dt.tz_localize(None) + pd.Timedelta(hours=session.shift_hours)


def to_utc(local: pd.Series, session: Session) -> pd.Series:
    """Naive local session time -> UTC (ambiguous / missing local times do not occur in these sessions)."""
    local = local - pd.Timedelta(hours=session.shift_hours)
    return local.dt.tz_localize(session.tz, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")


def in_session(local: pd.Series, session: Session) -> np.ndarray:
    """True for minutes inside a trading segment of a weekday."""
    mins = (local.dt.hour * 60 + local.dt.minute).to_numpy()
    day = local.dt.normalize()
    ok = np.zeros(len(local), dtype=bool)
    periods = [("1900-01-01", session.segments), *session.changes]
    for i, (since, segs) in enumerate(periods):
        sel = (day >= pd.Timestamp(since)).to_numpy()
        if i + 1 < len(periods):
            sel = sel & (day < pd.Timestamp(periods[i + 1][0])).to_numpy()
        for a, b in segs:
            ok |= sel & (mins >= a) & (mins < b)
    return ok & (local.dt.day_of_week.to_numpy() < 5)
