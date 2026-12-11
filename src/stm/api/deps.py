"""Shared route helpers: state access and error mapping."""

from __future__ import annotations

import functools
import inspect

from fastapi import HTTPException, Request

from stm.api.state import AppState
from stm.workspace.fileio import clean  # noqa: F401  (re-exported for the routes)


def state(request: Request) -> AppState:
    return request.app.state.stm


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, LookupError):
        return HTTPException(404, str(exc).strip("'\""))
    return HTTPException(400, str(exc))


def guard(fn):
    """Map domain errors to HTTP status codes (400 bad input, 404 not found). Works for def and async def."""
    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def wrapper(*a, **kw):
            try:
                return await fn(*a, **kw)
            except HTTPException:
                raise
            except (LookupError, ValueError, TypeError) as exc:
                raise _http_error(exc) from None
    else:
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            try:
                return fn(*a, **kw)
            except HTTPException:
                raise
            except (LookupError, ValueError, TypeError) as exc:
                raise _http_error(exc) from None
    return wrapper


def job_ref(job) -> dict:
    return {"job": job.id, "status": job.status, "events": f"/api/jobs/{job.id}/events", "url": f"/api/jobs/{job.id}"}
