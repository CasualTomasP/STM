"""Random building blocks: unit-variance innovations and Brownian bridges."""

from __future__ import annotations

import numpy as np


def innovations(rng: np.random.Generator, size, dof: float | None) -> np.ndarray:
    """Zero-mean, unit-variance shocks: Student-t (dof > 2) or normal (dof None)."""
    if dof is None:
        return rng.standard_normal(size)
    if dof <= 2:
        raise ValueError("Student-t dof must be > 2 for finite variance")
    return rng.standard_t(dof, size) * np.sqrt((dof - 2.0) / dof)


def brownian_bridge(
    rng: np.random.Generator, end: np.ndarray, sigma: np.ndarray, steps: int
) -> np.ndarray:
    """Paths from 0 to `end` (one per row) in `steps` steps.

    sigma is the standard deviation of the free Brownian motion over the whole
    bar (per row). Returns shape (len(end), steps); the last column equals end.
    """
    end = np.asarray(end, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    n = end.shape[0]
    if steps < 1:
        raise ValueError("steps must be >= 1")
    z = rng.standard_normal((n, steps))
    w = np.cumsum(z, axis=1) * (sigma / np.sqrt(steps))[:, None]
    frac = np.arange(1, steps + 1, dtype=float) / steps
    bridge = w - frac[None, :] * w[:, -1:] + frac[None, :] * end[:, None]
    bridge[:, -1] = end
    return bridge
