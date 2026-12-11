"""Small inline-SVG chart helpers for the self-contained HTML report.

Same visual language as the UI (docs/knowledge.md section 19): dark surface, strategy #60a5fa,
buy & hold #71717a, regimes Bull #3b82f6 / Bear #f59e0b / Range #71717a /
Crash #ef4444. Charts use a fixed viewBox and stretch to the card width.
"""

from __future__ import annotations

import math
from html import escape

import numpy as np

REGIME_COLOURS = {"bull": "#3b82f6", "range": "#71717a", "bear": "#f59e0b", "crash": "#ef4444"}
GRID = "#2a2a31"
MUTED = "#a1a1aa"
TEXT = "#ececf0"
ACCENT = "#60a5fa"
POS, NEG = "#4ade80", "#f87171"


def downsample(y: np.ndarray, max_points: int = 800) -> tuple[np.ndarray, np.ndarray]:
    """Indices + values, keeping min and max of each bucket so spikes survive."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n <= max_points:
        return np.arange(n), y
    buckets = np.array_split(np.arange(n), max_points // 2)
    idx = []
    for b in buckets:
        seg = y[b]
        if np.all(np.isnan(seg)):
            idx.append(b[0])
            continue
        lo, hi = b[np.nanargmin(seg)], b[np.nanargmax(seg)]
        idx.extend(sorted({lo, hi}))
    idx = np.array(idx)
    return idx, y[idx]


def _scale(vals: list[np.ndarray], pad: float = 0.05):
    finite = np.concatenate([v[np.isfinite(v)] for v in vals if len(v)]) if vals else np.array([])
    if len(finite) == 0:
        return 0.0, 1.0
    lo, hi = float(finite.min()), float(finite.max())
    if hi == lo:
        hi, lo = hi + 1.0, lo - 1.0
    span = hi - lo
    return lo - pad * span, hi + pad * span


def _path(x, y, n_total, w, h, lo, hi) -> str:
    parts = []
    pen = "M"
    for xi, yi in zip(x, y):
        if not math.isfinite(yi):
            pen = "M"
            continue
        px = xi / max(1, n_total - 1) * w
        py = h - (yi - lo) / (hi - lo) * h
        parts.append(f"{pen}{px:.1f} {py:.1f}")
        pen = "L"
    return " ".join(parts)


def line_chart(series: list[dict], *, w: int = 1000, h: int = 220, height_px: int = 220,
               baseline: float | None = None, label: str = "Chart", y_fmt: str = "{:,.0f}") -> str:
    """series: [{"y": array, "color": str, "width": float}] all of the same length."""
    n = max(len(s["y"]) for s in series) if series else 0
    sampled = []
    for s in series:
        idx, vals = downsample(np.asarray(s["y"], dtype=float))
        sampled.append((idx, vals, s))
    lo, hi = _scale([v for _, v, _ in sampled] + ([np.array([baseline])] if baseline is not None else []))
    out = [f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" style="width:100%;height:{height_px}px;'
           f'display:block" role="img" aria-label="{escape(label)}">']
    for frac in (0.25, 0.5, 0.75):
        y = h * frac
        out.append(f'<path d="M0 {y:.1f}H{w}" stroke="{GRID}" stroke-width="1" vector-effect="non-scaling-stroke"/>')
    if baseline is not None:
        by = h - (baseline - lo) / (hi - lo) * h
        out.append(f'<path d="M0 {by:.1f}H{w}" stroke="{MUTED}" stroke-dasharray="4 4" stroke-width="1" '
                   f'vector-effect="non-scaling-stroke"/>')
    for idx, vals, s in sampled:
        d = _path(idx, vals, n, w, h, lo, hi)
        out.append(f'<path d="{d}" fill="none" stroke="{s.get("color", ACCENT)}" stroke-width="{s.get("width", 1.5)}" '
                   f'vector-effect="non-scaling-stroke"/>')
    out.append("</svg>")
    axis = (f'<div class="axis"><span>{escape(y_fmt.format(hi))}</span>'
            f'<span>{escape(y_fmt.format(lo))}</span></div>')
    return f'<div class="chart">{axis}{"".join(out)}</div>'


def area_chart(y: np.ndarray, *, w: int = 1000, h: int = 120, height_px: int = 110, color: str = NEG,
               label: str = "Drawdown", y_fmt: str = "{:.1f} %") -> str:
    """Area from 0 down to y (for drawdowns, y <= 0)."""
    idx, vals = downsample(np.asarray(y, dtype=float))
    n = len(y)
    lo = float(np.nanmin(vals)) if len(vals) else -1.0
    lo = lo if lo < 0 else -1.0
    hi = 0.0
    pts = [f"{i / max(1, n - 1) * w:.1f} {h - (v - lo) / (hi - lo) * h:.1f}" for i, v in zip(idx, vals)
           if math.isfinite(v)]
    if not pts:
        return ""
    d = f"M0 0 L{' L'.join(pts)} L{w} 0 Z"
    svg = (f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" style="width:100%;height:{height_px}px;'
           f'display:block" role="img" aria-label="{escape(label)}"><path d="{d}" fill="{color}" fill-opacity="0.35" '
           f'stroke="{color}" stroke-width="1" vector-effect="non-scaling-stroke"/></svg>')
    axis = f'<div class="axis"><span>0</span><span>{escape(y_fmt.format(lo))}</span></div>'
    return f'<div class="chart">{axis}{svg}</div>'




def regime_strip(labels, *, w: int = 1000, opacity: float = 1.0, label: str = "Regime strip") -> str:
    from stm.analytics.chartdata import regime_strip as segments   # same bucketing as the UI

    segs = segments(labels)
    if not segs:
        return ""
    rects = []
    top = 0
    for s in segs:
        col = REGIME_COLOURS.get(s["regime"], "#3f3f46")
        x0, x1 = s["from"] * w, s["to"] * w
        rects.append(f'<rect x="{x0:.1f}" y="{top}" width="{max(x1 - x0, 0.5):.1f}" height="8" fill="{col}"/>')
    return (f'<svg viewBox="0 0 {w} {8 + top}" preserveAspectRatio="none" style="width:100%;height:{8 + top}px;display:block;'
            f'border-radius:2px;opacity:{opacity}" role="img" aria-label="{escape(label)}">{"".join(rects)}</svg>')


def bar_chart(values: list[float], labels: list[str], *, colors: list[str] | None = None, w: int = 1000,
              h: int = 160, height_px: int = 160, label: str = "Bar chart") -> str:
    n = len(values)
    if n == 0:
        return ""
    vmax = max(max(values), 0.0)
    vmin = min(min(values), 0.0)
    span = (vmax - vmin) or 1.0
    bw = w / n
    zero = h - (0 - vmin) / span * h
    bars = []
    for i, v in enumerate(values):
        top = h - (max(v, 0) - vmin) / span * h
        bottom = h - (min(v, 0) - vmin) / span * h
        col = colors[i] if colors else ACCENT
        bars.append(f'<rect x="{i * bw + bw * 0.12:.1f}" y="{top:.1f}" width="{bw * 0.76:.1f}" '
                    f'height="{max(bottom - top, 0.5):.1f}" fill="{col}"><title>{escape(labels[i])}: {v:g}</title></rect>')
    svg = (f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" style="width:100%;height:{height_px}px;'
           f'display:block" role="img" aria-label="{escape(label)}">'
           f'<path d="M0 {zero:.1f}H{w}" stroke="{GRID}" vector-effect="non-scaling-stroke"/>{"".join(bars)}</svg>')
    step = max(1, n // 10)
    ticks = "".join(f"<span>{escape(labels[i])}</span>" for i in range(0, n, step))
    return f'<div class="chart">{svg}<div class="xticks">{ticks}</div></div>'


def scatter(x: np.ndarray, y: np.ndarray, colors: list[str], *, w: int = 600, h: int = 300,
            height_px: int = 260, label: str = "Scatter", x_label: str = "", y_label: str = "") -> str:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        return '<p class="muted">No data.</p>'
    x0, x1 = _scale([x[ok], np.array([0.0])])
    y0, y1 = _scale([y[ok], np.array([0.0])])
    pts = []
    for xi, yi, c in zip(x[ok], y[ok], np.asarray(colors, dtype=object)[ok]):
        px = (xi - x0) / (x1 - x0) * w
        py = h - (yi - y0) / (y1 - y0) * h
        pts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3" fill="{c}" fill-opacity="0.7"/>')
    zx = (0 - x0) / (x1 - x0) * w
    zy = h - (0 - y0) / (y1 - y0) * h
    svg = (f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:{height_px}px;display:block" role="img" '
           f'aria-label="{escape(label)}"><path d="M{zx:.1f} 0V{h}M0 {zy:.1f}H{w}" stroke="{GRID}"/>'
           f'{"".join(pts)}</svg>')
    return (f'<div class="chart">{svg}<div class="xticks"><span>{escape(x_label)} {x0:.1f} … {x1:.1f}</span>'
            f'<span>{escape(y_label)} {y0:.1f} … {y1:.1f}</span></div></div>')


def heat_colour(v: float | None, scale: float = 5.0) -> str:
    """Background for a return cell: green / red with strength by magnitude."""
    if v is None or not math.isfinite(v):
        return "transparent"
    a = min(abs(v) / scale, 1.0) * 0.55 + 0.08
    return f"rgba(74,222,128,{a:.2f})" if v >= 0 else f"rgba(248,113,113,{a:.2f})"
