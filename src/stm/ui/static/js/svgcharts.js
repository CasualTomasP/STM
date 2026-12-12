/* Hand-drawn SVG charts with the design's geometry (docs/knowledge.md section 19):
   candlesticks in a 1000 x 220 viewBox (wicks #71717a, up = filled #ececf0, down = hollow),
   equity lines in 1000 x 200 (strategy #60a5fa 2px, buy & hold #71717a 1.5px, dashed start line),
   regime strips 1000 x 8. Data is down-sampled to <= 100 candles / points. */
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const REGIME = { bull: "#3b82f6", range: "#71717a", bear: "#f59e0b", crash: "#ef4444" };
  const HIGH_VOL = "#c084fc";

  function el(name, attrs, parent) {
    const e = document.createElementNS(NS, name);
    for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  }

  function svg(w, h, heightPx, label, extraStyle) {
    return el("svg", { viewBox: `0 0 ${w} ${h}`, preserveAspectRatio: "none", role: "img", "aria-label": label,
      style: `width: 100%; height: ${typeof heightPx === "number" ? heightPx + "px" : heightPx}; display: block;${extraStyle || ""}` });
  }

  function candles(container, data, opts) {
    const o = Object.assign({ height: 230, label: "Candlestick chart of generated market" }, opts || {});
    container.innerHTML = "";
    const W = 1000, H = 220, pad = 6;
    const s = svg(W, H, o.height, o.label);
    if (!data || !data.length) { container.appendChild(s); return s; }
    let lo = Infinity, hi = -Infinity;
    data.forEach((d) => { lo = Math.min(lo, d.l); hi = Math.max(hi, d.h); });
    if (hi === lo) { hi += 1; lo -= 1; }
    const y = (v) => (pad + (hi - v) / (hi - lo) * (H - 2 * pad)).toFixed(1);
    const step = W / data.length, bw = Math.max(1, step * 0.64);
    let wicks = "", up = "", down = "";
    data.forEach((d, i) => {
      const x = (i + 0.5) * step;
      wicks += `M${x.toFixed(1)} ${y(d.h)}V${y(d.l)}`;
      const top = y(Math.max(d.o, d.c)), bot = y(Math.min(d.o, d.c));
      const hgt = Math.max(1, bot - top).toFixed(1);
      const rect = `M${(x - bw / 2).toFixed(1)} ${top}h${bw.toFixed(1)}v${hgt}h-${bw.toFixed(1)}z`;
      if (d.c >= d.o) up += rect; else down += rect;
    });
    el("path", { d: wicks, stroke: "#71717a", "stroke-width": 1, "vector-effect": "non-scaling-stroke", fill: "none" }, s);
    el("path", { d: up, fill: "#ececf0" }, s);
    el("path", { d: down, fill: "#0f0f12", stroke: "#ececf0", "stroke-width": 1, "vector-effect": "non-scaling-stroke" }, s);
    container.appendChild(s);
    return s;
  }

  const MA_COLOURS = { ma_fast: "#60a5fa", ma_slow: "#f472b6" };

  function candlesZoom(container, win, opts) {
    /* win: {candles: [{a, b, o, h, l, c, ma_fast, ma_slow}], start, end} from /api/markets/{id}/chart.
       x is the bar position inside [start, end), so the regime strip below lines up at every zoom level. */
    const o = Object.assign({ height: "100%", ma: true, label: "Candlestick chart of generated market" }, opts || {});
    container.innerHTML = "";
    const W = 1000, H = 220, pad = 8;
    const s = svg(W, H, o.height, o.label);
    const data = (win && win.candles) || [];
    if (!data.length) { container.appendChild(s); return null; }
    const span = Math.max(1, win.end - win.start);
    const X = (bar) => (bar - win.start) / span * W;
    let lo = Infinity, hi = -Infinity;
    data.forEach((d) => {
      lo = Math.min(lo, d.l); hi = Math.max(hi, d.h);
      if (o.ma) ["ma_fast", "ma_slow"].forEach((k) => { if (d[k] !== null && d[k] !== undefined) { lo = Math.min(lo, d[k]); hi = Math.max(hi, d[k]); } });
    });
    if (hi === lo) { hi += 1; lo -= 1; }
    const y = (v) => (pad + (hi - v) / (hi - lo) * (H - 2 * pad)).toFixed(1);
    let wicks = "", up = "", down = "";
    data.forEach((d) => {
      const x = X((d.a + d.b) / 2), bw = Math.max(1, (d.b - d.a) / span * W * 0.64);
      wicks += `M${x.toFixed(1)} ${y(d.h)}V${y(d.l)}`;
      const top = y(Math.max(d.o, d.c)), bot = y(Math.min(d.o, d.c));
      const hgt = Math.max(1, bot - top).toFixed(1);
      const rect = `M${(x - bw / 2).toFixed(1)} ${top}h${bw.toFixed(1)}v${hgt}h-${bw.toFixed(1)}z`;
      if (d.c >= d.o) up += rect; else down += rect;
    });
    el("path", { d: wicks, stroke: "#71717a", "stroke-width": 1, "vector-effect": "non-scaling-stroke", fill: "none" }, s);
    el("path", { d: up, fill: "#ececf0" }, s);
    el("path", { d: down, fill: "#0f0f12", stroke: "#ececf0", "stroke-width": 1, "vector-effect": "non-scaling-stroke" }, s);
    if (o.ma) {
      ["ma_slow", "ma_fast"].forEach((k) => {
        let d = "";
        data.forEach((c) => { if (c[k] !== null && c[k] !== undefined) d += (d ? " L" : "M") + X((c.a + c.b) / 2).toFixed(1) + " " + y(c[k]); });
        if (d) el("path", { d, fill: "none", stroke: MA_COLOURS[k], "stroke-width": 1.25, "vector-effect": "non-scaling-stroke", opacity: 0.9 }, s);
      });
    }
    container.appendChild(s);
    return { X, span, start: win.start, end: win.end, candles: data };
  }

  function lines(container, series, opts) {
    /* series: [{values: [...], color, width}] ; opts.baseline = start value (dashed line) */
    const o = Object.assign({ height: "100%", label: "Equity curve versus buy and hold" }, opts || {});
    container.innerHTML = "";
    const W = 1000, H = 200, pad = 6;
    const s = svg(W, H, o.height, o.label);
    let lo = Infinity, hi = -Infinity;
    series.forEach((sr) => (sr.values || []).forEach((v) => { if (v !== null && Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }));
    if (o.baseline !== undefined) { lo = Math.min(lo, o.baseline); hi = Math.max(hi, o.baseline); }
    if (!Number.isFinite(lo)) { container.appendChild(s); return s; }
    if (hi === lo) { hi += 1; lo -= 1; }
    const y = (v) => (pad + (hi - v) / (hi - lo) * (H - 2 * pad)).toFixed(1);
    if (o.baseline !== undefined) {
      el("path", { d: `M0 ${y(o.baseline)}H${W}`, stroke: "#2a2a31", "stroke-dasharray": "4 4", "vector-effect": "non-scaling-stroke" }, s);
    }
    series.forEach((sr) => {
      const v = sr.values || [];
      if (!v.length) return;
      const dx = v.length > 1 ? W / (v.length - 1) : 0;
      let d = "";
      v.forEach((val, i) => { if (val !== null && Number.isFinite(val)) d += (d ? " L" : "M") + (i * dx).toFixed(1) + " " + y(val); });
      el("path", { d, fill: "none", stroke: sr.color || "#60a5fa", "stroke-width": sr.width || 2, "vector-effect": "non-scaling-stroke" }, s);
    });
    container.appendChild(s);
    return s;
  }

  function priceMarkers(container, series, markers, opts) {
    /* series: {t: [iso...], c: [...]}; markers: [{kind: "bar"|"fine", type: "entry"|"exit", t, price}].
       Bar-level entries are hollow circles, fine-tuned entries filled triangles, fine-tuned exits squares (shape + colour). */
    const o = Object.assign({ height: 200, label: "Price with bar-level and fine-tuned trades" }, opts || {});
    container.innerHTML = "";
    const W = 1000, H = 200, pad = 10;
    const s = svg(W, H, o.height, o.label);
    const c = (series && series.c) || [];
    if (!c.length) { container.appendChild(s); return s; }
    let lo = Math.min(...c), hi = Math.max(...c);
    (markers || []).forEach((m) => { lo = Math.min(lo, m.price); hi = Math.max(hi, m.price); });
    if (hi === lo) { hi += 1; lo -= 1; }
    const y = (v) => pad + (hi - v) / (hi - lo) * (H - 2 * pad);
    const n = Math.max(c.length - 1, 1);
    const xi = (t) => { let a = 0, b = series.t.length; while (a < b) { const m = (a + b) >> 1; if (series.t[m] < t) a = m + 1; else b = m; } return pad + (W - 2 * pad) * Math.min(a, n) / n; };
    el("path", { d: c.map((v, i) => (i ? "L" : "M") + (pad + (W - 2 * pad) * i / n).toFixed(1) + " " + y(v).toFixed(1)).join(" "),
      fill: "none", stroke: "#71717a", "stroke-width": 1.5, "vector-effect": "non-scaling-stroke" }, s);
    (markers || []).forEach((m) => {
      const cx = xi(m.t), cy = y(m.price);
      if (m.kind === "bar") el("circle", { cx, cy, r: 5, fill: "none", stroke: "#a1a1aa", "stroke-width": 1.5 }, s);
      else if (m.type === "entry") el("polygon", { points: `${cx},${cy - 6} ${cx - 5},${cy + 4} ${cx + 5},${cy + 4}`, fill: "#60a5fa" }, s);
      else el("rect", { x: cx - 4, y: cy - 4, width: 8, height: 8, fill: "#ececf0" }, s);
    });
    container.appendChild(s);
    return s;
  }

  function regimeStrip(container, segments, opts) {
    /* segments: [{from: 0..1, to: 0..1, regime}]; opts.highVol: [{from, to}] drawn as a thin band on top */
    const o = Object.assign({ opacity: 1, label: "Regime strip" }, opts || {});
    container.innerHTML = "";
    const band = Array.isArray(o.highVol);
    const top = band ? 4 : 0;
    const s = svg(1000, 8 + top, 8 + top, o.label, ` border-radius: 2px;${o.opacity < 1 ? " opacity: " + o.opacity + ";" : ""}`);
    if (band) {
      o.highVol.forEach((g) => {
        el("rect", { x: (g.from * 1000).toFixed(1), y: 0, width: Math.max(1, (g.to - g.from) * 1000).toFixed(1), height: 3,
          fill: HIGH_VOL }, s);
      });
    }
    (segments || []).forEach((g) => {
      el("rect", { x: (g.from * 1000).toFixed(1), y: top, width: Math.max(0.5, (g.to - g.from) * 1000).toFixed(1), height: 8,
        fill: REGIME[g.regime] || "#3f3f46" }, s);
    });
    container.appendChild(s);
    return s;
  }

  window.SVGCharts = { candles, candlesZoom, lines, priceMarkers, regimeStrip, REGIME, HIGH_VOL, MA_COLOURS };
})();
