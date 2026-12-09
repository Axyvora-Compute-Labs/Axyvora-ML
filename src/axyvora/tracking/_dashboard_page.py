"""The single HTML page served by :mod:`axyvora.tracking.dashboard` (no external assets)."""

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Axyvora dashboard</title>
<style>
.viz-root {
  color-scheme: light;
  --page: #f9f9f9; --surface-1: #ffffff; --text-primary: #191919; --text-secondary: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11,11,11,0.10);
  --series-1: #257de0; --series-2: #f47230; --series-3: #00b894; --series-4: #f2a600;
  --series-5: #ee7fac; --series-6: #008a17; --series-7: #6a4ce2; --series-8: #ec4647;
  --seq-0: #ffffff; --seq-1: #cce3fd; --seq-2: #9dc8f7; --seq-3: #6aabf1; --seq-4: #338ced;
  --seq-5: #2370cd; --seq-6: #1757ac; --seq-7: #0e3d7e;
  --good: #0aac23; --critical: #dc3c3d;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --page: #0b0b0b; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c;
    --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
    --series-1: #338ced; --series-2: #e76624; --series-3: #00a888; --series-4: #d28e05;
    --series-5: #e24d8b; --series-6: #0aac23; --series-7: #9887ef; --series-8: #eb6263;
    --seq-0: #191919; --seq-1: #0e3d7e; --seq-2: #0f4a96; --seq-3: #1757ac; --seq-4: #2370cd;
    --seq-5: #338ced; --seq-6: #6aabf1; --seq-7: #b6d5f8;
  }
}
:root[data-theme="dark"] .viz-root {
  color-scheme: dark;
  --page: #0b0b0b; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c;
  --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
  --series-1: #338ced; --series-2: #e76624; --series-3: #00a888; --series-4: #d28e05;
  --series-5: #e24d8b; --series-6: #0aac23; --series-7: #9887ef; --series-8: #eb6263;
  --seq-0: #191919; --seq-1: #0e3d7e; --seq-2: #0f4a96; --seq-3: #1757ac; --seq-4: #2370cd;
  --seq-5: #338ced; --seq-6: #6aabf1; --seq-7: #b6d5f8;
}
* { box-sizing: border-box; }
body { margin: 0; }
.viz-root { min-height: 100vh; background: var(--page); color: var(--text-primary);
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; padding: 20px 24px 40px; }
h1 { font-size: 18px; font-weight: 600; margin: 0 0 2px; }
h2 { font-size: 15px; font-weight: 600; margin: 28px 0 10px; }
.sub { color: var(--text-secondary); margin: 0 0 16px; }
.filters { display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center; margin: 0 0 16px; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.chip { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px;
  background: var(--surface-1); box-shadow: 0 0 0 1px var(--border); cursor: pointer; user-select: none; }
.chip input { margin: 0; }
.chip[aria-disabled="true"] { opacity: .45; cursor: not-allowed; }
.key { display: inline-block; width: 14px; height: 2px; border-radius: 1px; }
.control { display: inline-flex; align-items: center; gap: 6px; color: var(--text-secondary); }
.control input[type=text] { width: 160px; }
input[type=text], select { font: inherit; color: var(--text-primary); background: var(--surface-1);
  border: 1px solid var(--border); border-radius: 6px; padding: 3px 8px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 12px; margin-bottom: 8px; }
.tile { background: var(--surface-1); border-radius: 10px; box-shadow: 0 0 0 1px var(--border); padding: 12px 14px; }
.tile .label { color: var(--text-secondary); font-size: 13px; }
.tile .value { font-size: 22px; font-weight: 600; margin-top: 2px; }
.tile .note { color: var(--text-secondary); font-size: 12px; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); gap: 12px; }
.card { background: var(--surface-1); border-radius: 10px; box-shadow: 0 0 0 1px var(--border); padding: 12px 12px 6px;
  transition: opacity .2s; }
.card.stale { opacity: .6; }
.card h3 { font-size: 13px; font-weight: 600; margin: 0 4px 4px; overflow-wrap: anywhere; }
.card svg { display: block; width: 100%; height: 220px; outline: none; }
.card svg:focus-visible { box-shadow: 0 0 0 2px var(--series-1); border-radius: 4px; }
.tick { fill: var(--text-secondary); font-size: 11px; font-variant-numeric: tabular-nums; }
.gridline { stroke: var(--grid); stroke-width: 1; shape-rendering: crispEdges; }
.axis { stroke: var(--axis); stroke-width: 1; shape-rendering: crispEdges; }
.crosshair { stroke: var(--text-secondary); stroke-width: 1; shape-rendering: crispEdges; }
.empty { color: var(--text-secondary); padding: 16px 4px; }
#tooltip { position: fixed; pointer-events: none; z-index: 10; background: var(--surface-1); color: var(--text-primary);
  box-shadow: 0 0 0 1px var(--border), 0 4px 16px rgba(0,0,0,.12); border-radius: 8px; padding: 8px 10px;
  font-size: 12px; min-width: 140px; display: none; }
#tooltip .head { color: var(--text-secondary); margin-bottom: 4px; }
#tooltip .row { display: flex; align-items: center; gap: 8px; white-space: nowrap; }
#tooltip .row span.name { color: var(--text-secondary); }
table { border-collapse: collapse; width: 100%; background: var(--surface-1); border-radius: 10px;
  box-shadow: 0 0 0 1px var(--border); overflow: hidden; }
th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--grid); vertical-align: top; }
th { color: var(--text-secondary); font-weight: 500; font-size: 13px; }
td.num { font-variant-numeric: tabular-nums; text-align: right; }
td.params { color: var(--text-secondary); font-size: 12px; }
tr:last-child td { border-bottom: none; }
.scale { display: flex; align-items: center; gap: 6px; color: var(--text-secondary); font-size: 12px; margin: 0 0 8px; }
.scale .ramp { display: inline-flex; height: 8px; border-radius: 4px; overflow: hidden; }
.scale .ramp i { width: 18px; height: 8px; display: block; }
.status { display: inline-flex; align-items: center; gap: 5px; }
.status i { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
</style>
</head>
<body>
<div class="viz-root">
  <h1>Training dashboard</h1>
  <p class="sub" id="root-label">Loading runs&#x2026;</p>

  <div class="filters" role="group" aria-label="Filters">
    <div class="chips" id="run-chips" aria-label="Runs"></div>
    <label class="control">Metrics <input type="text" id="metric-filter" placeholder="filter by name"></label>
    <label class="control">Smoothing <input type="range" id="smoothing" min="0" max="0.95" step="0.05" value="0">
      <span id="smoothing-value">0</span></label>
  </div>

  <div class="tiles" id="tiles"></div>

  <h2>Metrics</h2>
  <div class="grid" id="charts"></div>

  <h2>Histograms</h2>
  <div class="scale" id="hist-scale"></div>
  <div class="grid" id="histograms"></div>

  <h2>Runs</h2>
  <div id="table"></div>
  <div id="tooltip" role="status" aria-live="polite"></div>
</div>
<script>
"use strict";
const SLOTS = 8;
const state = {
  runs: [],                 // summaries from /api/runs
  selected: new Map(),      // run id -> colour slot 1..8; a run keeps its slot while it stays selected
  metrics: new Map(),       // run id -> {offset, series: Map(key -> {steps: [], values: []})}
  hist: new Map(),          // "run|key" -> {offset, records: [{step, edges, counts}]}
  filter: "", smoothing: 0, system: null, loaded: false,
  hover: null,              // {card, step | x, y}: the chart under the pointer or keyboard, kept across redraws
};
const $ = (id) => document.getElementById(id);
const el = (tag, attrs, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") n.className = v; else n.setAttribute(k, v);
  }
  for (const k of kids) n.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return n;
};
const SVGNS = "http://www.w3.org/2000/svg";
const sv = (tag, attrs) => {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, v);
  return n;
};
const textNode = (x, y, text, cls, anchor) => {
  const t = sv("text", {x, y, class: cls, "text-anchor": anchor || "start"});
  t.textContent = text;
  return t;
};
const color = (slot) => `var(--series-${slot})`;
// the server sends NaN / +/-Infinity as strings (JSON has no such numbers)
const num = (v) => (typeof v === "number" ? v : v === null || v === undefined ? NaN : Number(v));
const fmt = (v, digits = 4) => {
  if (Number.isNaN(v)) return "NaN";
  if (v === Infinity) return "\u221e";
  if (v === -Infinity) return "\u2212\u221e";
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1e6 || a < 1e-3)) return v.toExponential(2);
  return Number(v.toPrecision(digits)).toLocaleString(undefined, {maximumFractionDigits: 6});
};
const compact = new Intl.NumberFormat(undefined, {notation: "compact", maximumFractionDigits: 1});
const tickFmt = (v) => {
  const a = Math.abs(v);
  if (a >= 10000) return compact.format(v);
  if (a !== 0 && a < 1e-3) return v.toExponential(0);
  return Number(v.toPrecision(3)).toLocaleString();
};
const bytes = (b) => (b == null ? "\u2013"
  : b >= 2 ** 30 ? (b / 2 ** 30).toFixed(1) + " GiB" : (b / 2 ** 20).toFixed(0) + " MiB");

async function getJSON(url) {
  const r = await fetch(url, {cache: "no-store"});
  if (!r.ok) throw new Error(`${url} answered ${r.status}`);
  return r.json();
}

// ---------------------------------------------------------------- runs and selection
function freeSlot() {
  const used = new Set(state.selected.values());
  for (let s = 1; s <= SLOTS; s++) if (!used.has(s)) return s;
  return null;
}
function renderChips() {
  const box = $("run-chips");
  box.replaceChildren();
  const full = state.selected.size >= SLOTS;
  for (const run of state.runs) {
    const on = state.selected.has(run.id);
    const input = el("input", {type: "checkbox"});
    input.checked = on;
    input.disabled = !on && full;
    input.addEventListener("change", () => {
      if (input.checked) { const s = freeSlot(); if (s) state.selected.set(run.id, s); }
      else state.selected.delete(run.id);
      renderChips(); renderAll(); tick();
    });
    const swatch = on ? color(state.selected.get(run.id)) : "var(--axis)";
    const key = el("span", {class: "key", style: `background:${swatch}`});
    box.append(el("label", {class: "chip", title: run.id, "aria-disabled": String(!on && full)}, input, key,
                  run.name || run.id));
  }
  if (full) box.append(el("span", {class: "control"}, "8 runs at most: clear one to add another"));
}

async function refreshRuns() {
  const data = await getJSON("/api/runs");
  $("root-label").textContent = `${data.runs.length} run${data.runs.length === 1 ? "" : "s"} in ${data.root}` +
    " \u00b7 updates every 2 s";
  const known = new Set(state.runs.map((r) => r.id));
  const fresh = data.runs.filter((r) => !known.has(r.id))
    .sort((a, b) => String(b.start_time).localeCompare(String(a.start_time)));
  state.runs = data.runs;
  for (const id of [...state.selected.keys()]) if (!data.runs.some((r) => r.id === id)) state.selected.delete(id);
  // the newest runs are shown when they appear (four on the first load) while colour slots are free
  for (const r of fresh.slice(0, state.loaded ? SLOTS : 4)) {
    const s = freeSlot();
    if (s) state.selected.set(r.id, s);
  }
  state.loaded = true;
  renderChips();
}

async function pages(url, sink) {  // follow `more` until the file is read to its end
  for (let i = 0; i < 64; i++) {
    const data = await getJSON(url(sink.offset));
    sink.take(data);
    sink.offset = data.offset;
    if (!data.more) return;
  }
}

async function refreshMetrics() {
  await Promise.all([...state.selected.keys()].map((id) => {
    let m = state.metrics.get(id);
    if (!m) { m = {offset: 0, series: new Map()}; state.metrics.set(id, m); }
    m.take = (data) => {
      if (data.reset) m.series = new Map();
      for (const [key, step, value] of data.records) {
        let s = m.series.get(key);
        if (!s) { s = {steps: [], values: []}; m.series.set(key, s); }
        s.steps.push(step === null ? s.steps.length : step);
        s.values.push(num(value));
      }
    };
    return pages((o) => `/api/metrics?run=${encodeURIComponent(id)}&offset=${o}`, m);
  }));
}

function histRun() {
  for (const id of state.selected.keys()) {
    const r = state.runs.find((x) => x.id === id);
    if (r && r.histograms && r.histograms.length) return r;
  }
  return null;
}
function histKeys(run) {
  return run.histograms.filter((k) => !state.filter || k.toLowerCase().includes(state.filter)).slice(0, 12);
}
async function refreshHistograms() {
  const run = histRun();
  if (!run) return;
  await Promise.all(histKeys(run).map((key) => {
    let h = state.hist.get(run.id + "|" + key);
    if (!h) { h = {offset: 0, records: []}; state.hist.set(run.id + "|" + key, h); }
    h.take = (data) => {
      if (data.reset) h.records = [];
      for (const r of data.records) h.records.push(r);
    };
    const base = `/api/histograms?run=${encodeURIComponent(run.id)}&key=${encodeURIComponent(key)}`;
    return pages((o) => `${base}&offset=${o}`, h);
  }));
}

async function refreshSystem() {
  try { state.system = await getJSON("/api/system"); } catch (e) { state.system = null; }
}

// ---------------------------------------------------------------- tiles
function renderTiles() {
  const box = $("tiles");
  box.replaceChildren();
  const tile = (label, value, note) => box.append(el("div", {class: "tile"}, el("div", {class: "label"}, label),
    el("div", {class: "value"}, value), note ? el("div", {class: "note"}, note) : ""));
  const running = state.runs.filter((r) => r.status === "RUNNING").length;
  tile("Runs", String(state.runs.length), `${running} running`);
  let latest = null;
  for (const id of state.selected.keys()) {
    for (const s of state.metrics.get(id)?.series.values() || []) {
      if (s.steps.length) latest = Math.max(latest ?? -Infinity, s.steps[s.steps.length - 1]);
    }
  }
  tile("Latest step", latest === null ? "\u2013" : latest.toLocaleString(), "across selected runs");
  const sys = state.system;
  if (!sys) return;
  tile("CPU load", sys.load ? num(sys.load[0]).toFixed(2) : "\u2013", `1-minute average \u00b7 ${sys.cpus} cores`);
  tile("Memory", bytes(sys.memory_used ?? sys.memory_total),
       sys.memory_used != null ? `used of ${bytes(sys.memory_total)}` : "installed (pip install psutil for usage)");
  if (sys.gpus && sys.gpus.length) {
    for (const g of sys.gpus) {
      tile(`GPU ${g.index}`, `${g.gpu_percent}%`,
           `${g.name} \u00b7 ${bytes(g.memory_used)} of ${bytes(g.memory_total)}`);
    }
  } else {
    tile("GPU", "\u2013", "no NVIDIA GPU visible to NVML");
  }
}

// ---------------------------------------------------------------- tooltip
const tooltip = $("tooltip");
function showTooltip(x, y, head, rows) {
  tooltip.replaceChildren(el("div", {class: "head"}, head));
  for (const r of rows) {
    tooltip.append(el("div", {class: "row"}, el("span", {class: "key", style: `background:${r.color}`}),
                      el("strong", {}, r.value), el("span", {class: "name"}, r.name)));
  }
  tooltip.style.display = "block";
  const w = tooltip.offsetWidth, h = tooltip.offsetHeight;
  tooltip.style.left = (x + 14 + w > window.innerWidth - 8 ? x - 14 - w : x + 14) + "px";
  tooltip.style.top = Math.max(8, Math.min(window.innerHeight - h - 8, y - h / 2)) + "px";
}
function hideTooltip() { tooltip.style.display = "none"; }

// ---------------------------------------------------------------- line charts
function smooth(values, w) {  // exponential moving average, debiased like TensorBoard's
  if (!w) return values;
  const out = new Array(values.length);
  let acc = 0, n = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (!Number.isFinite(v)) { out[i] = v; continue; }
    acc = acc * w + (1 - w) * v;
    n += 1;
    out[i] = acc / (1 - Math.pow(w, n));
  }
  return out;
}

function niceTicks(lo, hi, count, integer) {
  if (!(hi > lo)) { const d = Math.abs(lo) || 1; lo -= d / 2; hi += d / 2; }
  const raw = (hi - lo) / Math.max(1, count), mag = Math.pow(10, Math.floor(Math.log10(raw)));
  let step = [1, 2, 2.5, 5, 10].map((f) => f * mag).find((s) => s >= raw);
  if (integer) step = Math.max(1, Math.round(step));
  const start = Math.floor(lo / step + 1e-9) * step, ticks = [];
  for (let i = 0; i < 100; i++) {  // up to the first tick at or above hi: no value is drawn past the axis
    const t = Number((start + i * step).toPrecision(12));
    ticks.push(t);
    if (t >= hi - step * 1e-9) break;
  }
  return {ticks, lo: ticks[0], hi: ticks[ticks.length - 1]};
}

function pathD(steps, vals, X, Y) {
  let d = "", pen = false;
  const emit = (i) => { d += (pen ? "L" : "M") + X(steps[i]).toFixed(1) + "," + Y(vals[i]).toFixed(1); pen = true; };
  if (steps.length <= 2000) {
    for (let i = 0; i < steps.length; i++) { if (Number.isFinite(vals[i])) emit(i); else pen = false; }
    return d;
  }
  // long series: each pixel column keeps its lowest and highest point (in step order), so spikes survive
  let col = NaN, lo = -1, hi = -1;
  const flush = () => {
    if (lo < 0) return;
    if (lo === hi) emit(lo); else if (lo < hi) { emit(lo); emit(hi); } else { emit(hi); emit(lo); }
    lo = hi = -1;
  };
  for (let i = 0; i < steps.length; i++) {
    const v = vals[i];
    if (!Number.isFinite(v)) { flush(); pen = false; continue; }
    const c = Math.round(X(steps[i]));
    if (c !== col) { flush(); col = c; }
    if (lo < 0 || v < vals[lo]) lo = i;
    if (hi < 0 || v > vals[hi]) hi = i;
  }
  flush();
  return d;
}

function frame(card, focusable) {
  // the svg, its hit layer and the crosshair persist across redraws: a pointer over a chart keeps its target
  if (!card._frame) {
    const svg = sv("svg", focusable ? {tabindex: "0", role: "img"} : {role: "img"});
    const f = {svg, plot: sv("g", {}), cross: sv("line", {class: "crosshair", visibility: "hidden"}), dots: sv("g", {}),
               overlay: sv("rect", {fill: "transparent"})};
    svg.append(f.plot, f.cross, f.dots, f.overlay);
    card.append(svg);
    card._frame = f;
  }
  return card._frame;
}

function lineChart(card, key, series) {
  const f = frame(card, true), {svg, plot, cross, dots, overlay} = f;
  svg.setAttribute("aria-label",
    `${key}: ${series.length} run${series.length === 1 ? "" : "s"} over steps. Arrow keys move along the steps.`);
  plot.replaceChildren();
  dots.replaceChildren();
  cross.setAttribute("visibility", "hidden");
  const W = svg.clientWidth || 380, H = 220, m = {l: 52, r: 14, t: 10, b: 26};
  const pw = W - m.l - m.r, ph = H - m.t - m.b;
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  for (const s of series) {
    s.shown = smooth(s.values, state.smoothing);
    for (let i = 0; i < s.steps.length; i++) {
      const x = s.steps[i], v = s.values[i];  // smoothing stays inside the raw range, so the raw values set the axis
      if (x < xmin) xmin = x;
      if (x > xmax) xmax = x;
      if (Number.isFinite(v)) { if (v < ymin) ymin = v; if (v > ymax) ymax = v; }
    }
  }
  if (!Number.isFinite(ymin)) {
    plot.append(textNode(m.l, H / 2, "no finite values to plot", "tick"));
    overlay.onpointermove = overlay.onpointerleave = svg.onkeydown = svg.onfocus = svg.onblur = null;
    return;
  }
  const yt = niceTicks(ymin, ymax, 4, false);
  const X = xmax > xmin ? (v) => m.l + (v - xmin) / (xmax - xmin) * pw : () => m.l + pw / 2;
  const Y = (v) => m.t + ph - (v - yt.lo) / (yt.hi - yt.lo) * ph;
  for (const t of yt.ticks) {
    plot.append(sv("line", {class: "gridline", x1: m.l, x2: m.l + pw, y1: Y(t), y2: Y(t)}));
    plot.append(textNode(m.l - 6, Y(t) + 4, tickFmt(t), "tick", "end"));
  }
  plot.append(sv("line", {class: "axis", x1: m.l, x2: m.l + pw, y1: m.t + ph, y2: m.t + ph}));
  const xticks = xmax > xmin ? niceTicks(xmin, xmax, Math.max(2, Math.floor(pw / 90)), true).ticks
    .filter((t) => t >= xmin && t <= xmax) : [xmin];
  for (const t of xticks) plot.append(textNode(X(t), H - 8, tickFmt(t), "tick", "middle"));
  for (const s of series) {
    if (state.smoothing > 0) {  // the raw values stay visible, faint, behind the smoothed line
      plot.append(sv("path", {d: pathD(s.steps, s.values, X, Y), fill: "none", stroke: color(s.slot), "stroke-width": 1,
                              "stroke-opacity": 0.25, "stroke-linejoin": "round", "stroke-linecap": "round"}));
    }
    plot.append(sv("path", {d: pathD(s.steps, s.shown, X, Y), fill: "none", stroke: color(s.slot), "stroke-width": 2,
                            "stroke-linejoin": "round", "stroke-linecap": "round"}));
    for (let i = s.steps.length - 1; i >= 0; i--) {  // end dot, ringed in the surface colour
      if (Number.isFinite(s.shown[i])) {
        plot.append(sv("circle", {cx: X(s.steps[i]), cy: Y(s.shown[i]), r: 4, fill: color(s.slot),
                                  stroke: "var(--surface-1)", "stroke-width": 2}));
        break;
      }
    }
  }
  // hover and keyboard: a crosshair on the nearest logged step, with every run's value there
  const steps = [...new Set(series.flatMap((s) => s.steps))].sort((a, b) => a - b);
  cross.setAttribute("y1", m.t); cross.setAttribute("y2", m.t + ph);
  for (const [k, v] of Object.entries({x: m.l - 4, y: m.t, width: pw + 8, height: ph})) overlay.setAttribute(k, v);
  const show = (idx, px, py) => {
    const step = steps[idx];
    cross.setAttribute("x1", X(step)); cross.setAttribute("x2", X(step)); cross.setAttribute("visibility", "visible");
    dots.replaceChildren();
    const rows = [];
    for (const s of series) {
      if (!s.index) { s.index = new Map(); s.steps.forEach((st, i) => s.index.set(st, i)); }
      const i = s.index.get(step);
      if (i === undefined) continue;
      if (Number.isFinite(s.shown[i])) {
        dots.append(sv("circle", {cx: X(step), cy: Y(s.shown[i]), r: 4, fill: color(s.slot),
                                  stroke: "var(--surface-1)", "stroke-width": 2}));
      }
      const raw = state.smoothing > 0 ? ` \u00b7 raw ${fmt(s.values[i])}` : "";
      rows.push({color: color(s.slot), value: fmt(s.shown[i]), name: s.name + raw});
    }
    const box = svg.getBoundingClientRect();
    showTooltip(px ?? box.left + X(step), py ?? box.top + m.t + ph / 2,
                `${key} \u00b7 step ${step.toLocaleString()}`, rows);
  };
  const hide = () => {
    state.hover = null;
    cross.setAttribute("visibility", "hidden");
    dots.replaceChildren();
    hideTooltip();
  };
  const nearest = (px) => {
    if (steps.length === 1 || !(xmax > xmin)) return 0;
    const v = xmin + (px - m.l) / pw * (xmax - xmin);
    let lo = 0, hi = steps.length - 1;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (steps[mid] < v) lo = mid + 1; else hi = mid; }
    return lo > 0 && Math.abs(steps[lo - 1] - v) <= Math.abs(steps[lo] - v) ? lo - 1 : lo;
  };
  const pin = (idx, px, py) => { state.hover = {card, step: steps[idx], x: px, y: py}; show(idx, px, py); };
  overlay.onpointermove = (e) => pin(nearest(e.clientX - svg.getBoundingClientRect().left), e.clientX, e.clientY);
  overlay.onpointerleave = hide;
  let kb = steps.length - 1;
  svg.onkeydown = (e) => {
    if (e.key === "ArrowLeft") kb = Math.max(0, kb - 1);
    else if (e.key === "ArrowRight") kb = Math.min(steps.length - 1, kb + 1);
    else if (e.key === "Escape") { hide(); return; }
    else return;
    e.preventDefault();
    pin(kb);
  };
  svg.onfocus = () => { kb = steps.length - 1; pin(kb); };
  svg.onblur = hide;
  if (state.hover && state.hover.card === card) {  // a redraw keeps the crosshair on its step
    const idx = steps.indexOf(state.hover.step);
    if (idx >= 0) { kb = idx; show(idx, state.hover.x, state.hover.y); } else hide();
  }
}

function renderCharts() {
  const box = $("charts");
  const byKey = new Map();
  for (const [id, slot] of state.selected) {
    const m = state.metrics.get(id);
    const run = state.runs.find((r) => r.id === id);
    if (!m || !run) continue;
    for (const [key, s] of m.series) {
      if (state.filter && !key.toLowerCase().includes(state.filter)) continue;
      if (!byKey.has(key)) byKey.set(key, []);
      byKey.get(key).push({steps: s.steps, values: s.values, slot, name: run.name || run.id});
    }
  }
  const keys = [...byKey.keys()].sort();
  if (!keys.length) {
    box.replaceChildren(el("div", {class: "empty"}, state.selected.size ? "No metrics logged yet for the selected runs."
                                                                        : "Select a run above."));
    return;
  }
  box.querySelector(".empty")?.remove();
  const cards = new Map([...box.children].map((c) => [c.dataset.key, c]));
  for (const [k, c] of cards) if (!byKey.has(k)) c.remove();
  for (const key of keys) {
    let card = cards.get(key);
    if (!card) { card = el("div", {class: "card"}, el("h3", {}, key)); card.dataset.key = key; }
    box.append(card);  // re-appending keeps the cards in name order
    lineChart(card, key, byKey.get(key));
  }
}

// ---------------------------------------------------------------- histograms
const SEQ = 8, BINS = 40, MAX_COLUMNS = 160;
function renderScale(run) {
  const box = $("hist-scale");
  box.replaceChildren();
  if (!run) return;
  const ramp = el("span", {class: "ramp"});
  for (let i = 0; i < SEQ; i++) ramp.append(el("i", {style: `background:var(--seq-${i})`}));
  box.append(`${run.name || run.id} \u00b7 share of the step's values in each band:  0%`, ramp, "most");
}
function heatmap(card, key, all) {
  const {svg, plot, overlay} = frame(card, false);
  const records = all.length > MAX_COLUMNS  // long runs: evenly spaced steps
    ? Array.from({length: MAX_COLUMNS}, (_, i) => all[Math.round(i * (all.length - 1) / (MAX_COLUMNS - 1))]) : all;
  svg.setAttribute("aria-label", `${key}: distribution over ${all.length} logged steps`);
  plot.replaceChildren();
  const W = svg.clientWidth || 380, H = 220, m = {l: 52, r: 14, t: 10, b: 26}, pw = W - m.l - m.r, ph = H - m.t - m.b;
  let lo = Infinity, hi = -Infinity;
  for (const r of records) { lo = Math.min(lo, r.edges[0]); hi = Math.max(hi, r.edges[r.edges.length - 1]); }
  const span = hi - lo || 1, cols = records.length;
  let peak = 1e-12;
  const grid = records.map((r) => {  // each step re-binned onto one value axis, as a share of that step's values
    const out = new Float64Array(BINS);
    const total = r.counts.reduce((a, b) => a + b, 0) || 1;
    for (let i = 0; i < r.counts.length; i++) {
      const c = (r.edges[i] + r.edges[i + 1]) / 2;
      out[Math.min(BINS - 1, Math.max(0, Math.floor((c - lo) / span * BINS)))] += r.counts[i] / total;
    }
    for (const v of out) if (v > peak) peak = v;
    return out;
  });
  const level = (share) => (share > 0 ? Math.min(SEQ - 1, 1 + Math.floor(share / peak * (SEQ - 1))) : 0);
  const cw = pw / cols, ch = ph / BINS;
  for (let j = 0; j < cols; j++) {
    for (let b = 0; b < BINS; b++) {
      if (grid[j][b] <= 0) continue;
      plot.append(sv("rect", {x: m.l + j * cw, y: m.t + ph - (b + 1) * ch, width: Math.max(cw - (cw > 4 ? 1 : 0), 1),
                              height: Math.max(ch, 1), fill: `var(--seq-${level(grid[j][b])})`}));
    }
  }
  const Y = (v) => m.t + ph - (v - lo) / span * ph;
  for (const t of niceTicks(lo, hi, 4, false).ticks) {
    if (t >= lo && t <= hi) plot.append(textNode(m.l - 6, Y(t) + 4, tickFmt(t), "tick", "end"));
  }
  plot.append(sv("line", {class: "axis", x1: m.l, x2: m.l + pw, y1: m.t + ph, y2: m.t + ph}));
  const stepOf = (j) => records[j].step ?? j;
  plot.append(textNode(m.l, H - 8, "step " + stepOf(0), "tick", "start"));
  if (cols > 1) plot.append(textNode(m.l + pw, H - 8, String(stepOf(cols - 1)), "tick", "end"));
  for (const [k, v] of Object.entries({x: m.l, y: m.t, width: pw, height: ph})) overlay.setAttribute(k, v);
  const show = (x, y) => {
    const box = svg.getBoundingClientRect();
    const j = Math.min(cols - 1, Math.max(0, Math.floor((x - box.left - m.l) / cw)));
    const b = Math.min(BINS - 1, Math.max(0, Math.floor((m.t + ph - (y - box.top)) / ch)));
    const b0 = lo + span * b / BINS, b1 = lo + span * (b + 1) / BINS;
    showTooltip(x, y, `${key} \u00b7 step ${stepOf(j)}`, [{color: `var(--seq-${Math.max(1, level(grid[j][b]))})`,
      value: (grid[j][b] * 100).toFixed(1) + "%", name: `of values in [${fmt(b0, 3)}, ${fmt(b1, 3)})`}]);
  };
  overlay.onpointermove = (e) => { state.hover = {card, x: e.clientX, y: e.clientY}; show(e.clientX, e.clientY); };
  overlay.onpointerleave = () => { state.hover = null; hideTooltip(); };
  if (state.hover && state.hover.card === card) show(state.hover.x, state.hover.y);  // redraw: refresh the tooltip
}
function renderHistograms() {
  const box = $("histograms");
  const run = histRun();
  renderScale(run);
  if (!run) {
    box.replaceChildren(el("div", {class: "empty"}, "No histograms in the selected runs. Log them with " +
      "run.log_histogram(...) or TrackingCallback(run, histograms=True)."));
    return;
  }
  box.querySelector(".empty")?.remove();
  const keys = histKeys(run);
  const cards = new Map([...box.children].map((c) => [c.dataset.key, c]));
  for (const [k, c] of cards) if (!keys.includes(k) || c.dataset.run !== run.id) c.remove();
  for (const key of keys) {
    const h = state.hist.get(run.id + "|" + key);
    if (!h || !h.records.length) continue;
    let card = cards.get(key);
    if (!card || card.dataset.run !== run.id) {
      card = el("div", {class: "card"}, el("h3", {}, key));
      card.dataset.key = key;
      card.dataset.run = run.id;
    }
    box.append(card);
    heatmap(card, key, h.records);
  }
}

// ---------------------------------------------------------------- table view
function renderTable() {
  const keys = new Set();
  for (const id of state.selected.keys()) for (const k of state.metrics.get(id)?.series.keys() || []) keys.add(k);
  const cols = [...keys].filter((k) => !state.filter || k.toLowerCase().includes(state.filter)).sort().slice(0, 8);
  const head = el("tr", {}, el("th", {}, "Run"), el("th", {}, "Status"), el("th", {}, "Started"),
                  el("th", {}, "Parameters"), ...cols.map((c) => el("th", {style: "text-align:right"}, `${c} (last)`)));
  const rows = state.runs.map((run) => {
    const slot = state.selected.get(run.id);
    const swatch = slot ? el("span", {class: "key", style: `background:${color(slot)};margin-right:6px`}) : "";
    const name = el("td", {}, swatch, run.name || run.id);
    const dot = run.status === "FINISHED" ? "var(--good)" : run.status === "FAILED" ? "var(--critical)" : "var(--axis)";
    const status = el("td", {},
      el("span", {class: "status"}, el("i", {style: `background:${dot}`}), run.status || "\u2013"));
    const params = Object.entries(run.params || {})
      .map(([k, v]) => `${k}=${typeof v === "object" ? JSON.stringify(v) : v}`).join("  ");
    const series = state.metrics.get(run.id)?.series;
    const values = cols.map((c) => {
      const s = series?.get(c);
      return el("td", {class: "num"}, s && s.values.length ? fmt(s.values[s.values.length - 1]) : "\u2013");
    });
    const started = run.start_time ? new Date(run.start_time) : null;  // stored in UTC, shown in local time
    const when = started && !Number.isNaN(started.getTime())
      ? started.toLocaleString(undefined, {dateStyle: "medium", timeStyle: "short"}) : "\u2013";
    return el("tr", {}, name, status, el("td", {}, when),
              el("td", {class: "params"}, params || "\u2013"), ...values);
  });
  $("table").replaceChildren(
    el("table", {}, el("thead", {}, head), el("tbody", {}, ...rows)),
    el("p", {class: "sub"}, "Last values are filled in for runs that have been selected above."));
}

// ---------------------------------------------------------------- loop
function renderAll() { renderTiles(); renderCharts(); renderHistograms(); renderTable(); }
let busy = false;
async function tick() {
  if (busy) return;
  busy = true;
  const slow = setTimeout(() => document.querySelectorAll(".card").forEach((c) => c.classList.add("stale")), 500);
  try {
    await refreshRuns();
    await Promise.all([refreshMetrics(), refreshHistograms(), refreshSystem()]);
    renderAll();
  } catch (e) {  // the last frame stays on screen
    $("root-label").textContent = "Cannot reach the dashboard server (" + e.message + "); showing the last data.";
  } finally {
    clearTimeout(slow);
    document.querySelectorAll(".card.stale").forEach((c) => c.classList.remove("stale"));
    busy = false;
  }
}
$("metric-filter").addEventListener("input", (e) => {
  state.filter = e.target.value.trim().toLowerCase();
  renderAll();
  tick();
});
$("smoothing").addEventListener("input", (e) => {
  state.smoothing = Number(e.target.value);
  $("smoothing-value").textContent = e.target.value;
  renderCharts();
});
new ResizeObserver(() => { renderCharts(); renderHistograms(); }).observe($("charts"));
tick();
setInterval(tick, 2000);
</script>
</body>
</html>
"""
