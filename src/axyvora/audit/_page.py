"""The single HTML page written by :func:`axyvora.audit.to_html` (self-contained: no external assets)."""

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Parameter audit</title>
<style>
.viz-root {
  color-scheme: light;
  --page: #f9f9f9; --surface-1: #ffffff; --text-primary: #191919; --text-secondary: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11,11,11,0.10);
  --series-1: #257de0;
  --div-neg: #257de0; --div-mid: #efefef; --div-pos: #ec4647;
  --critical: #dc3c3d; --warning: #fbb315; --good: #0aac23; --hover: rgba(11,11,11,0.05);
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --page: #0b0b0b; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c;
    --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
    --series-1: #338ced;
    --div-neg: #338ced; --div-mid: #383838; --div-pos: #eb6263; --hover: rgba(255,255,255,0.06);
  }
}
:root[data-theme="dark"] .viz-root {
  color-scheme: dark;
  --page: #0b0b0b; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c;
  --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
  --series-1: #338ced;
  --div-neg: #338ced; --div-mid: #383838; --div-pos: #eb6263; --hover: rgba(255,255,255,0.06);
}
* { box-sizing: border-box; }
body { margin: 0; }
.viz-root { min-height: 100vh; background: var(--page); color: var(--text-primary);
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; padding: 20px 24px 48px; }
header { display: flex; align-items: flex-start; justify-content: space-between; gap: 16px; }
h1 { font-size: 18px; font-weight: 600; margin: 0 0 2px; overflow-wrap: anywhere; }
h2 { font-size: 15px; font-weight: 600; margin: 28px 0 10px; }
h3 { font-size: 14px; font-weight: 600; margin: 18px 0 8px; }
.sub { color: var(--text-secondary); margin: 0 0 16px; }
button { font: inherit; color: var(--text-primary); background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 6px; padding: 3px 10px; cursor: pointer; }
button:focus-visible, [tabindex]:focus-visible, input:focus-visible { outline: 2px solid var(--series-1); outline-offset: 2px; }
input[type=search] { font: inherit; color: var(--text-primary); background: var(--surface-1);
  border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; width: min(360px, 100%); }
.tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 12px; }
.tile { background: var(--surface-1); border-radius: 10px; box-shadow: 0 0 0 1px var(--border); padding: 12px 14px; }
.tile .label { color: var(--text-secondary); font-size: 13px; }
.tile .value { font-size: 24px; font-weight: 600; margin-top: 2px; }
.tile .note { color: var(--text-secondary); font-size: 12px; margin-top: 2px; overflow-wrap: anywhere; }
.path { color: var(--text-secondary); font-size: 12px; overflow-wrap: anywhere; margin: -10px 0 16px; }
.card { background: var(--surface-1); border-radius: 10px; box-shadow: 0 0 0 1px var(--border); padding: 14px 16px; }
.card + .card { margin-top: 12px; }
figure { margin: 0; }
figcaption { color: var(--text-secondary); font-size: 13px; margin: 4px 0 8px; }
.figbar { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; }
ul.findings { list-style: none; margin: 0; padding: 0; }
ul.findings li { display: grid; grid-template-columns: 22px 78px minmax(120px, 280px) 1fr; gap: 6px 10px; align-items: start;
  padding: 7px 0; border-top: 1px solid var(--grid); }
ul.findings li:first-child { border-top: 0; }
.sev { font-weight: 600; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.5px; overflow-wrap: anywhere; }
.muted { color: var(--text-secondary); }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { text-align: right; padding: 5px 8px; border-top: 1px solid var(--grid); white-space: nowrap; }
th:first-child, td:first-child { text-align: left; white-space: normal; }
th { font-weight: 600; color: var(--text-secondary); border-top: 0; cursor: pointer; user-select: none; }
th[aria-sort="ascending"]::after { content: " \2191"; } th[aria-sort="descending"]::after { content: " \2193"; }
tbody tr { cursor: pointer; } tbody tr:hover, tbody tr.sel { background: var(--hover); }
.tablewrap { max-height: 520px; overflow: auto; }
.detail { display: grid; grid-template-columns: minmax(260px, 1fr) minmax(300px, 1.4fr); gap: 12px; }
@media (max-width: 860px) { .detail { grid-template-columns: 1fr; } }
dl.stats { display: grid; grid-template-columns: auto 1fr; gap: 3px 12px; margin: 0; font-variant-numeric: tabular-nums; }
dl.stats dt { color: var(--text-secondary); } dl.stats dd { margin: 0; text-align: right; }
.tip { position: fixed; pointer-events: none; background: var(--surface-1); color: var(--text-primary);
  box-shadow: 0 0 0 1px var(--border), 0 4px 14px rgba(0,0,0,.12); border-radius: 8px; padding: 6px 9px;
  font-size: 13px; z-index: 10; max-width: 360px; }
.tip .v { font-weight: 600; } .tip .l { color: var(--text-secondary); overflow-wrap: anywhere; }
svg text { fill: var(--text-secondary); font-size: 12px; font-variant-numeric: tabular-nums; }
svg .bar { fill: var(--series-1); } svg .bar.hot, svg .bar:focus { opacity: .8; outline: none; }
svg .grid { stroke: var(--grid); stroke-width: 1; } svg .axis { stroke: var(--axis); stroke-width: 1; }
svg .ref { stroke: var(--text-secondary); stroke-width: 1.5; stroke-dasharray: 6 4; }
svg .cell:hover { stroke: var(--text-primary); stroke-width: 1.5; }
.empty { color: var(--text-secondary); padding: 8px 0; }
[hidden] { display: none !important; }
</style>
</head>
<body>
<div class="viz-root">
<header>
  <div>
    <h1 id="title">Parameter audit</h1>
    <p class="sub" id="subtitle"></p>
    <p class="path" id="path"></p>
  </div>
  <button id="theme" type="button" aria-label="Switch between light and dark">Theme</button>
</header>
<section class="tiles" id="tiles" aria-label="Summary"></section>
<h2>Findings</h2>
<div class="card"><ul class="findings" id="findings"></ul></div>
<section id="diff-section" hidden>
  <h2>What changed</h2>
  <div class="card">
    <p id="diff-counts" style="margin:0 0 8px"></p>
    <figure id="diff-fig"></figure>
    <p id="diff-lists" class="muted" style="margin:8px 0 0"></p>
  </div>
</section>
<h2>Parameters by module</h2>
<div class="card"><figure id="groups-fig"></figure></div>
<h2>Tensors</h2>
<div class="card">
  <div class="figbar" style="margin-bottom:8px">
    <input type="search" id="filter" placeholder="Filter by name" aria-label="Filter tensors by name">
    <span class="muted" id="count"></span>
  </div>
  <div class="tablewrap"><table id="tensors"><thead></thead><tbody></tbody></table></div>
</div>
<h2 id="detail-title">Tensor</h2>
<div class="detail">
  <div class="card"><dl class="stats" id="stats"></dl></div>
  <div>
    <div class="card"><figure id="hist-fig"></figure></div>
    <div class="card"><figure id="heat-fig"></figure></div>
  </div>
</div>
<div class="tip" id="tip" role="tooltip" hidden></div>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const NS = "http://www.w3.org/2000/svg";
const root = document.querySelector(".viz-root");
const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- formatting
function compact(n) {
  if (n == null) return "–";
  const a = Math.abs(n);
  if (a < 1e4) return n.toLocaleString("en-US");
  for (const [d, s] of [[1e12, "T"], [1e9, "B"], [1e6, "M"], [1e3, "K"]])
    if (a >= d) return (n / d).toFixed(a / d >= 100 ? 0 : 1).replace(/\.0$/, "") + s;
  return String(n);
}
function num(x, digits = 4) {
  if (x == null || !isFinite(x)) return "–";
  if (x === 0) return "0";
  const a = Math.abs(x);
  return a >= 1e5 || a < 1e-3 ? x.toExponential(digits - 1) : Number(x.toPrecision(digits)).toString();
}
const pct = (x, d = 1) => (x == null ? "–" : (100 * x).toFixed(d) + "%");
const mb = (b) => (b >= 1e9 ? (b / 1e9).toFixed(2) + " GB" : b >= 1e6 ? (b / 1e6).toFixed(1) + " MB" : (b / 1e3).toFixed(1) + " kB");
const shapeStr = (s) => (s.length ? s.join(" × ") : "scalar");
const base = (p) => String(p).split(/[\\/]/).pop();  // file names in headings; full paths on their own line
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function html(tag, props, parent) {
  const e = document.createElement(tag);
  for (const k in props || {}) { if (k === "text") e.textContent = props[k]; else e.setAttribute(k, props[k]); }
  if (parent) parent.appendChild(e);
  return e;
}
function svgText(parent, x, y, text, anchor = "start", extra = {}) {
  const t = el("text", Object.assign({ x, y, "text-anchor": anchor }, extra), parent);
  t.textContent = text;
  return t;
}
const css = (name) => getComputedStyle(root).getPropertyValue(name).trim();

// ---------------------------------------------------------------- tooltip (values lead, labels follow)
const tip = $("tip");
function showTip(evtOrEl, value, label) {
  tip.replaceChildren();
  html("div", { class: "v", text: value }, tip);
  if (label) html("div", { class: "l", text: label }, tip);
  tip.hidden = false;
  let x, y;
  if (evtOrEl.clientX != null) { x = evtOrEl.clientX; y = evtOrEl.clientY; }
  else { const r = evtOrEl.getBoundingClientRect(); x = r.left + r.width / 2; y = r.top; }
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.min(window.innerWidth - w - 8, x + 12) + "px";
  tip.style.top = Math.max(8, y - h - 10) + "px";
}
const hideTip = () => { tip.hidden = true; };
function hover(node, value, label) {
  node.addEventListener("pointermove", (e) => showTip(e, value, label));
  node.addEventListener("pointerleave", hideTip);
  node.addEventListener("focus", () => showTip(node, value, label));
  node.addEventListener("blur", hideTip);
}

// ---------------------------------------------------------------- OKLab diverging scale (blue <-> gray <-> red)
function hexToLinear(hex) {
  const v = hex.replace("#", "");
  return [0, 2, 4].map((i) => { const c = parseInt(v.slice(i, i + 2), 16) / 255;
    return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); });
}
function toOklab([r, g, b]) {
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
          0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
}
function fromOklab([L, a, b]) {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3, m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3,
    s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  const lin = [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
               -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s];
  return "#" + lin.map((c) => { c = Math.min(1, Math.max(0, c));
    c = c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
    return Math.round(c * 255).toString(16).padStart(2, "0"); }).join("");
}
function diverging() {
  const neg = toOklab(hexToLinear(css("--div-neg"))), mid = toOklab(hexToLinear(css("--div-mid"))),
    pos = toOklab(hexToLinear(css("--div-pos")));
  return (t) => { // t in [-1, 1]; equal arms, linear in OKLab so lightness is monotone on each arm
    const end = t < 0 ? neg : pos, k = Math.min(1, Math.abs(t));
    return fromOklab(mid.map((v, i) => v + (end[i] - v) * k));
  };
}

// ---------------------------------------------------------------- shared pieces
function tableToggle(fig, buildTable, what) {
  const bar = html("div", { class: "figbar" }, fig);
  const btn = html("button", { type: "button", text: "Show table", "aria-expanded": "false" }, bar);
  const wrap = html("div", { class: "tablewrap", hidden: "" }, fig);
  btn.addEventListener("click", () => {
    const open = wrap.hidden;
    if (open && !wrap.firstChild) wrap.appendChild(buildTable());
    wrap.hidden = !open; btn.textContent = open ? "Hide table" : "Show table";
    btn.setAttribute("aria-expanded", String(open)); btn.setAttribute("aria-label", (open ? "Hide" : "Show") + " the table of " + what);
  });
  return bar;
}
function simpleTable(head, rows) {
  const t = html("table");
  const tr = html("tr", {}, html("thead", {}, t));
  head.forEach((h) => html("th", { text: h, style: "cursor:default" }, tr));
  const body = html("tbody", {}, t);
  rows.forEach((r) => { const row = html("tr", { style: "cursor:default" }, body); r.forEach((c) => html("td", { text: c }, row)); });
  return t;
}
function width(fig) { return Math.max(320, Math.floor(fig.getBoundingClientRect().width || 640)); }

// horizontal bars: one series (slot 1), value at the tip, 4px rounded data end, square at the baseline
function barChart(fig, items, valueLabel, tipLabel, ariaName) {
  const W = width(fig), labelW = Math.min(280, Math.round(W * 0.38)), right = 64, rowH = 26, barH = 16;
  const H = items.length * rowH + 8, plotW = W - labelW - right, max = Math.max(...items.map((d) => d.value), 1e-12);
  const svg = el("svg", { width: W, height: H, role: "img", "aria-label": ariaName }, fig);
  el("line", { x1: labelW, x2: labelW, y1: 0, y2: H - 4, class: "axis" }, svg);
  const ctx = document.createElement("canvas").getContext("2d"); ctx.font = "12px system-ui, -apple-system, sans-serif";
  items.forEach((d, i) => {
    const y = 4 + i * rowH, w = Math.max(1, (d.value / max) * plotW), r = Math.min(4, w, barH / 2);
    let name = d.label;  // long module paths keep their informative end
    while (name.length > 4 && ctx.measureText(name).width > labelW - 12) name = "…" + name.slice(2);
    svgText(svg, labelW - 8, y + barH - 3, name, "end");
    const x0 = labelW;
    const path = `M${x0},${y}H${x0 + w - r}Q${x0 + w},${y} ${x0 + w},${y + r}V${y + barH - r}Q${x0 + w},${y + barH} ${x0 + w - r},${y + barH}H${x0}Z`;
    const bar = el("path", { d: path, class: "bar", tabindex: "0", "aria-label": `${d.label}: ${valueLabel(d)}` }, svg);
    hover(bar, valueLabel(d), tipLabel(d));
    const hit = el("rect", { x: 0, y: y - 4, width: W, height: rowH, fill: "transparent" }, svg);  // the whole row is the target
    hit.addEventListener("pointermove", (e) => { bar.classList.add("hot"); showTip(e, valueLabel(d), tipLabel(d)); });
    hit.addEventListener("pointerleave", () => { bar.classList.remove("hot"); hideTip(); });
    svgText(svg, x0 + w + 6, y + barH - 3, valueLabel(d), "start", { style: "fill:var(--text-primary)" });
  });
  svg.addEventListener("pointerleave", hideTip);
}

// ---------------------------------------------------------------- sections
function renderHeader() {
  document.title = "Parameter audit: " + base(D.source);
  $("title").textContent = "Parameter audit: " + base(D.source);
  $("path").textContent = D.diff ? `${D.diff.a} compared with ${D.diff.b}` : D.source;
  $("subtitle").textContent = `${D.parameters.toLocaleString("en-US")} parameters in ${D.tensors.length} tensors, ${mb(D.bytes)} · ` +
    Object.entries(D.by_dtype).map(([k, v]) => `${k} ${compact(v)}`).join(", ") + ` · Axyvora ML ${D.version}, ${D.created}`;
}
function renderTiles() {
  const crit = D.findings.filter((f) => f.severity === "critical").length, warn = D.findings.filter((f) => f.severity === "warning").length;
  const tiles = [["Parameters", compact(D.parameters), D.parameters.toLocaleString("en-US")], ["Size", mb(D.bytes), Object.keys(D.by_dtype).join(", ")],
    ["Tensors", compact(D.tensors.length), ""], ["Modules", compact(D.groups.length), ""],
    ["Findings", crit ? `${crit} critical` : warn ? plural(warn, "warning") : "None",
     [crit ? plural(warn, "warning") : null, plural(D.findings.length - crit - warn, "note")].filter(Boolean).join(", ")]];
  if (D.diff) tiles.push(["Changed tensors", `${D.diff.counts.changed} of ${D.diff.changes.length}`, `vs ${base(D.diff.b)}`]);
  const box = $("tiles");
  tiles.forEach(([label, value, note]) => { const t = html("div", { class: "tile" }, box);
    html("div", { class: "label", text: label }, t); html("div", { class: "value", text: value }, t); if (note) html("div", { class: "note", text: note }, t); });
}
const SEV = { critical: ["Critical", "--critical"], warning: ["Warning", "--warning"], info: ["Note", "--text-secondary"] };
function sevIcon(sev, parent) {  // a status shape + its label, never color alone
  const svg = el("svg", { width: 18, height: 18, viewBox: "0 0 18 18", "aria-hidden": "true" }, parent);
  const color = `var(${SEV[sev][1]})`;
  if (sev === "critical") { el("circle", { cx: 9, cy: 9, r: 8, fill: color }, svg);
    el("path", { d: "M6 6l6 6M12 6l-6 6", stroke: "#ffffff", "stroke-width": 2, "stroke-linecap": "round" }, svg); }
  else if (sev === "warning") { el("path", { d: "M9 1.5L17 16H1z", fill: color, "stroke-linejoin": "round" }, svg);
    el("path", { d: "M9 6.5v4.5", stroke: "#0b0b0b", "stroke-width": 2, "stroke-linecap": "round" }, svg);
    el("circle", { cx: 9, cy: 13.4, r: 1.1, fill: "#0b0b0b" }, svg); }
  else { el("circle", { cx: 9, cy: 9, r: 7.5, fill: "none", stroke: color, "stroke-width": 1.5 }, svg);
    el("path", { d: "M9 8v5", stroke: color, "stroke-width": 1.8, "stroke-linecap": "round" }, svg);
    el("circle", { cx: 9, cy: 5.3, r: 1, fill: color }, svg); }
  return svg;
}
function renderFindings() {
  const ul = $("findings");
  if (!D.findings.length) { html("li", { class: "empty", text: "No findings: no NaN or infinite values, dead units, extreme values or duplicated tensors." }, ul); return; }
  D.findings.forEach((f) => {
    const li = html("li", {}, ul);
    sevIcon(f.severity, html("span", {}, li));
    html("span", { class: "sev", text: SEV[f.severity][0] }, li);
    const name = html("span", { class: "mono", text: f.name, tabindex: "0", role: "button", "aria-label": "Show " + f.name }, li);
    name.style.cursor = "pointer";
    name.addEventListener("click", () => select(f.name, true));
    name.addEventListener("keydown", (e) => { if (e.key === "Enter") select(f.name, true); });
    html("span", { text: f.message }, li);
  });
}
function renderGroups() {
  const fig = $("groups-fig"); fig.replaceChildren();
  let items = D.groups.map((g) => ({ label: g.name, value: g.parameters, g }));
  let note = "In model order.";
  if (items.length > 25) {
    const ranked = [...items].sort((a, b) => b.value - a.value), top = ranked.slice(0, 24), rest = ranked.slice(24);
    items = top.concat([{ label: `Other (${rest.length} modules)`, value: rest.reduce((s, d) => s + d.value, 0), other: rest }]);
    note = `The ${top.length} largest of ${D.groups.length} modules, largest first; the table lists all of them.`;
  }
  html("figcaption", { text: `Parameters per module (a block of a numbered stack, such as layers.3, or the tensor name without its last part). ${note}` }, fig);
  barChart(fig, items, (d) => compact(d.value), (d) => d.other ? `${d.label}` :
    `${d.label} · ${d.g.tensors} tensors, ${mb(d.g.bytes)}, ${pct(d.value / D.parameters)} of the model`, "Parameters per module");
  tableToggle(fig, () => simpleTable(["Module", "Parameters", "Share", "Size", "Tensors"],
    D.groups.map((g) => [g.name, g.parameters.toLocaleString("en-US"), pct(g.parameters / D.parameters), mb(g.bytes), String(g.tensors)])), "parameters per module");
}
function renderDiff() {
  if (!D.diff) return;
  $("diff-section").hidden = false;
  const c = D.diff.counts;
  $("diff-counts").textContent = `${base(D.diff.a)} → ${base(D.diff.b)}: ${c.changed} changed, ${c.same} the same, ${c.reshaped} reshaped, ${c.added} added, ${c.removed} removed.`;
  const changed = D.diff.changes.filter((x) => x.status === "changed").sort((a, b) => b.rel_l2 - a.rel_l2);
  const fig = $("diff-fig");
  if (changed.length) {
    const shown = changed.slice(0, 25);
    html("figcaption", { text: `Relative change ‖b − a‖ / ‖a‖ of each changed tensor, largest first` +
      (changed.length > 25 ? ` (${shown.length} of ${changed.length}; the table lists all)` : "") + "." }, fig);
    barChart(fig, shown.map((x) => ({ label: x.name, value: x.rel_l2, x })), (d) => pct(d.value, 2),
      (d) => `${d.label} · max |diff| ${num(d.x.max_abs)}, ${pct(d.x.changed_fraction)} of values, cosine ${num(d.x.cosine, 6)}`,
      "Relative change per tensor");
    tableToggle(fig, () => simpleTable(["Tensor", "Relative change", "Max |diff|", "Values changed", "Cosine"],
      changed.map((x) => [x.name, pct(x.rel_l2, 3), num(x.max_abs), pct(x.changed_fraction), num(x.cosine, 6)])), "changed tensors");
  } else html("p", { class: "empty", text: "No tensor that is in both models changed." }, fig);
  const lists = ["added", "removed", "reshaped"].map((s) => [s, D.diff.changes.filter((x) => x.status === s).map((x) => x.name)])
    .filter(([, n]) => n.length).map(([s, n]) => `${s[0].toUpperCase() + s.slice(1)}: ${n.join(", ")}`);
  $("diff-lists").textContent = lists.join(" · ");
}

// ---------------------------------------------------------------- the tensor table
const COLS = [["name", "Tensor", (t) => t.name], ["shape", "Shape", (t) => shapeStr(t.shape)], ["dtype", "Dtype", (t) => t.dtype],
  ["count", "Parameters", (t) => t.count.toLocaleString("en-US")], ["mean", "Mean", (t) => num(t.mean)], ["std", "Std", (t) => num(t.std)],
  ["min", "Min", (t) => num(t.min)], ["max", "Max", (t) => num(t.max)], ["zeros", "Zeros", (t) => pct(t.count ? t.zeros / t.count : 0)],
  ["int8_error", "Int8 error", (t) => (t.int8_error == null ? "–" : pct(t.int8_error, 2))]];
if (D.diff) COLS.push(["change", "Change", (t) => { const c = D.diffBy[t.name]; return !c ? "added" : c.status === "changed" ? pct(c.rel_l2, 2) : c.status; }]);
let sortKey = null, sortDir = 1, selected = null;
const worst = {};
D.findings.forEach((f) => { const order = { critical: 0, warning: 1, info: 2 }; if (!(f.name in worst) || order[f.severity] < order[worst[f.name]]) worst[f.name] = f.severity; });
function renderTable() {
  const head = document.querySelector("#tensors thead"), body = document.querySelector("#tensors tbody");
  if (!head.firstChild) {
    const tr = html("tr", {}, head);
    COLS.forEach(([key, label]) => { const th = html("th", { text: label, scope: "col", tabindex: "0" }, tr);
      const sort = () => { sortDir = sortKey === key ? -sortDir : (key === "name" || key === "dtype" ? 1 : -1); sortKey = key; renderTable(); };
      th.addEventListener("click", sort); th.addEventListener("keydown", (e) => { if (e.key === "Enter") sort(); }); th.dataset.key = key; });
  }
  head.querySelectorAll("th").forEach((th) => th.setAttribute("aria-sort", th.dataset.key === sortKey ? (sortDir > 0 ? "ascending" : "descending") : "none"));
  const q = $("filter").value.trim().toLowerCase();
  let rows = D.tensors.filter((t) => !q || t.name.toLowerCase().includes(q));
  if (sortKey) {
    const val = (t) => sortKey === "zeros" ? (t.count ? t.zeros / t.count : 0) : sortKey === "shape" ? t.count :
      sortKey === "change" ? (D.diffBy[t.name] && D.diffBy[t.name].rel_l2 != null ? D.diffBy[t.name].rel_l2 : -1) : t[sortKey];
    rows = [...rows].sort((a, b) => { const x = val(a), y = val(b);
      return (x == null) - (y == null) || (typeof x === "string" ? x.localeCompare(y) : x - y) * sortDir; });
  }
  body.replaceChildren();
  rows.forEach((t) => {
    const tr = html("tr", { tabindex: "0", "aria-label": "Show " + t.name }, body);
    if (t.name === selected) tr.classList.add("sel");
    COLS.forEach(([key, , fmt], i) => { const td = html("td", {}, tr);
      if (i === 0) { if (worst[t.name]) { sevIcon(worst[t.name], td).style.cssText = "vertical-align:-4px;margin-right:6px";
          html("span", { class: "muted", text: SEV[worst[t.name]][0] + ": ", style: "position:absolute;left:-9999px" }, td); }
        html("span", { class: "mono", text: fmt(t) }, td); }
      else td.textContent = fmt(t); });
    tr.addEventListener("click", () => select(t.name, true));
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter") select(t.name, true); });
  });
  $("count").textContent = `${rows.length} of ${D.tensors.length} tensors`;
}

// ---------------------------------------------------------------- the selected tensor
function histogram(fig, t) {
  fig.replaceChildren();
  html("h3", { text: "Values", style: "margin-top:0" }, fig);
  if (!t.hist_counts.length) { html("p", { class: "empty", text: "No finite values to show." }, fig); return; }
  html("figcaption", { text: (t.sampled ? `A histogram of ${t.count > 1048576 ? "about 1M values taken at a fixed stride" : "every value"}` :
    "A histogram of every value") + ` (${t.hist_counts.length} bins from ${num(t.min)} to ${num(t.max)}).` }, fig);
  const W = width(fig), H = 180, L = 46, R = 12, T = 18, B = 26, pw = W - L - R, ph = H - T - B;
  const counts = t.hist_counts, edges = t.hist_edges, n = counts.length, max = Math.max(...counts, 1);
  const svg = el("svg", { width: W, height: H, role: "img", "aria-label": `Histogram of ${t.name}` }, fig);
  const step = Math.pow(10, Math.floor(Math.log10(max))), nice = Math.ceil(max / step) * step, ticks = [0, nice / 2, nice];
  ticks.forEach((v) => { const y = T + ph - (v / nice) * ph; el("line", { x1: L, x2: L + pw, y1: y, y2: y, class: v ? "grid" : "axis" }, svg);
    svgText(svg, L - 6, y + 4, compact(v), "end"); });
  const lo = edges[0], hi = edges[edges.length - 1], xs = (v) => L + ((v - lo) / (hi - lo || 1)) * pw, bw = pw / n, gap = bw >= 6 ? 2 : 0;
  counts.forEach((c, i) => {
    const h = (c / nice) * ph, x = L + i * bw + gap / 2, w = Math.max(1, bw - gap), y = T + ph - h, r = Math.min(4, w / 2, h);
    const label = `[${num(edges[i])}, ${num(edges[i + 1])})`;
    if (c > 0) el("path", { d: `M${x},${T + ph}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${T + ph}Z`, class: "bar" }, svg);
    const hit = el("rect", { x: L + i * bw, y: T, width: bw, height: ph, fill: "transparent", tabindex: "0", "aria-label": `${label}: ${c}` }, svg);
    hover(hit, compact(c) + (t.sampled ? " sampled values" : " values"), label);
  });
  svgText(svg, L, H - 8, num(lo), "start"); svgText(svg, L + pw, H - 8, num(hi), "end");
  if (lo < 0 && hi > 0) { const x = xs(0); el("line", { x1: x, x2: x, y1: T - 4, y2: T + ph, class: "ref" }, svg); svgText(svg, x, T - 7, "0", "middle"); }
  tableToggle(fig, () => simpleTable(["From", "To", "Count"], counts.map((c, i) => [num(edges[i]), num(edges[i + 1]), c.toLocaleString("en-US")])), "histogram bins");
}
function heatmap(fig, t) {
  fig.replaceChildren();
  html("h3", { text: "Weights as a matrix", style: "margin-top:0" }, fig);
  const h = t.heat;
  if (!h) { html("p", { class: "empty", text: "A vector or scalar: see the histogram." }, fig); return; }
  const strided = h.row_step > 1 || h.col_step > 1;
  html("figcaption", { text: (strided ? `Every ${h.row_step > 1 ? ordinal(h.row_step) + " row" : "row"} and ${h.col_step > 1 ? ordinal(h.col_step) + " column" : "column"}` +
    ` (${h.r} × ${h.c} of ${h.rows.toLocaleString("en-US")} × ${h.cols.toLocaleString("en-US")} values)` : `All ${h.rows} × ${h.cols} values`) +
    `. Rows are output units (axis 0)${t.shape.length > 2 ? "; the other axes are flattened into columns" : ""}. Blue is negative, red positive, gray near zero.` }, fig);
  const finite = h.values.filter((v) => v != null), lim = Math.max(...finite.map(Math.abs), 1e-12), color = diverging();
  const W = width(fig), cell = Math.max(3, Math.min(16, Math.floor((W - 8) / h.c), Math.floor(420 / h.r))), gap = cell >= 8 ? 2 : cell >= 5 ? 1 : 0;
  const gw = h.c * cell, gh = h.r * cell, legendH = 44;
  const svg = el("svg", { width: Math.max(gw, 260), height: gh + legendH, role: "img",
    "aria-label": `Heatmap of ${t.name}: ${h.r} by ${h.c} values from ${num(-lim)} to ${num(lim)}` }, fig);
  for (let i = 0; i < h.r; i++) for (let j = 0; j < h.c; j++) {
    const v = h.values[i * h.c + j];
    const rect = el("rect", { x: j * cell, y: i * cell, width: cell - gap, height: cell - gap, class: "cell",
      fill: v == null ? css("--text-primary") : color(v / lim) }, svg);
    rect.addEventListener("pointermove", (e) => showTip(e, v == null ? "not finite" : num(v), `row ${i * h.row_step}, column ${j * h.col_step}`));
    rect.addEventListener("pointerleave", hideTip);
  }
  const lx = 0, ly = gh + 10, lw = Math.min(260, Math.max(gw, 200)), grad = el("linearGradient", { id: "div-" + t.name.replace(/\W/g, "_") }, el("defs", {}, svg));
  for (let k = 0; k <= 10; k++) el("stop", { offset: k * 10 + "%", "stop-color": color(k / 5 - 1) }, grad);
  el("rect", { x: lx, y: ly, width: lw, height: 10, rx: 2, fill: `url(#${grad.id})` }, svg);
  svgText(svg, lx, ly + 26, num(-lim), "start"); svgText(svg, lx + lw / 2, ly + 26, "0", "middle"); svgText(svg, lx + lw, ly + 26, num(lim), "end");
  tableToggle(fig, () => simpleTable(["Row"].concat(Array.from({ length: h.c }, (_, j) => String(j * h.col_step))),
    Array.from({ length: h.r }, (_, i) => [String(i * h.row_step)].concat(h.values.slice(i * h.c, (i + 1) * h.c).map((v) => num(v, 3))))), "sampled values");
}
const ordinal = (n) => n + (n % 10 === 1 && n % 100 !== 11 ? "st" : n % 10 === 2 && n % 100 !== 12 ? "nd" : n % 10 === 3 && n % 100 !== 13 ? "rd" : "th");
function select(name, scroll) {
  const t = D.tensors.find((x) => x.name === name);
  if (!t) return;
  selected = name;
  document.querySelectorAll("#tensors tbody tr").forEach((tr) => tr.classList.toggle("sel", tr.getAttribute("aria-label") === "Show " + name));
  $("detail-title").textContent = "Tensor " + name;
  const dl = $("stats"); dl.replaceChildren();
  const c = D.diffBy ? D.diffBy[name] : null;
  [["Shape", shapeStr(t.shape)], ["Dtype", t.dtype], ["Parameters", t.count.toLocaleString("en-US")], ["Size", mb(t.nbytes)],
   ["Mean", num(t.mean, 6)], ["Std", num(t.std, 6)], ["Min", num(t.min, 6)], ["Max", num(t.max, 6)], ["|max|", num(t.absmax, 6)],
   ["L2 norm", num(t.l2, 6)], ["Zeros", `${t.zeros.toLocaleString("en-US")} (${pct(t.count ? t.zeros / t.count : 0, 2)})`],
   ["NaN / inf", `${t.nan} / ${t.inf}`], ["Dead units", t.shape.length >= 2 ? `${t.dead_rows} of ${t.shape[0]}` : "–"],
   ["Int8 error", t.int8_error == null ? "–" : pct(t.int8_error, 3)], ["SHA-256", t.digest ? t.digest.slice(0, 16) + "…" : "–"]]
    .concat(c ? [["Change", c.status === "changed" ? `${pct(c.rel_l2, 3)} (max |diff| ${num(c.max_abs)})` : c.status]] : [])
    .forEach(([k, v]) => { html("dt", { text: k }, dl); html("dd", { text: v }, dl); });
  D.findings.filter((f) => f.name === name).forEach((f) => { const dd = html("dd", { style: "grid-column:1 / -1;text-align:left" }, dl);
    sevIcon(f.severity, dd).style.cssText = "vertical-align:-4px;margin-right:6px"; html("span", { text: `${SEV[f.severity][0]}: ${f.message}` }, dd); });
  histogram($("hist-fig"), t);
  heatmap($("heat-fig"), t);
  if (scroll) $("detail-title").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------------------------------------------------------------- wiring
D.diffBy = {};
if (D.diff) { D.diff.counts = { same: 0, changed: 0, reshaped: 0, added: 0, removed: 0 };
  D.diff.changes.forEach((c) => { D.diffBy[c.name] = c; D.diff.counts[c.status] += 1; }); }
function renderAll() {
  renderGroups(); if (D.diff) { $("diff-fig").replaceChildren(); renderDiff(); }
  if (selected) select(selected, false);
}
renderHeader(); renderTiles(); renderFindings(); renderTable();
selected = (D.findings[0] && D.findings[0].name) || [...D.tensors].sort((a, b) => b.count - a.count).map((t) => t.name)[0] || null;
renderAll();
$("filter").addEventListener("input", renderTable);
$("theme").addEventListener("click", () => {
  const dark = root.ownerDocument.documentElement.dataset.theme ? root.ownerDocument.documentElement.dataset.theme === "dark"
    : matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = dark ? "light" : "dark"; renderAll();
});
let resizeTimer = null;
window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(renderAll, 150); });
</script>
</body>
</html>
"""
