"""The viewer page: one self-contained HTML file (no external assets, works offline)."""
# ruff: noqa: E501

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__ — Axyvora model viewer</title>
<style>
:root{--bg:#f5f6f8;--panel:#fff;--fg:#1c2230;--muted:#687083;--border:#d9dde4;--edge:#8a93a5;--elabel:#5d6577;
--node:#fff;--nstroke:#c3c9d3;--rowk:#3f4757;--rowv:#7a8295;--sel:#1971c2;--hlin:#1971c2;--hlout:#d9480f;
--pill:#2f3747;--pillfg:#fff;--btn:#fff;--btnh:#eef1f5;--shadow:0 1px 3px rgba(20,30,50,.12);--accent:#1971c2}
[data-theme=dark]{--bg:#14171c;--panel:#1c2028;--fg:#e2e6ee;--muted:#959db0;--border:#2d333f;--edge:#6d7689;
--elabel:#9aa3b5;--node:#232833;--nstroke:#394050;--rowk:#c8cedb;--rowv:#8f98ab;--sel:#4dabf7;--hlin:#4dabf7;
--hlout:#ff922b;--pill:#d6dbe5;--pillfg:#14171c;--btn:#232833;--btnh:#2c3240;--shadow:0 1px 3px rgba(0,0,0,.5);
--accent:#4dabf7}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--fg);
font:13px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;overflow:hidden}
#graph{position:absolute;inset:0;width:100%;height:100%;cursor:grab;touch-action:none;user-select:none}
#graph.panning{cursor:grabbing}
.mono,code,pre{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,"Liberation Mono",monospace}
#bar{position:absolute;top:10px;left:10px;display:flex;gap:6px;align-items:center;flex-wrap:wrap;
max-width:calc(100% - 20px);z-index:3}
#bar .title{font-weight:600;padding:5px 10px;background:var(--panel);border:1px solid var(--border);
border-radius:7px;box-shadow:var(--shadow);max-width:360px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
button{font:inherit;color:var(--fg);background:var(--btn);border:1px solid var(--border);border-radius:7px;
padding:4px 10px;cursor:pointer;box-shadow:var(--shadow);white-space:nowrap}
button:hover{background:var(--btnh)}button.on{border-color:var(--accent);color:var(--accent)}
button:focus-visible,input:focus-visible,a:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
#side{position:absolute;top:0;right:0;bottom:0;width:420px;max-width:92vw;background:var(--panel);
border-left:1px solid var(--border);box-shadow:-2px 0 10px rgba(0,0,0,.08);transform:translateX(105%);
transition:transform .18s ease;z-index:4;display:flex;flex-direction:column}
#side.open{transform:none}
#side header{display:flex;align-items:center;gap:8px;padding:10px 12px;border-bottom:1px solid var(--border)}
#side header .grow{flex:1;min-width:0}
#side .content{overflow:auto;padding:4px 16px 24px;flex:1}
.kicker{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
h2{margin:0;font-size:17px;word-break:break-all}
h3{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:18px 0 6px;
padding-bottom:4px;border-bottom:1px solid var(--border)}
table.kv{border-collapse:collapse;width:100%}
table.kv td{padding:3px 0;vertical-align:top;border-bottom:1px dashed var(--border)}
table.kv td:first-child{color:var(--muted);width:34%;padding-right:10px;word-break:break-word}
table.kv td:last-child{word-break:break-all}
.arg{padding:7px 0;border-bottom:1px dashed var(--border)}
.arg .an{font-weight:600}.arg .ty{color:var(--muted)}
a{color:var(--accent);text-decoration:none;cursor:pointer}a:hover{text-decoration:underline}
pre{white-space:pre-wrap;word-break:break-all;background:var(--bg);border:1px solid var(--border);border-radius:6px;
padding:8px;font-size:11.5px;margin:6px 0;max-height:260px;overflow:auto}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:4px 10px;margin:6px 0;font-size:12px}
.stats div span{display:block;color:var(--muted);font-size:10.5px;text-transform:uppercase;letter-spacing:.04em}
.hist{display:block;width:100%;height:64px;margin-top:4px}
.hist rect{fill:var(--accent);opacity:.75}
.hist text{fill:var(--muted);font-size:9.5px}
.opbar{display:grid;grid-template-columns:1fr 54px;gap:6px;align-items:center;margin:2px 0;font-size:12px}
.opbar .b{height:16px;border-radius:3px;position:relative;background:var(--bg);overflow:hidden}
.opbar .b i{position:absolute;inset:0 auto 0 0;opacity:.85}
.opbar .b em{position:absolute;left:6px;top:0;font-style:normal;font-size:11.5px;line-height:16px;
color:var(--fg);mix-blend-mode:normal}
.opbar .n{text-align:right;color:var(--muted)}
.note{background:var(--bg);border-left:3px solid var(--accent);padding:6px 9px;margin:6px 0;border-radius:4px}
#search{position:absolute;top:52px;left:10px;width:360px;max-width:calc(100% - 20px);background:var(--panel);
border:1px solid var(--border);border-radius:9px;box-shadow:0 6px 24px rgba(0,0,0,.15);z-index:5;display:none}
#search.open{display:block}
#search input{width:100%;font:inherit;color:var(--fg);background:transparent;border:0;
border-bottom:1px solid var(--border);padding:9px 12px;outline:none}
#results{max-height:50vh;overflow:auto}
#results div{padding:6px 12px;cursor:pointer;display:flex;gap:8px;align-items:baseline;border-bottom:1px solid var(--border)}
#results div:hover,#results div.cur{background:var(--btnh)}
#results .k{font-size:10px;text-transform:uppercase;color:var(--muted);min-width:44px}
#results .s{color:var(--muted);margin-left:auto;font-size:11.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#legend{position:absolute;left:10px;bottom:10px;display:flex;flex-wrap:wrap;gap:5px;max-width:60%;z-index:2}
#legend span{font-size:11px;padding:2px 8px 2px 6px;border-radius:10px;background:var(--panel);
border:1px solid var(--border);cursor:pointer;display:flex;align-items:center;gap:5px;box-shadow:var(--shadow)}
#legend span.on{border-color:var(--accent)}
#legend i{width:9px;height:9px;border-radius:2px;display:inline-block}
#status{position:absolute;right:10px;bottom:10px;font-size:11.5px;color:var(--muted);background:var(--panel);
padding:3px 9px;border-radius:7px;border:1px solid var(--border);z-index:2}
#toast{position:absolute;left:50%;top:14px;transform:translateX(-50%);background:var(--pill);color:var(--pillfg);
padding:8px 14px;border-radius:8px;z-index:9;display:none;max-width:70vw}
#drop{position:absolute;inset:0;background:rgba(25,113,194,.12);border:3px dashed var(--accent);z-index:8;
display:none;align-items:center;justify-content:center;font-size:20px;font-weight:600;color:var(--accent)}
#drop.on{display:flex}
#help{position:absolute;inset:0;display:none;align-items:center;justify-content:center;background:rgba(0,0,0,.35);z-index:10}
#help.open{display:flex}
#help>div{background:var(--panel);border-radius:10px;padding:16px 22px;min-width:320px;box-shadow:0 10px 40px rgba(0,0,0,.3)}
#help kbd{font-family:ui-monospace,Menlo,monospace;border:1px solid var(--border);border-bottom-width:2px;
border-radius:4px;padding:0 5px;margin-right:6px;background:var(--bg)}
</style>
<style id="graphcss">
.edge{fill:none;stroke:var(--edge);stroke-width:1.2}
.edge.hlin{stroke:var(--hlin);stroke-width:2.2}.edge.hlout{stroke:var(--hlout);stroke-width:2.2}
.edge.hlt{stroke:var(--sel);stroke-width:2.6}
.ehit{fill:none;stroke:transparent;stroke-width:9;cursor:pointer}
.elabel{font:10px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;fill:var(--elabel);pointer-events:none}
.noshapes .elabel{display:none}
.node{cursor:pointer}
.node .body{fill:var(--node);stroke:var(--nstroke);stroke-width:1}
.node .op{font:bold 11px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;fill:#fff;text-anchor:middle;
pointer-events:none}
.node .row{font:10.5px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;pointer-events:none}
.node .row .k{fill:var(--rowk)}.node .row .v{fill:var(--rowv)}
.node.sel .body,.node.sel .pillr,.node.sel rect.head{stroke:var(--sel);stroke-width:2.6}
.node:hover rect.head{stroke:var(--sel)}
.grp .body{stroke-dasharray:4 2}
.node:hover .body{stroke:var(--sel)}
.pillr{fill:var(--pill);stroke:var(--pill)}
.pill text{font:bold 11px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;fill:var(--pillfg);text-anchor:middle;
pointer-events:none}
.ms{font:10px ui-monospace,Menlo,monospace;fill:var(--muted);text-anchor:end;display:none}
.profile .ms{display:block}
.dim{opacity:.18}
.c-layer{fill:#3d6fa8}.c-activation{fill:#a5473d}.c-normalization{fill:#3c8466}.c-pool{fill:#55803d}
.c-attention{fill:#7b51a6}.c-shape{fill:#8a6b50}.c-reduce{fill:#a8823a}.c-quantize{fill:#a55c8d}
.c-math{fill:#5f687b}.c-logic{fill:#448585}.c-data{fill:#6f7175}.c-control{fill:#a53d5f}.c-random{fill:#6767a6}
.c-fused{fill:#c4470f}.c-io{fill:#2f3747}
</style>
</head>
<body>
<svg id="graph" role="img" aria-label="model graph">
<defs>
<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
<path d="M0,0 L10,5 L0,10 z" style="fill:var(--edge)"/></marker>
<marker id="arrowin" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
<path d="M0,0 L10,5 L0,10 z" style="fill:var(--hlin)"/></marker>
<marker id="arrowout" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
<path d="M0,0 L10,5 L0,10 z" style="fill:var(--hlout)"/></marker>
</defs>
<g id="viewport" class="axv-root"><g id="edges"></g><g id="labels"></g><g id="nodes"></g></g>
</svg>
<div id="bar">
<span class="title" id="title"></span>
<button id="b-open" hidden title="Open a model file (or drop one on the page)">Open…</button>
<button id="b-model" title="Model properties (M)">Model</button>
<button id="b-search" title="Find nodes and tensors (Ctrl/⌘+F or /)">Find</button>
<button id="b-fit" title="Fit to window (F)">Fit</button>
<button id="b-out" title="Zoom out (−)" aria-label="Zoom out">−</button>
<button id="b-in" title="Zoom in (+)" aria-label="Zoom in">+</button>
<button id="b-modules" hidden title="Draw each module call as one box, or every op (G)">Modules</button>
<button id="b-shapes" class="on" title="Show tensor shapes on edges (S)">Shapes</button>
<button id="b-profile" hidden title="Overlay per-node time (P)">Profile</button>
<button id="b-theme" title="Light / dark (T)">Theme</button>
<button id="b-svg" title="Download the graph as SVG">SVG</button>
<button id="b-png" title="Download the graph as PNG">PNG</button>
<button id="b-help" title="Keyboard shortcuts (?)" aria-label="Help">?</button>
<input type="file" id="file" hidden accept=".axm,.onnx">
</div>
<div id="search"><input id="q" placeholder="Find node, op, module or tensor…" autocomplete="off" spellcheck="false">
<div id="results"></div></div>
<aside id="side" aria-label="properties"><header><div class="grow"><div class="kicker" id="s-kicker"></div>
<h2 id="s-title"></h2></div><button id="s-close" aria-label="Close panel">✕</button></header>
<div class="content" id="s-body"></div></aside>
<div id="legend"></div><div id="status"></div><div id="toast"></div><div id="drop">Drop a .axm or .onnx file</div>
<div id="help"><div><h3 style="margin-top:0">Keyboard</h3>
<div><kbd>/</kbd><kbd>Ctrl/⌘ F</kbd> find</div><div><kbd>F</kbd> fit to window</div><div><kbd>+</kbd><kbd>−</kbd> zoom</div>
<div><kbd>M</kbd> model properties</div><div><kbd>G</kbd> modules / ops view</div><div><kbd>S</kbd> toggle shapes</div><div><kbd>P</kbd> toggle profile</div>
<div><kbd>T</kbd> theme</div><div><kbd>Esc</kbd> close / clear selection</div>
<h3>Mouse</h3><div>Drag to pan · wheel or pinch to zoom · click a node or edge for details</div></div></div>
<script type="application/json" id="axv-data">__DATA__</script>
<script>
"use strict";
const SERVER = __SERVER__;
const $ = s => document.querySelector(s);
const svg = $("#graph"), vp = $("#viewport"), gE = $("#edges"), gL = $("#labels"), gN = $("#nodes");
const NS = "http://www.w3.org/2000/svg";
const HEAD = 22, ROW = 15;
let M = null, V = null, nodeVis = {}, edgeEls = [], nodeEls = [], profMax = 0;
const st = {k: 1, x: 0, y: 0, shapes: true, profile: false, sel: null, cat: null, modules: false};

function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function esc(s) {
  return String(s == null ? "" : s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
}
function fmtNum(v) {
  if (typeof v !== "number") return esc(v);
  if (Number.isInteger(v) && Math.abs(v) < 1e15) return v.toLocaleString("en-US");
  const a = Math.abs(v);
  return (a !== 0 && (a < 1e-3 || a >= 1e6)) ? v.toExponential(4) : (+v.toPrecision(6)).toString();
}
function fmtBytes(b) {
  return b >= 1e9 ? (b / 1e9).toFixed(2) + " GB" : b >= 1e6 ? (b / 1e6).toFixed(2) + " MB" : b >= 1e3 ? (b / 1e3).toFixed(1) + " kB" : b + " B";
}
function shapeText(s) { return s == null ? "?" : "[" + s.join(", ") + "]"; }
function typeText(t) { return t ? ((t.dtype || "?") + " " + shapeText(t.shape)) : "?"; }
function toast(msg, ms) {
  const t = $("#toast"); t.textContent = msg; t.style.display = "block";
  clearTimeout(toast._h); toast._h = setTimeout(() => t.style.display = "none", ms || 3500);
}

// B-spline through the route points (like d3.curveBasis)
function pathD(p) {
  const n = p.length;
  if (n < 2) return "";
  if (n === 2) return `M${p[0][0]},${p[0][1]}L${p[1][0]},${p[1][1]}`;
  let d = `M${p[0][0]},${p[0][1]}L${(5 * p[0][0] + p[1][0]) / 6},${(5 * p[0][1] + p[1][1]) / 6}`;
  for (let i = 1; i < n - 1; i++) {
    const [x0, y0] = p[i - 1], [x1, y1] = p[i], [x2, y2] = p[i + 1];
    d += `C${(2 * x0 + x1) / 3},${(2 * y0 + y1) / 3} ${(x0 + 2 * x1) / 3},${(y0 + 2 * y1) / 3} ${(x0 + 4 * x1 + x2) / 6},${(y0 + 4 * y1 + y2) / 6}`;
  }
  const a = p[n - 2], b = p[n - 1];
  d += `C${(2 * a[0] + b[0]) / 3},${(2 * a[1] + b[1]) / 3} ${(a[0] + 2 * b[0]) / 3},${(a[1] + 2 * b[1]) / 3} ${b[0]},${b[1]}`;
  return d;
}

function render() {
  gE.textContent = ""; gL.textContent = ""; gN.textContent = "";
  edgeEls = []; nodeEls = []; nodeVis = {};
  profMax = 0;
  for (const n of M.nodes) if (n.profile_ms > profMax) profMax = n.profile_ms;
  $("#b-profile").hidden = !(profMax > 0);
  const labelled = new Set();
  V.edges.forEach((e, i) => {
    if (!e.pts || e.pts.length < 2) return;
    const d = pathD(e.pts);
    const p = el("path", {d, class: "edge", "marker-end": "url(#arrow)"}, gE);
    const hit = el("path", {d, class: "ehit"}, gE);
    hit.dataset.e = i;
    el("title", {}, hit).textContent = (M.tensors[e.tensor] && M.tensors[e.tensor].display || e.tensor) + "  " + typeText(M.tensors[e.tensor]);
    edgeEls.push(p);
    const key = e.s + "|" + e.tensor;
    if (e.label && !labelled.has(key)) {
      labelled.add(key);
      const t = el("text", {class: "elabel", x: e.pts[0][0] + 5, y: e.pts[0][1] + 12}, gL);
      t.textContent = e.label;
    }
  });
  V.nodes.forEach((v, i) => {
    const g = el("g", {class: "node " + (v.kind === "input" || v.kind === "output" ? "pill" : "opn"), transform: `translate(${v.x - v.w / 2},${v.y - v.h / 2})`}, gN);
    g.dataset.v = i;
    nodeEls.push(g);
    if (v.kind === "input" || v.kind === "output") {
      el("rect", {class: "pillr", width: v.w, height: v.h, rx: v.h / 2}, g);
      const t = el("text", {x: v.w / 2, y: v.h / 2 + 4}, g); t.textContent = v.label;
      const tt = M.tensors[v.tensor];
      el("title", {}, g).textContent = (v.kind === "input" ? "input " : "output ") + v.label + "  " + typeText(tt);
      return;
    }
    const grp = v.kind === "group";
    if (grp) { for (const k of v.members) nodeVis[k] = i; g.classList.add("grp"); } else nodeVis[v.node] = i;
    const n = grp ? null : M.nodes[v.node];
    v.ms = grp ? v.members.reduce((a, k) => a + (M.nodes[k].profile_ms || 0), 0) : n.profile_ms;
    if (grp && !v.members.some(k => M.nodes[k].profile_ms != null)) v.ms = null;
    const w = v.w, h = v.h, r = 5;
    if (v.rows.length) {
      el("rect", {class: "body", width: w, height: h, rx: r}, g);
      el("path", {class: "head c-" + v.cat, d: `M0,${HEAD}V${r}A${r},${r} 0 0 1 ${r},0H${w - r}A${r},${r} 0 0 1 ${w},${r}V${HEAD}Z`}, g);
      v.rows.forEach((row, j) => {
        const t = el("text", {class: "row", x: 9, y: HEAD + 4 + (j + 1) * ROW - 3.5}, g);
        const k = el("tspan", {class: "k"}, t); k.textContent = row.k;
        if (row.v) { const vv = el("tspan", {class: "v"}, t); vv.textContent = " " + row.v; }
      });
    } else {
      el("rect", {class: "head c-" + v.cat, width: w, height: h, rx: r}, g);
    }
    const t = el("text", {class: "op", x: w / 2, y: 15}, g); t.textContent = v.label;
    if (v.ms != null) {
      const ms = el("text", {class: "ms", x: w, y: -4}, g); ms.textContent = v.ms.toFixed(3) + " ms";
    }
    el("title", {}, g).textContent = grp ? `${v.scope}  (${v.label}, ${v.members.length} ops)` :
      n.op + (n.module ? "  (" + n.scope + ": " + n.module + ")" : (n.name && n.name !== n.op ? "  " + n.name : ""));
  });
  applyProfile();
  legend();
  const np = M.parameters;
  $("#status").textContent = `${M.nodes.length.toLocaleString("en-US")} nodes · ${np.toLocaleString("en-US")} weight values · ${M.properties.format || M.format}`;
  $("#title").textContent = M.name;
  document.title = M.name + " — Axyvora model viewer";
}

function applyProfile() {
  vp.classList.toggle("profile", st.profile);
  $("#b-profile").classList.toggle("on", st.profile);
  V.nodes.forEach((v, i) => {
    if (v.kind !== "op" && v.kind !== "group") return;
    const head = nodeEls[i].querySelector(".head");
    const ms = v.ms;
    if (st.profile && ms != null && profMax > 0) {
      const h = Math.sqrt(ms / profMax);
      head.style.fill = `hsl(${Math.round(48 - 48 * h)},${Math.round(70 + 25 * h)}%,${Math.round(58 - 18 * h)}%)`;
    } else head.style.fill = "";
  });
}

function legend() {
  const counts = {};
  for (const n of M.nodes) counts[n.category] = (counts[n.category] || 0) + 1;
  const lg = $("#legend"); lg.textContent = "";
  const tmp = el("rect", {}, gN);
  for (const c of DATA0.categories) {
    if (!counts[c]) continue;
    const s = document.createElement("span");
    tmp.setAttribute("class", "c-" + c);
    s.innerHTML = `<i style="background:${getComputedStyle(tmp).fill}"></i>${esc(c)} ${counts[c]}`;
    s.title = "Highlight " + c + " ops";
    s.onclick = () => { st.cat = st.cat === c ? null : c; highlightCat(); };
    s.dataset.c = c;
    lg.appendChild(s);
  }
  tmp.remove();
}
function highlightCat() {
  V.nodes.forEach((v, i) => nodeEls[i].classList.toggle("dim", !!st.cat && (v.kind === "input" || v.kind === "output" || (v.kind === "op" ? v.cat !== st.cat : !v.members.some(k => M.nodes[k].category === st.cat)))));
  for (const s of document.querySelectorAll("#legend span")) s.classList.toggle("on", s.dataset.c === st.cat);
}

// ---- view transform -------------------------------------------------------
function apply() { vp.setAttribute("transform", `translate(${st.x},${st.y}) scale(${st.k})`); }
function fit(readable) {
  const r = svg.getBoundingClientRect(), pad = 30, top = 50;
  let k = Math.min(1.5, (r.width - 2 * pad) / V.width, (r.height - top - pad) / V.height);
  if (readable && k < 0.55) {  // large graph: fit the width (at most 100%) and start at the top, like a document
    k = Math.min(1, (r.width - 2 * pad) / V.width);
    st.k = Math.max(k, 0.02); st.x = (r.width - V.width * st.k) / 2; st.y = top; apply(); return;
  }
  st.k = Math.max(k, 0.02);
  st.x = (r.width - V.width * st.k) / 2;
  st.y = top + Math.max(0, (r.height - top - pad - V.height * st.k) / 2);
  apply();
}
function zoomAt(f, cx, cy) {
  const k = Math.min(8, Math.max(0.02, st.k * f));
  st.x = cx - (cx - st.x) * (k / st.k); st.y = cy - (cy - st.y) * (k / st.k); st.k = k; apply();
}
function zoomBy(f) { const r = svg.getBoundingClientRect(); zoomAt(f, r.width / 2, r.height / 2); }
function centerOn(vi) {
  const v = V.nodes[vi], r = svg.getBoundingClientRect();
  if (st.k < 0.8) st.k = 1;
  const right = $("#side").classList.contains("open") ? $("#side").offsetWidth : 0;
  st.x = (r.width - right) / 2 - v.x * st.k; st.y = r.height / 2 - v.y * st.k; apply();
}

let drag = null;
svg.addEventListener("pointerdown", e => {
  if (e.button !== 0) return;
  drag = {x: e.clientX, y: e.clientY, sx: st.x, sy: st.y, moved: false, target: e.target};
  svg.setPointerCapture(e.pointerId);
});
svg.addEventListener("pointermove", e => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  if (!drag.moved && Math.abs(dx) + Math.abs(dy) > 3) { drag.moved = true; svg.classList.add("panning"); }
  if (drag.moved) { st.x = drag.sx + dx; st.y = drag.sy + dy; apply(); }
});
svg.addEventListener("pointerup", e => {
  if (!drag) return;
  const d = drag; drag = null; svg.classList.remove("panning");
  if (d.moved) return;
  const g = d.target.closest && d.target.closest("[data-v]");
  const h = d.target.closest && d.target.closest("[data-e]");
  if (g) selectVis(+g.dataset.v);
  else if (h) selectTensor(V.edges[+h.dataset.e].tensor);
  else clearSel();
});
svg.addEventListener("wheel", e => {
  e.preventDefault();
  const r = svg.getBoundingClientRect();
  zoomAt(Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0018)), e.clientX - r.left, e.clientY - r.top);
}, {passive: false});

// ---- selection & sidebar --------------------------------------------------
function clearHL() {
  for (const p of edgeEls) { p.classList.remove("hlin", "hlout", "hlt"); p.setAttribute("marker-end", "url(#arrow)"); }
  for (const g of nodeEls) g.classList.remove("sel");
}
function clearSel() { clearHL(); st.sel = null; closeSide(); }
function hlEdge(i, cls) {
  const p = edgeEls[i]; if (!p) return;
  p.classList.add(cls);
  p.setAttribute("marker-end", cls === "hlout" ? "url(#arrowout)" : "url(#arrowin)");
}
function selectVis(vi) {
  clearHL();
  st.sel = vi;
  nodeEls[vi].classList.add("sel");
  V.edges.forEach((e, i) => { if (e.t === vi) hlEdge(i, "hlin"); else if (e.s === vi) hlEdge(i, "hlout"); });
  const v = V.nodes[vi];
  if (v.kind === "op") showNode(v.node); else if (v.kind === "group") showGroup(vi); else showTensor(v.tensor);
}
function selectNode(k, center, flat) {
  if (flat && st.modules) setModules(false);
  const vi = nodeVis[k]; if (vi == null) return;
  selectVis(vi);
  if (center) centerOn(vi);
  if (V.nodes[vi].kind === "group") showNode(k, vi);
}
function selectTensor(name, center) {
  clearHL();
  V.edges.forEach((e, i) => { if (e.tensor === name) hlEdge(i, "hlt"); });
  showTensor(name);
  if (center) {
    const t = M.tensors[name];
    let vi = t && t.producer != null ? nodeVis[t.producer] : null;
    if (vi == null) vi = V.nodes.findIndex(v => v.tensor === name);
    if ((vi == null || vi < 0) && t && t.consumers.length) vi = nodeVis[t.consumers[0]];
    if (vi != null && vi >= 0) centerOn(vi);
  }
}
function openSide(kicker, title, html) {
  $("#s-kicker").textContent = kicker; $("#s-title").textContent = title; $("#s-body").innerHTML = html;
  $("#side").classList.add("open"); $("#s-body").scrollTop = 0;
}
function closeSide() { $("#side").classList.remove("open"); }
function kv(rows) {
  return '<table class="kv">' + rows.filter(r => r && r[1] !== undefined && r[1] !== "").map(r => `<tr><td>${esc(r[0])}</td><td>${r[2] ? r[1] : esc(r[1])}</td></tr>`).join("") + "</table>";
}
function tlink(name) {
  const t = M.tensors[name];
  return `<a data-tensor="${esc(name)}" class="mono">${esc(t && t.display || name)}</a>`;
}
function nlink(k) { const n = M.nodes[k]; return `<a data-node="${k}">${esc(n.op)}</a> <span class="ty mono">${esc(n.name)}</span>`; }
function histSvg(h) {
  const W = 360, H = 64, n = h.counts.length, mx = Math.max(...h.counts) || 1, bw = W / n;
  let s = `<svg class="hist" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">`;
  h.counts.forEach((c, i) => { const bh = c ? Math.max(1, (H - 14) * c / mx) : 0; s += `<rect x="${i * bw + .5}" y="${H - 12 - bh}" width="${bw - 1}" height="${bh}"><title>${c}</title></rect>`; });
  s += `<text x="0" y="${H - 1}">${esc(fmtNum(h.lo))}</text><text x="${W}" y="${H - 1}" text-anchor="end">${esc(fmtNum(h.hi))}</text></svg>`;
  return s;
}
function statsHtml(stx) {
  if (!stx) return "";
  let s = '<div class="stats">';
  for (const [k, l] of [["min", "min"], ["max", "max"], ["mean", "mean"], ["std", "std"], ["zeros", "zeros"], ["size", "values"]]) {
    if (stx[k] == null) continue;
    const v = k === "zeros" ? (100 * stx[k]).toFixed(1) + "%" : fmtNum(stx[k]);
    s += `<div><span>${l}</span>${esc(v)}</div>`;
  }
  if (stx.nbytes != null) s += `<div><span>bytes</span>${fmtBytes(stx.nbytes)}</div>`;
  if (stx.non_finite) s += `<div><span>non-finite</span>${stx.non_finite}</div>`;
  s += "</div>";
  if (stx.hist) s += histSvg(stx.hist);
  if (stx.preview) s += `<details><summary>values</summary><pre>${esc(stx.preview)}</pre></details>`;
  if (stx.error) s += `<div class="note">${esc(stx.error)}</div>`;
  return s;
}
function argHtml(a, dir) {
  const t = M.tensors[a.tensor] || {};
  let s = `<div class="arg"><span class="an">${esc(a.label)}</span> ${tlink(a.tensor)} <span class="ty mono">${esc(typeText(t))}</span>`;
  if (t.kind === "initializer") s += ` <span class="ty">· weight</span>` + statsHtml(t.stats);
  else if (dir === "in" && t.producer != null) s += `<div class="ty">from ${nlink(t.producer)}</div>`;
  else if (dir === "in" && t.kind === "input") s += `<div class="ty">graph input</div>`;
  if (dir === "out") {
    const c = t.consumers || [];
    if (c.length) s += `<div class="ty">to ${c.slice(0, 8).map(nlink).join(", ")}${c.length > 8 ? ` +${c.length - 8} more` : ""}</div>`;
    if (t.is_output) s += `<div class="ty">graph output</div>`;
  }
  return s + "</div>";
}
function showNode(k, inGroup) {
  const n = M.nodes[k];
  let h = "<h3>Node</h3>" + kv([
    ["type", n.op + (n.domain ? "  (" + n.domain + ")" : "")], ["category", n.category],
    ["name", n.name], ["module", n.scope ? n.scope + (n.module ? "  (" + n.module + ")" : "") : ""],
    ["time", n.profile_ms != null ? n.profile_ms.toFixed(4) + " ms" + (profMax ? "  (" + (100 * n.profile_ms / M.nodes.reduce((a, b) => a + (b.profile_ms || 0), 0)).toFixed(1) + "% of the run)" : "") : ""],
  ]);
  const attrs = Object.entries(n.attrs || {});
  if (attrs.length) h += "<h3>Attributes</h3>" + kv(attrs.map(([a, b]) => [a, `<code>${esc(b)}</code>`, true]));
  if (n.inputs.length) h += "<h3>Inputs</h3>" + n.inputs.map(a => argHtml(a, "in")).join("");
  if (n.outputs.length) h += "<h3>Outputs</h3>" + n.outputs.map(a => argHtml(a, "out")).join("");
  if (n.doc) h += `<h3>Documentation</h3><pre>${esc(n.doc)}</pre>`;
  if (inGroup != null) h = `<div class="note">Part of module <a data-vis="${inGroup}">${esc(V.nodes[inGroup].scope)}</a> · <a data-node="${k}" data-flat="1">show in the op graph</a></div>` + h;
  openSide(n.category + " op", n.op, h);
}
function showGroup(vi) {
  const v = V.nodes[vi], mem = new Set(v.members);
  const ins = [], outs = [], wts = [], seen = new Set();
  for (const k of v.members) {
    for (const a of M.nodes[k].inputs) {
      const t = M.tensors[a.tensor]; if (!t || seen.has(a.tensor)) continue;
      if (t.kind === "initializer") { seen.add(a.tensor); wts.push(a); }
      else if (t.producer == null || !mem.has(t.producer)) { seen.add(a.tensor); ins.push(a); }
    }
    for (const a of M.nodes[k].outputs) {
      const t = M.tensors[a.tensor]; if (!t) continue;
      if (t.is_output || (t.consumers || []).some(c => !mem.has(c))) outs.push(a);
    }
  }
  const n0 = M.nodes[v.members[0]];
  let h = "<h3>Module</h3>" + kv([["path", v.scope], ["type", n0.module || ""], ["ops", String(v.members.length)],
    ["time", v.ms != null ? v.ms.toFixed(4) + " ms" : ""]]);
  h += `<h3>Ops (${v.members.length})</h3>` + v.members.map(k => `<div class="arg"><a data-node="${k}" data-ingroup="${vi}">${esc(M.nodes[k].op)}</a> <span class="ty mono">${esc(typeText(M.tensors[(M.nodes[k].outputs[0] || {}).tensor]))}</span>${M.nodes[k].profile_ms != null ? ` <span class="ty">${M.nodes[k].profile_ms.toFixed(4)} ms</span>` : ""}</div>`).join("");
  if (ins.length) h += "<h3>Inputs</h3>" + ins.map(a => argHtml(a, "in")).join("");
  if (wts.length) h += `<h3>Weights (${wts.length})</h3>` + wts.map(a => argHtml({label: a.tensor.split(/[./]/).pop(), tensor: a.tensor}, "in")).join("");
  if (outs.length) h += "<h3>Outputs</h3>" + outs.map(a => argHtml(a, "out")).join("");
  openSide("module", v.label, h);
}
function showTensor(name) {
  const t = M.tensors[name];
  if (!t) return;
  const kind = t.is_output ? "graph output" : t.kind === "input" ? "graph input" : t.kind === "initializer" ? "weight / constant" : "intermediate value";
  let h = "<h3>Tensor</h3>" + kv([["name", name], ["kind", kind], ["dtype", t.dtype || "?"], ["shape", shapeText(t.shape)],
    ["produced by", t.producer != null ? nlink(t.producer) : "", true]]);
  if (t.consumers && t.consumers.length) h += `<h3>Consumers (${t.consumers.length})</h3>` + t.consumers.slice(0, 100).map(c => `<div class="arg">${nlink(c)}</div>`).join("");
  if (t.stats) h += "<h3>Values</h3>" + statsHtml(t.stats);
  openSide("tensor", t.display || name, h);
}
function showModel() {
  clearHL();
  const p = M.properties, rows = [];
  for (const [k, v] of Object.entries(p)) if (typeof v !== "object") rows.push([k, String(v)]);
  let h = "<h3>Model</h3>" + kv(rows);
  h += "<h3>Inputs</h3>" + M.inputs.map(n => `<div class="arg">${tlink(n)} <span class="ty mono">${esc(typeText(M.tensors[n]))}</span></div>`).join("");
  h += "<h3>Outputs</h3>" + M.outputs.map(n => `<div class="arg">${tlink(n)} <span class="ty mono">${esc(typeText(M.tensors[n]))}</span></div>`).join("");
  const meta = Object.entries(M.metadata || {});
  if (meta.length) h += "<h3>Metadata</h3>" + kv(meta.map(([k, v]) => [k, `<code>${esc(typeof v === "string" ? v : JSON.stringify(v))}</code>`, true]));
  let wbytes = 0, nw = 0;
  for (const t of Object.values(M.tensors)) if (t.kind === "initializer" && t.stats) { wbytes += t.stats.nbytes || 0; nw++; }
  h += "<h3>Statistics</h3>" + kv([["nodes", M.nodes.length.toLocaleString("en-US")], ["weight values", M.parameters.toLocaleString("en-US")],
    ["weight tensors", nw + "  (" + fmtBytes(wbytes) + ")"], ["edge crossings", String(V.crossings)]]);
  const ops = Object.entries(M.op_counts), mx = ops.length ? ops[0][1] : 1;
  const tmp = el("rect", {}, gN);
  h += `<h3>Operators (${ops.length})</h3>` + ops.map(([op, c]) => {
    tmp.setAttribute("class", "c-" + (M.nodes.find(n => n.op === op) || {}).category);
    return `<div class="opbar"><div class="b"><i style="width:${(100 * c / mx).toFixed(1)}%;background:${getComputedStyle(tmp).fill}"></i><em class="mono">${esc(op)}</em></div><div class="n">${c}</div></div>`;
  }).join("");
  tmp.remove();
  for (const [k, v] of Object.entries(p)) if (v && typeof v === "object") h += `<h3>${esc(k)}</h3><pre>${esc(JSON.stringify(v, null, 1))}</pre>`;
  if (M.notes && M.notes.length) h += "<h3>Notes</h3>" + M.notes.map(n => `<div class="note">${esc(n)}</div>`).join("");
  openSide(M.format === "onnx" ? "ONNX model" : "Axyvora model", M.name, h);
}
$("#s-body").addEventListener("click", e => {
  const a = e.target.closest("a"); if (!a) return;
  e.preventDefault();
  if (a.dataset.ingroup != null) showNode(+a.dataset.node, +a.dataset.ingroup);
  else if (a.dataset.node != null) selectNode(+a.dataset.node, true, !!a.dataset.flat);
  else if (a.dataset.vis != null) { selectVis(+a.dataset.vis); centerOn(+a.dataset.vis); }
  else if (a.dataset.tensor != null) selectTensor(a.dataset.tensor, true);
});
$("#s-close").onclick = clearSel;

// ---- search ---------------------------------------------------------------
let results = [], cur = 0;
function openSearch() { $("#search").classList.add("open"); const q = $("#q"); q.focus(); q.select(); doSearch(); }
function closeSearch() { $("#search").classList.remove("open"); }
function doSearch() {
  const q = $("#q").value.trim().toLowerCase(), box = $("#results");
  results = []; cur = 0;
  if (q) {
    M.nodes.forEach((n, k) => {
      const hay = (n.op + " " + n.name + " " + (n.scope || "") + " " + (n.module || "")).toLowerCase();
      if (hay.includes(q)) results.push({kind: "node", k, a: n.op, b: n.scope ? n.scope + (n.module ? " · " + n.module : "") : n.name});
    });
    for (const [name, t] of Object.entries(M.tensors)) {
      if (results.length > 300) break;
      const disp = t.display || name;
      if (name.toLowerCase().includes(q) || disp.toLowerCase().includes(q)) results.push({kind: t.kind === "initializer" ? "weight" : "tensor", name, a: disp, b: typeText(t)});
    }
  }
  box.innerHTML = results.slice(0, 200).map((r, i) => `<div data-i="${i}" class="${i === 0 ? "cur" : ""}"><span class="k">${r.kind}</span><span class="mono">${esc(r.a)}</span><span class="s">${esc(r.b)}</span></div>`).join("") +
    (q && !results.length ? '<div style="cursor:default"><span class="s">no matches</span></div>' : "") +
    (results.length > 200 ? `<div style="cursor:default"><span class="s">${results.length - 200} more…</span></div>` : "");
}
function pick(i) {
  const r = results[i]; if (!r) return;
  if (r.kind === "node") selectNode(r.k, true); else selectTensor(r.name, true);
}
$("#q").addEventListener("input", doSearch);
$("#q").addEventListener("keydown", e => {
  const rows = $("#results").querySelectorAll("[data-i]");
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    if (!rows.length) return;
    cur = (cur + (e.key === "ArrowDown" ? 1 : -1) + rows.length) % rows.length;
    rows.forEach((r, i) => r.classList.toggle("cur", i === cur)); rows[cur].scrollIntoView({block: "nearest"});
  } else if (e.key === "Enter") { e.preventDefault(); pick(cur); }
  else if (e.key === "Escape") { closeSearch(); }
});
$("#results").addEventListener("click", e => { const d = e.target.closest("[data-i]"); if (d) { cur = +d.dataset.i; pick(cur); } });

// ---- export ---------------------------------------------------------------
const VARS = ["--edge", "--elabel", "--node", "--nstroke", "--rowk", "--rowv", "--sel", "--hlin", "--hlout", "--pill", "--pillfg", "--muted", "--bg"];
function svgString() {
  const cs = getComputedStyle(document.documentElement);
  const vars = VARS.map(v => `${v}:${cs.getPropertyValue(v).trim()}`).join(";");
  const clone = vp.cloneNode(true);
  clone.removeAttribute("transform");
  clone.removeAttribute("id");
  if (!st.shapes) clone.classList.add("noshapes");
  for (const t of clone.querySelectorAll("title")) t.remove();
  for (const n of clone.querySelectorAll(".dim,.sel")) n.classList.remove("dim", "sel");
  const W = Math.ceil(V.width), H = Math.ceil(V.height);
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" style="${vars}">` +
    `<style>${$("#graphcss").textContent}</style>${svg.querySelector("defs").outerHTML}` +
    `<rect width="100%" height="100%" fill="${cs.getPropertyValue("--bg").trim()}"/>${clone.outerHTML}</svg>`;
}
function download(blob, name) {
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name;
  document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
function baseName() { return (M.name || "model").replace(/\.[^.]+$/, ""); }
$("#b-svg").onclick = () => download(new Blob([svgString()], {type: "image/svg+xml"}), baseName() + ".svg");
$("#b-png").onclick = () => {
  const s = svgString(), img = new Image();
  const scale = Math.min(2, 16000 / Math.max(V.width, V.height), Math.sqrt(1.2e8 / (V.width * V.height)));
  img.onload = () => {
    const c = document.createElement("canvas");
    c.width = Math.ceil(V.width * scale); c.height = Math.ceil(V.height * scale);
    const ctx = c.getContext("2d"); ctx.scale(scale, scale); ctx.drawImage(img, 0, 0);
    c.toBlob(b => b ? download(b, baseName() + ".png") : toast("The graph is too large for a PNG; use SVG."), "image/png");
  };
  img.onerror = () => toast("PNG export failed; use SVG.");
  img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(s);
};

// ---- open files (when served by `axyvora view`) -----------------------------
async function openFile(f) {
  if (!SERVER) { toast("This page is a static export: run `axyvora view <model>` to open other files.", 5000); return; }
  toast("Loading " + f.name + "…", 60000);
  try {
    const r = await fetch("api/open?name=" + encodeURIComponent(f.name), {method: "POST", body: f});
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    load(j); toast("Opened " + f.name, 1500);
  } catch (err) { toast("Could not open " + f.name + ": " + err.message, 7000); }
}
if (SERVER) { $("#b-open").hidden = false; $("#b-open").onclick = () => $("#file").click(); }
$("#file").onchange = e => { if (e.target.files[0]) openFile(e.target.files[0]); e.target.value = ""; };
let dragDepth = 0;
window.addEventListener("dragenter", e => { if (e.dataTransfer && [...e.dataTransfer.types].includes("Files")) { e.preventDefault(); dragDepth++; $("#drop").classList.add("on"); } });
window.addEventListener("dragover", e => e.preventDefault());
window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; $("#drop").classList.remove("on"); } });
window.addEventListener("drop", e => { e.preventDefault(); dragDepth = 0; $("#drop").classList.remove("on"); const f = e.dataTransfer.files[0]; if (f) openFile(f); });

// ---- toolbar & keyboard -----------------------------------------------------
function setShapes(on) { st.shapes = on; vp.classList.toggle("noshapes", !on); $("#b-shapes").classList.toggle("on", on); }
function setTheme(t) { document.documentElement.dataset.theme = t; try { localStorage.setItem("axv-theme", t); } catch (e) {} if (M) legend(); }
$("#b-model").onclick = showModel; $("#b-search").onclick = openSearch; $("#b-fit").onclick = () => fit(false);
$("#b-in").onclick = () => zoomBy(1.25); $("#b-out").onclick = () => zoomBy(0.8);
$("#b-shapes").onclick = () => setShapes(!st.shapes);
$("#b-modules").onclick = () => setModules(!st.modules);
$("#b-profile").onclick = () => { st.profile = !st.profile; applyProfile(); };
$("#b-theme").onclick = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
$("#b-help").onclick = () => $("#help").classList.toggle("open");
$("#help").onclick = () => $("#help").classList.remove("open");
document.addEventListener("keydown", e => {
  const typing = e.target.tagName === "INPUT";
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "f") { e.preventDefault(); openSearch(); return; }
  if (e.key === "Escape") { closeSearch(); clearSel(); st.cat = null; highlightCat(); $("#help").classList.remove("open"); return; }
  if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key;
  if (k === "/") { e.preventDefault(); openSearch(); }
  else if (k === "f" || k === "F") fit(false);
  else if ((k === "g" || k === "G") && DATA0.modules) setModules(!st.modules);
  else if (k === "+" || k === "=") zoomBy(1.25);
  else if (k === "-" || k === "_") zoomBy(0.8);
  else if (k === "m" || k === "M") showModel();
  else if (k === "s" || k === "S") setShapes(!st.shapes);
  else if ((k === "p" || k === "P") && profMax > 0) { st.profile = !st.profile; applyProfile(); }
  else if (k === "t" || k === "T") $("#b-theme").click();
  else if (k === "?") $("#help").classList.toggle("open");
});
window.addEventListener("resize", () => { if (V) fit(true); });

let DATA0 = null;
function setModules(on, keepView) {
  st.modules = !!on && !!DATA0.modules;
  V = st.modules ? DATA0.modules : DATA0.view;
  $("#b-modules").classList.toggle("on", st.modules);
  $("#b-modules").textContent = st.modules ? "Modules" : "Ops";
  clearSel(); render(); setShapes(st.shapes); highlightCat();
  if (!keepView) fit(true);
}
function load(data) {
  DATA0 = data; M = data.model; st.sel = null; st.cat = null; st.profile = false;
  $("#b-modules").hidden = !data.modules;
  closeSide(); closeSearch(); setModules(data.default_modules);
}
// ---- self-test (open the page with #selftest; used by the test-suite with a headless browser) ----
const ERRORS = [];
window.addEventListener("error", e => ERRORS.push(String(e.message)));
function selfTest() {
  const out = {errors: ERRORS};
  try {
    out.nodes = V.nodes.length; out.edges = V.edges.length; out.modules = st.modules;
    const opi = V.nodes.findIndex(v => v.kind === "op" || v.kind === "group");
    if (opi >= 0) { selectVis(opi); out.side = $("#s-title").textContent; }
    showModel(); out.model_sections = $("#s-body").querySelectorAll("h3").length;
    const tname = V.edges.length ? V.edges[0].tensor : M.inputs[0];
    selectTensor(tname, true); out.tensor = $("#s-title").textContent;
    $("#q").value = M.nodes.length ? M.nodes[0].op : ""; doSearch(); out.search = results.length; pick(0);
    if (DATA0.modules) {
      setModules(!st.modules); out.other_view_nodes = V.nodes.length;
      V.nodes.forEach((v, i) => { if (v.kind === "group") showGroup(i); });
      setModules(!st.modules);
    }
    out.svg_bytes = svgString().length;
    if (profMax > 0) { st.profile = true; applyProfile(); out.profile = true; }
    M.nodes.forEach((n, k) => showNode(k));
    Object.keys(M.tensors).forEach(showTensor);
    out.panels = M.nodes.length + Object.keys(M.tensors).length;
    setShapes(false); setShapes(true); setTheme("dark"); setTheme("light"); fit(false); zoomBy(1.25);
    out.ok = ERRORS.length === 0;
  } catch (e) { ERRORS.push(String(e && e.stack || e)); out.ok = false; }
  const pre = document.createElement("pre"); pre.id = "selftest"; pre.hidden = true;
  pre.textContent = JSON.stringify(out); document.body.appendChild(pre);
}

(function init() {
  let theme = null;
  try { theme = localStorage.getItem("axv-theme"); } catch (e) {}
  if (!theme) theme = window.matchMedia && matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  document.documentElement.dataset.theme = theme;
  load(JSON.parse($("#axv-data").textContent));
  if (location.hash === "#selftest") selfTest();
})();
</script>
</body>
</html>
"""
