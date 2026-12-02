"""Turn a :class:`ModelGraph` into a laid-out view and a self-contained HTML page."""

from __future__ import annotations

import json
import math
from typing import Any, Optional

from .graph import CATEGORIES, ModelGraph, op_category
from .layout import layout

__all__ = ["build_view", "to_html", "payload"]

HEAD_H = 22.0  # node header height (op name)
ROW_H = 15.0  # height of one weight row
CW_HEAD = 7.2  # px per character, bold 11px monospace
CW_ROW = 6.3  # px per character, 10.5px monospace
MAX_ROWS = 6
PILL_H = 26.0


def shape_text(shape: Optional[list]) -> str:
    if shape is None:
        return ""
    return "⟨" + "×".join(str(s) for s in shape) + "⟩" if shape else "⟨scalar⟩"


def _row_value(t: dict) -> str:
    stats = t.get("stats") or {}
    shape = t.get("shape")
    if stats.get("preview") and stats.get("size", 99) <= 4 and len(stats["preview"]) <= 28:
        return "= " + stats["preview"].replace("\n", " ")
    return shape_text(shape)


def _tail(name: str) -> str:
    for sep in (".", "/", ":"):
        name = name.rsplit(sep, 1)[-1]
    return name.split("_")[0] if name.startswith("const_") else name


_PRIORITY = ("attention", "layer", "normalization", "pool", "activation", "quantize", "fused", "reduce", "shape")


def _groups(mg: ModelGraph) -> list[list[int]]:
    """Consecutive runs of nodes with the same (non-empty) module scope; other nodes stay single."""
    out: list[list[int]] = []
    last = None
    for k, n in enumerate(mg.nodes):
        scope = n.get("scope") or ""
        if scope and scope == last:
            out[-1].append(k)
        else:
            out.append([k])
        last = scope
    return out


def _box(title: str, rows: list[dict]) -> tuple[list[dict], float, float]:
    extra = max(0, len(rows) - MAX_ROWS)
    if extra:
        rows = rows[:MAX_ROWS - 1] + [{"k": f"+{extra + 1} more", "v": "", "t": ""}]
    w = len(title) * CW_HEAD + 24
    for r in rows:
        w = max(w, (len(r["k"]) + len(r["v"]) + 1) * CW_ROW + 18)
    h = HEAD_H + (len(rows) * ROW_H + 6 if rows else 0)
    return rows, max(w, 56.0), h


def build_view(mg: ModelGraph, modules: bool = False) -> dict:
    """Boxes for inputs, ops and outputs, edges between them, and the layout.

    With ``modules`` the ops of each module call (same ``scope``) are drawn as one box.
    """
    vis: list[dict] = []
    tensor_src: dict[str, int] = {}
    for name in mg.inputs:
        t = mg.tensors[name]
        label = t.get("display", name)
        vis.append({"kind": "input", "label": label, "tensor": name,
                    "w": max(60.0, len(label) * CW_HEAD + 30), "h": PILL_H})
        tensor_src[name] = len(vis) - 1
    node_vis: dict[int, int] = {}
    for members in (_groups(mg) if modules else [[k] for k in range(len(mg.nodes))]):
        node = mg.nodes[members[0]]
        rows, seen = [], set()
        for k in members:
            for i in mg.nodes[k]["inputs"]:
                t = mg.tensors.get(i["tensor"])
                if t is not None and t["kind"] == "initializer" and i["tensor"] not in seen:
                    seen.add(i["tensor"])
                    generic = i["label"].startswith("input") or i["label"] in ("a", "b", "x", "y")
                    use_name = len(members) > 1 or (mg.format == "axm" and generic)
                    label = _tail(i["tensor"]) if use_name else i["label"]
                    rows.append({"k": label, "v": _row_value(t), "t": i["tensor"]})
        scope = node.get("scope") or ""
        if modules and scope:
            title = node.get("module") or scope.replace("/", ".").rsplit(".", 1)[-1]
            cats = [mg.nodes[k].get("category", "math") for k in members]
            cat = op_category(node["module"]) if node.get("module") else "math"
            if cat == "math":
                cat = next((c for c in _PRIORITY if c in cats), cats[0])
            rows, w, h = _box(title, rows)
            vis.append({"kind": "group", "members": members, "scope": scope, "label": title, "cat": cat,
                        "rows": rows, "w": w, "h": h})
        else:
            rows, w, h = _box(node["op"], rows)
            vis.append({"kind": "op", "node": members[0], "label": node["op"], "cat": node.get("category", "math"),
                        "rows": rows, "w": w, "h": h})
        for k in members:
            node_vis[k] = len(vis) - 1
            for o in mg.nodes[k]["outputs"]:
                tensor_src[o["tensor"]] = len(vis) - 1
    out_vis: dict[str, int] = {}
    for name in mg.outputs:
        t = mg.tensors[name]
        label = t.get("display", name)
        vis.append({"kind": "output", "label": label, "tensor": name,
                    "w": max(60.0, len(label) * CW_HEAD + 30), "h": PILL_H})
        out_vis[name] = len(vis) - 1

    edges: list[dict] = []
    seen_edges: set[tuple[int, int, str]] = set()
    for k, node in enumerate(mg.nodes):
        for i in node["inputs"]:
            t = mg.tensors.get(i["tensor"])
            if t is None or t["kind"] == "initializer" or i["tensor"] not in tensor_src:
                continue
            key = (tensor_src[i["tensor"]], node_vis[k], i["tensor"])
            if key[0] == key[1] or key in seen_edges:  # inside one module box / duplicate
                continue
            seen_edges.add(key)
            edges.append({"s": key[0], "t": key[1], "tensor": i["tensor"]})
    for name, v in out_vis.items():
        if name in tensor_src:
            edges.append({"s": tensor_src[name], "t": v, "tensor": name})

    lay = layout([(v["w"], v["h"]) for v in vis], [(e["s"], e["t"]) for e in edges])
    for v, (cx, cy) in zip(vis, lay["nodes"]):
        v["x"], v["y"] = round(cx, 1), round(cy, 1)
        v["w"], v["h"] = round(v["w"], 1), round(v["h"], 1)
    for e, pts in zip(edges, lay["edges"]):
        e["pts"] = [[round(px, 1), round(py, 1)] for px, py in pts]
        e["label"] = shape_text(mg.tensors[e["tensor"]].get("shape"))
    return {"nodes": vis, "edges": edges, "width": round(lay["width"], 1), "height": round(lay["height"], 1),
            "crossings": lay.get("crossings", 0)}


def _clean(obj: Any) -> Any:
    """JSON-safe copy: non-finite floats become strings."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def payload(mg: ModelGraph) -> dict:
    """Everything the page needs to draw ``mg``: the model, its laid-out view and the legend."""
    has_scopes = any(n.get("scope") for n in mg.nodes)
    return _clean({"model": mg.to_dict(), "view": build_view(mg),
                   "modules": build_view(mg, modules=True) if has_scopes else None,
                   "default_modules": has_scopes and mg.format == "axm",
                   "categories": list(CATEGORIES)})


def to_json(mg: ModelGraph) -> str:
    return json.dumps(payload(mg), separators=(",", ":"), allow_nan=False)


def to_html(mg: ModelGraph, *, server: bool = False) -> str:
    """A standalone HTML page (no network access needed) showing ``mg``."""
    from ._template import TEMPLATE

    data = to_json(mg).replace("</", "<\\/").replace("<!--", "<\\!--")
    title = mg.name.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (TEMPLATE.replace("__TITLE__", title)
            .replace("__SERVER__", "true" if server else "false")
            .replace("__DATA__", data))
