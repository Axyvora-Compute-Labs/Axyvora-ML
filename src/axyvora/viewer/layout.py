"""Layered (Sugiyama-style) layout of a directed acyclic graph, top to bottom.

1. *Layering*: longest path from the sources, then every node is pulled down next to
   its earliest consumer (so graph inputs and weights sit just above where they are used).
2. Edges spanning several layers get chains of dummy nodes.
3. *Ordering*: barycenter sweeps up and down, keeping the order with the fewest crossings.
4. *Coordinates*: alternating sweeps place each node at the weighted mean of its
   neighbours, solved per layer as an order-preserving least-squares problem with
   minimum separations (pool-adjacent-violators), which keeps long edges straight.
5. Edges are routed through their dummy nodes; the renderer draws them as B-splines.

Everything is pure Python/NumPy-free so it also runs in the runtime-only package.
"""

from __future__ import annotations

from typing import Sequence

__all__ = ["layout"]


def _pav(desired: list[float], weights: list[float], offsets: list[float]) -> list[float]:
    """Minimise sum w_i (x_i - d_i)^2 subject to x_{i+1} - x_i >= offsets_{i+1} - offsets_i."""
    # substitute y_i = x_i - offsets_i: then y must be non-decreasing (isotonic regression)
    blocks: list[list[float]] = []  # [weighted sum, weight, count]
    for d, w, o in zip(desired, weights, offsets):
        blocks.append([(d - o) * w, w, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s, ww, c = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += ww
            blocks[-1][2] += c
    out: list[float] = []
    for s, w, c in blocks:
        out.extend([s / w] * c)
    return [y + o for y, o in zip(out, offsets)]


def _crossings(upper_pos: dict[int, int], lower_pos: dict[int, int], edges: list[tuple[int, int]]) -> int:
    """Number of crossings between two adjacent layers (inversion count with a Fenwick tree)."""
    if len(edges) < 2:
        return 0
    seq = sorted(((upper_pos[u], lower_pos[v]) for u, v in edges))
    n = max(lower_pos.values()) + 2
    tree = [0] * (n + 1)
    total = 0
    for count, (_, v) in enumerate(seq):
        i = v + 1
        le = 0
        while i > 0:  # how many seen so far are <= v
            le += tree[i]
            i -= i & -i
        total += count - le
        i = v + 1
        while i <= n:
            tree[i] += 1
            i += i & -i
    return total


def layout(sizes: Sequence[tuple[float, float]], edges: Sequence[tuple[int, int]], *, ranksep: float = 44.0,
           nodesep: float = 26.0, margin: float = 30.0, sweeps: int = 0) -> dict:
    """Place nodes of sizes ``(w, h)`` connected by directed ``edges``.

    Returns ``{"nodes": [(cx, cy)], "edges": [[(x, y), ...]], "width", "height"}``; edge
    polylines start at the bottom of the source and end at the top of the target.
    """
    n = len(sizes)
    if n == 0:
        return {"nodes": [], "edges": [], "width": 2 * margin, "height": 2 * margin}
    uniq = sorted({(u, v) for u, v in edges if u != v})
    succ: list[list[int]] = [[] for _ in range(n)]
    pred: list[list[int]] = [[] for _ in range(n)]
    for u, v in uniq:
        succ[u].append(v)
        pred[v].append(u)

    # topological order (Kahn); nodes on cycles are appended and their back edges ignored
    indeg = [len(p) for p in pred]
    order = [i for i in range(n) if indeg[i] == 0]
    head = 0
    while head < len(order):
        u = order[head]
        head += 1
        for v in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                order.append(v)
    if len(order) < n:
        placed = set(order)
        order += [i for i in range(n) if i not in placed]
    topo = {v: i for i, v in enumerate(order)}
    fwd = [(u, v) for u, v in uniq if topo[u] < topo[v]]
    succ = [[] for _ in range(n)]
    pred = [[] for _ in range(n)]
    for u, v in fwd:
        succ[u].append(v)
        pred[v].append(u)

    # 1. layering
    rank = [0] * n
    for v in order:
        for u in pred[v]:
            rank[v] = max(rank[v], rank[u] + 1)
    for v in reversed(order):  # pull nodes down towards their first consumer
        if succ[v]:
            rank[v] = max(rank[v], min(rank[s] for s in succ[v]) - 1)
    n_layers = max(rank) + 1

    # 2. dummy nodes for long edges
    width = [float(w) for w, _ in sizes]
    height = [float(h) for _, h in sizes]
    is_dummy = [False] * n
    lrank = list(rank)
    chains: dict[tuple[int, int], list[int]] = {}
    seg_edges: list[tuple[int, int]] = []
    for u, v in fwd:
        prev = u
        chain = []
        for r in range(rank[u] + 1, rank[v]):
            d = len(width)
            width.append(0.0)
            height.append(0.0)
            is_dummy.append(True)
            lrank.append(r)
            chain.append(d)
            seg_edges.append((prev, d))
            prev = d
        seg_edges.append((prev, v))
        chains[(u, v)] = chain
    total = len(width)
    up: list[list[int]] = [[] for _ in range(total)]
    down: list[list[int]] = [[] for _ in range(total)]
    for a, b in seg_edges:
        down[a].append(b)
        up[b].append(a)

    # 3. ordering: initial order by depth-first visit, then barycenter sweeps
    layers: list[list[int]] = [[] for _ in range(n_layers)]
    seen = [False] * total
    stack = [v for v in reversed(order) if not up[v]]
    while stack:
        v = stack.pop()
        if seen[v]:
            continue
        seen[v] = True
        layers[lrank[v]].append(v)
        stack.extend(reversed(down[v]))
    for v in range(total):
        if not seen[v]:
            layers[lrank[v]].append(v)
    pos = [0] * total

    def assign() -> None:
        for layer in layers:
            for i, v in enumerate(layer):
                pos[v] = i

    def count_all() -> int:
        c = 0
        for li in range(n_layers - 1):
            es = [(a, b) for a in layers[li] for b in down[a]]
            if es:
                c += _crossings({v: pos[v] for v in layers[li]}, {v: pos[v] for v in layers[li + 1]}, es)
        return c

    assign()
    best = [list(layer) for layer in layers]
    best_c = count_all()
    if not sweeps:
        sweeps = 16 if total <= 2000 else (6 if total <= 8000 else 2)
    for it in range(sweeps):
        if best_c == 0:
            break
        rng = range(1, n_layers) if it % 2 == 0 else range(n_layers - 2, -1, -1)
        for li in rng:
            nbrs = up if it % 2 == 0 else down
            layer = layers[li]
            keys = {}
            for v in layer:
                ps = [pos[u] for u in nbrs[v]]
                keys[v] = sum(ps) / len(ps) if ps else pos[v]
            layer.sort(key=lambda v: (keys[v], pos[v]))
            for i, v in enumerate(layer):
                pos[v] = i
        c = count_all()
        if c < best_c:
            best_c, best = c, [list(layer) for layer in layers]
    layers = best
    assign()

    # 4. x coordinates
    x = [0.0] * total
    for layer in layers:
        cur = 0.0
        for i, v in enumerate(layer):
            if i:
                cur += _sep(layer[i - 1], v, width, is_dummy, nodesep)
            x[v] = cur
        shift = cur / 2
        for v in layer:
            x[v] -= shift

    def edge_w(a: int, b: int) -> float:
        return 8.0 if is_dummy[a] and is_dummy[b] else (2.0 if is_dummy[a] or is_dummy[b] else 1.0)

    def place(layer: list[int], nbrs: list[list[int]], both: bool = False) -> None:
        if not layer:
            return
        desired, weights = [], []
        for v in layer:
            ns = nbrs[v] if not both else up[v] + down[v]
            if ns:
                ws = [edge_w(v, u) for u in ns]
                desired.append(sum(x[u] * w for u, w in zip(ns, ws)) / sum(ws))
                weights.append(sum(ws))
            else:
                desired.append(x[v])
                weights.append(0.05)
        offsets = [0.0]
        for i in range(1, len(layer)):
            offsets.append(offsets[-1] + _sep(layer[i - 1], layer[i], width, is_dummy, nodesep))
        for v, xv in zip(layer, _pav(desired, weights, offsets)):
            x[v] = xv

    rounds = 8 if total <= 4000 else 3
    for _ in range(rounds):
        for li in range(1, n_layers):
            place(layers[li], up)
        for li in range(n_layers - 2, -1, -1):
            place(layers[li], down)
    for li in range(n_layers):
        place(layers[li], up, both=True)

    # 5. y coordinates
    layer_h = [max((height[v] for v in layer), default=0.0) for layer in layers]
    tops, y_cur = [], margin
    for h in layer_h:
        tops.append(y_cur)
        y_cur += h + ranksep
    y = [tops[lrank[v]] + layer_h[lrank[v]] / 2 for v in range(total)]
    min_x = min(x[v] - width[v] / 2 for v in range(total))
    max_x = max(x[v] + width[v] / 2 for v in range(total))
    dx = margin - min_x
    x = [xv + dx for xv in x]

    # 6. edge routes (input ports spread along the top of the target)
    in_order: dict[int, list[int]] = {}
    for u, v in uniq:
        in_order.setdefault(v, []).append(u)
    port: dict[tuple[int, int], float] = {}
    for v, srcs in in_order.items():
        srcs.sort(key=lambda u: x[chains[(u, v)][-1]] if (u, v) in chains and chains[(u, v)] else x[u])
        k = len(srcs)
        step = min(16.0, width[v] / (k + 1)) if k > 1 else 0.0
        for j, u in enumerate(srcs):
            port[(u, v)] = (j - (k - 1) / 2) * step
    routes = []
    for u, v in edges:
        if u == v:
            routes.append([])
            continue
        start = (x[u], y[u] + height[u] / 2)
        if (u, v) in chains:
            pts = [start]
            for d in chains[(u, v)]:
                r = lrank[d]
                pts += [(x[d], tops[r]), (x[d], tops[r] + layer_h[r])]
            pts.append((x[v] + port.get((u, v), 0.0), y[v] - height[v] / 2))
        else:  # back edge of a cycle: route around the right side
            far = max_x + dx + 20
            pts = [start, (far, y[u]), (far, y[v]), (x[v], y[v] - height[v] / 2)]
        routes.append(pts)
    return {
        "nodes": [(x[v], y[v]) for v in range(n)],
        "edges": routes,
        "width": (max_x - min_x) + 2 * margin,
        "height": y_cur - ranksep + margin,
        "crossings": best_c,
    }


def _sep(a: int, b: int, width: list[float], is_dummy: list[bool], nodesep: float) -> float:
    gap = nodesep if not (is_dummy[a] or is_dummy[b]) else (nodesep / 2 if not (is_dummy[a] and is_dummy[b]) else 10)
    return (width[a] + width[b]) / 2 + gap
