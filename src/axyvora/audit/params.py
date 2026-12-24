"""Parameter statistics, health findings and version diffs for :mod:`axyvora.audit`."""

from __future__ import annotations

import hashlib
import math
import os
from typing import Any

import numpy as np

__all__ = ["load_parameters", "TensorStats", "Finding", "ParameterReport", "stats", "TensorChange",
           "ParameterDiff", "diff"]

CHUNK = 1 << 22          #: elements per chunk when streaming over a tensor (32 MB of float64)
HIST_SAMPLE = 1 << 20    #: histograms use at most this many values (a fixed stride: reproducible)
LARGE_VALUE = 1e3        #: |w| above this in a float weight is reported
INT8_WARN = 0.05         #: relative int8 round-trip error above this is reported
HEAT_CELLS = 40          #: heatmaps show at most this many rows and columns of a matrix


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def _np(v: Any) -> np.ndarray:
    data = getattr(v, "data", v)
    if hasattr(data, "get") and not isinstance(data, np.ndarray):  # a CuPy array
        data = data.get()
    return np.asarray(data)


def _flatten(tree: Any, prefix: str = "") -> dict:
    out: dict = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            out.update(_flatten(v, f"{prefix}{k}."))
    elif isinstance(tree, (list, tuple)) and tree and not isinstance(tree[0], (int, float)):
        for i, v in enumerate(tree):
            out.update(_flatten(v, f"{prefix}{i}."))
    else:
        arr = _np(tree)
        if arr.dtype != object:
            out[prefix[:-1] or "value"] = arr
    return out


def _onnx_initializers(path: str) -> dict:
    from ..onnx._proto import decode, tensor_to_numpy

    with open(path, "rb") as f:
        model = decode("ModelProto", f.read())
    out = {}
    for tp in model.get("graph", {}).get("initializer", []):
        out[tp.get("name", f"initializer_{len(out)}")] = np.asarray(tensor_to_numpy(tp, os.path.dirname(path)))
    return out


def load_parameters(source: Any) -> dict:
    """``{name: array}`` of a model's parameters, from an ``nn.Module`` (its state dict), an ``.axm`` or
    ``.onnx`` file, an :class:`~axyvora.deploy.ExportedProgram`, a ``.safetensors`` or ``.npz`` checkpoint
    (``axyvora.save``), or a dict of arrays or tensors (nested dicts are flattened with dots)."""
    from ..deploy import ExportedProgram

    if isinstance(source, ExportedProgram):
        return dict(source.weights)
    if hasattr(source, "state_dict") and callable(source.state_dict):
        return {k: _np(v) for k, v in source.state_dict().items()}
    if isinstance(source, dict):
        return _flatten(source)
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        ext = os.path.splitext(path)[1].lower()
        if ext == ".axm":
            return dict(ExportedProgram.load(path).weights)
        if ext == ".onnx":
            return _onnx_initializers(path)
        if ext == ".safetensors":
            from ..serialization import load_safetensors

            return _flatten(load_safetensors(path))
        if ext == ".npz":
            from ..serialization import load

            return _flatten(load(path))
        raise ValueError(f"cannot read parameters from {path!r}: use .axm, .onnx, .safetensors or .npz")
    raise TypeError(f"cannot read parameters from a {type(source).__name__}")


def _describe(source: Any) -> str:
    if isinstance(source, (str, os.PathLike)):
        return os.fspath(source)
    return type(source).__name__


# --------------------------------------------------------------------------- #
# per-tensor statistics
# --------------------------------------------------------------------------- #
class TensorStats:
    """Statistics of one tensor. Moments are exact (float64, streamed); the histogram is of at most
    :data:`HIST_SAMPLE` values taken at a fixed stride (``sampled`` says so)."""

    __slots__ = ("name", "shape", "dtype", "count", "nbytes", "finite", "nan", "inf", "mean", "std", "min",
                 "max", "absmax", "l2", "zeros", "dead_rows", "int8_error", "hist_counts", "hist_edges",
                 "sampled", "digest", "heat")

    def __init__(self, name: str, arr: np.ndarray, bins: int = 48) -> None:
        self.name, self.shape, self.dtype = name, tuple(int(d) for d in arr.shape), str(arr.dtype)
        self.count, self.nbytes = int(arr.size), int(arr.nbytes)
        flat = arr.reshape(-1)
        n_fin = 0
        mean = m2 = 0.0
        lo, hi, sumsq, zeros, nan, inf = math.inf, -math.inf, 0.0, 0, 0, 0
        numeric = arr.dtype.kind in "biuf"
        for start in range(0, flat.size if numeric else 0, CHUNK):
            c = flat[start:start + CHUNK].astype(np.float64)
            fin = np.isfinite(c)
            if not fin.all():
                nan += int(np.isnan(c).sum())
                inf += int(np.isinf(c).sum())
                c = c[fin]
            if not c.size:
                continue
            zeros += int(np.count_nonzero(c == 0))
            lo, hi = min(lo, float(c.min())), max(hi, float(c.max()))
            sumsq += float(np.dot(c, c))
            cm = float(c.mean())  # combine chunk moments (Chan et al.), stable for large means
            cm2 = float(((c - cm) ** 2).sum())
            n_new = n_fin + c.size
            delta = cm - mean
            mean += delta * c.size / n_new
            m2 += cm2 + delta * delta * n_fin * c.size / n_new
            n_fin = n_new
        self.finite, self.nan, self.inf, self.zeros = n_fin, nan, inf, zeros
        self.mean = mean if n_fin else math.nan
        self.std = math.sqrt(m2 / n_fin) if n_fin else math.nan
        self.min, self.max = (lo, hi) if n_fin else (math.nan, math.nan)
        self.absmax = max(abs(lo), abs(hi)) if n_fin else math.nan
        self.l2 = math.sqrt(sumsq)
        self.dead_rows = self._dead_rows(arr) if numeric and arr.ndim >= 2 and arr.shape[0] > 1 else 0
        self.int8_error = self._int8_error(arr) if arr.dtype.kind == "f" and arr.size >= 16 and n_fin == arr.size \
            and self.absmax > 0 else None
        self.sampled = numeric and flat.size > HIST_SAMPLE
        if numeric and n_fin:
            sample = flat[:: max(1, math.ceil(flat.size / HIST_SAMPLE))].astype(np.float64)
            sample = sample[np.isfinite(sample)]
            # equal bins given as a count and a range: NumPy bins by arithmetic (checked against the same
            # linspace edges) instead of sorting the values, about 10x faster with identical counts
            counts, edges = np.histogram(sample, bins=bins, range=(lo, hi)) if hi > lo else \
                np.histogram(sample, bins=1, range=(lo - 0.5, lo + 0.5))
            self.hist_counts, self.hist_edges = counts.tolist(), edges.tolist()
        else:
            self.hist_counts, self.hist_edges = [], []
        self.digest = hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest() \
            if numeric and arr.nbytes <= (256 << 20) else None
        self.heat = self._heat(arr) if numeric and arr.ndim >= 2 else None

    @staticmethod
    def _dead_rows(arr: np.ndarray) -> int:
        """Output units (rows along axis 0) whose weights are all zero, in blocks of at most CHUNK values."""
        rows = arr.reshape(arr.shape[0], -1)
        step = max(1, CHUNK // max(rows.shape[1], 1))
        return int(sum(np.count_nonzero(~rows[i:i + step].any(axis=1)) for i in range(0, rows.shape[0], step)))

    @staticmethod
    def _int8_error(arr: np.ndarray) -> float:
        """Relative L2 error of a symmetric int8 round trip, per output channel (axis 0) for matrices
        (per tensor for vectors). Exact, streamed over blocks of rows so memory stays bounded."""
        rows = arr.reshape(arr.shape[0], -1) if arr.ndim >= 2 else arr.reshape(1, -1)
        if rows.shape[0] == 1 and rows.shape[1] > CHUNK:  # one huge vector: its scale first, then blocks
            scale = float(np.abs(rows).max()) / 127.0 or 1.0
            err = norm = 0.0
            for s in range(0, rows.shape[1], CHUNK):
                x = rows[0, s:s + CHUNK].astype(np.float64)
                d = x - np.clip(np.rint(x / scale), -127, 127) * scale
                err, norm = err + float(d @ d), norm + float(x @ x)
            return math.sqrt(err / norm) if norm else 0.0
        step = max(1, CHUNK // max(rows.shape[1], 1))
        err = norm = 0.0
        for i in range(0, rows.shape[0], step):
            x = rows[i:i + step].astype(np.float64)
            scale = np.abs(x).max(axis=1, keepdims=True) / 127.0
            scale[scale == 0] = 1.0
            d = x - np.clip(np.rint(x / scale), -127, 127) * scale
            err, norm = err + float(np.einsum("ij,ij->", d, d)), norm + float(np.einsum("ij,ij->", x, x))
        return math.sqrt(err / norm) if norm else 0.0

    @staticmethod
    def _heat(arr: np.ndarray, cells: int = HEAT_CELLS) -> dict:
        """The matrix (rows = axis 0) at a fixed stride, at most ``cells`` x ``cells`` actual values (not
        averages, which would cancel the signs out), for a heatmap."""
        rows = arr.reshape(arr.shape[0], -1)
        sr, sc = math.ceil(rows.shape[0] / cells), math.ceil(rows.shape[1] / cells)
        sample = rows[::sr, ::sc].astype(np.float64)
        values = [float(f"{v:.4g}") if math.isfinite(v) else None for v in sample.reshape(-1).tolist()]
        return {"rows": int(rows.shape[0]), "cols": int(rows.shape[1]), "row_step": sr, "col_step": sc,
                "r": int(sample.shape[0]), "c": int(sample.shape[1]), "values": values}

    @property
    def zero_fraction(self) -> float:
        return self.zeros / self.count if self.count else 0.0

    def to_dict(self) -> dict:
        out = {k: getattr(self, k) for k in self.__slots__}
        out["shape"] = list(self.shape)
        for k in ("mean", "std", "min", "max", "absmax"):
            if isinstance(out[k], float) and not math.isfinite(out[k]):
                out[k] = None
        return out


class Finding:
    """One observation about the parameters: ``severity`` is ``critical``, ``warning`` or ``info``."""

    __slots__ = ("severity", "name", "message")

    def __init__(self, severity: str, name: str, message: str) -> None:
        self.severity, self.name, self.message = severity, name, message

    def to_dict(self) -> dict:
        return {"severity": self.severity, "name": self.name, "message": self.message}

    def __repr__(self) -> str:
        return f"[{self.severity}] {self.name}: {self.message}"


def _findings(tensors: list) -> list:
    out = []
    for t in tensors:
        if t.nan or t.inf:
            out.append(Finding("critical", t.name, f"{t.nan} NaN and {t.inf} infinite values: the model cannot "
                                                   "produce reliable outputs"))
        if t.count and t.zeros == t.count and len(t.shape) >= 2:
            out.append(Finding("warning", t.name, "every value is zero: this layer passes nothing on"))
        elif t.dead_rows:
            out.append(Finding("warning", t.name, f"{t.dead_rows} of {t.shape[0]} output units have all-zero "
                                                  "weights (dead units, or pruned)"))
        if t.dtype.startswith("float") and math.isfinite(t.absmax) and t.absmax > LARGE_VALUE:
            out.append(Finding("warning", t.name, f"very large values (|w| up to {t.absmax:.3g}): check for "
                                                  "divergent training or a scaling bug"))
        if t.int8_error is not None and t.int8_error > INT8_WARN:
            out.append(Finding("info", t.name, f"int8 quantization would change it by {100 * t.int8_error:.1f}% "
                                               "(relative L2): keep it in floating point if you quantize"))
    seen: dict = {}
    for t in tensors:  # constant tensors (fresh norm weights: all ones) are identical by construction: skip them
        if t.digest and t.count > 1 and t.std and t.std > 0:
            seen.setdefault((t.digest, t.shape, t.dtype), []).append(t.name)
    for names in seen.values():
        if len(names) > 1:
            others = ", ".join(names[1:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")
            out.append(Finding("info", names[0], f"identical to {others} (tied or copied weights)"))
    order = {"critical": 0, "warning": 1, "info": 2}
    return sorted(out, key=lambda f: order[f.severity])


# --------------------------------------------------------------------------- #
# the report
# --------------------------------------------------------------------------- #
class ParameterReport:
    """Statistics of every tensor of a model, totals per module, and findings."""

    def __init__(self, source: str, tensors: list) -> None:
        self.source, self.tensors = source, tensors
        self.findings = _findings(tensors)

    @property
    def total_parameters(self) -> int:
        return sum(t.count for t in self.tensors)

    @property
    def total_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)

    def by_dtype(self) -> dict:
        out: dict = {}
        for t in self.tensors:
            out[t.dtype] = out.get(t.dtype, 0) + t.count
        return out

    @staticmethod
    def group_of(name: str) -> str:
        """The module a tensor counts towards: the name up to its first numeric part, the block of a stack
        (``model.layers.3.mlp.up_proj.weight`` -> ``model.layers.3``), else the name minus its last part."""
        parts = name.split(".")
        for i, part in enumerate(parts[:-1]):
            if part.isdigit():
                return ".".join(parts[:i + 1])
        return ".".join(parts[:-1]) if len(parts) > 1 else "(top level)"

    def groups(self) -> list:
        """``[(module, parameters, bytes, tensors)]`` in model order (see :meth:`group_of`)."""
        acc: dict = {}
        for t in self.tensors:
            g = self.group_of(t.name)
            n, b, k = acc.get(g, (0, 0, 0))
            acc[g] = (n + t.count, b + t.nbytes, k + 1)
        return [(g, n, b, k) for g, (n, b, k) in acc.items()]

    def __getitem__(self, name: str) -> TensorStats:
        for t in self.tensors:
            if t.name == name:
                return t
        raise KeyError(name)

    def summary(self, top: int = 20) -> str:
        lines = [f"{self.source}: {self.total_parameters:,} parameters in {len(self.tensors)} tensors, "
                 f"{self.total_bytes / 1e6:.2f} MB ({', '.join(f'{k} {v:,}' for k, v in self.by_dtype().items())})"]
        crit = sum(f.severity == "critical" for f in self.findings)
        warn = sum(f.severity == "warning" for f in self.findings)
        lines.append(f"findings: {crit} critical, {warn} warnings, {len(self.findings) - crit - warn} notes")
        for f in self.findings[:top]:
            lines.append(f"  {f!r}")
        width = max([len(t.name) for t in self.tensors[:top]] + [6])
        lines.append(f"  {'tensor':<{width}}  {'shape':<16} {'params':>10} {'mean':>10} {'std':>9} {'absmax':>9} "
                     f"{'zeros':>6} {'int8 err':>8}")
        for t in sorted(self.tensors, key=lambda t: -t.count)[:top]:
            shape = "x".join(str(d) for d in t.shape) or "scalar"
            err = f"{100 * t.int8_error:.2f}%" if t.int8_error is not None else "-"
            lines.append(f"  {t.name:<{width}}  {shape:<16} {t.count:>10,} {t.mean:>10.4g} {t.std:>9.3g} "
                         f"{t.absmax:>9.3g} {100 * t.zero_fraction:>5.1f}% {err:>8}")
        if len(self.tensors) > top:
            lines.append(f"  ... {len(self.tensors) - top} more (the largest shown)")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"source": self.source, "parameters": self.total_parameters, "bytes": self.total_bytes,
                "by_dtype": self.by_dtype(),
                "groups": [{"name": g, "parameters": n, "bytes": b, "tensors": k} for g, n, b, k in self.groups()],
                "findings": [f.to_dict() for f in self.findings],
                "tensors": [t.to_dict() for t in self.tensors]}

    def __repr__(self) -> str:
        return (f"ParameterReport({self.source!r}: {self.total_parameters:,} parameters, {len(self.tensors)} "
                f"tensors, {len(self.findings)} findings)")


def stats(source: Any, *, bins: int = 48) -> ParameterReport:
    """Statistics, totals and findings for every parameter of ``source`` (see :func:`load_parameters`)."""
    params = load_parameters(source)
    return ParameterReport(_describe(source), [TensorStats(k, v, bins) for k, v in params.items()])


# --------------------------------------------------------------------------- #
# diffs
# --------------------------------------------------------------------------- #
class TensorChange:
    """How one tensor differs between two models. ``status``: ``same``, ``changed``, ``reshaped``,
    ``added`` (only in the second) or ``removed`` (only in the first)."""

    __slots__ = ("name", "status", "shape_a", "shape_b", "max_abs", "rel_l2", "cosine", "changed_fraction")

    def __init__(self, name: str, status: str, shape_a=None, shape_b=None, max_abs=None, rel_l2=None,
                 cosine=None, changed_fraction=None) -> None:
        self.name, self.status, self.shape_a, self.shape_b = name, status, shape_a, shape_b
        self.max_abs, self.rel_l2, self.cosine, self.changed_fraction = max_abs, rel_l2, cosine, changed_fraction

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__slots__}

    def __repr__(self) -> str:
        if self.status in ("changed", "same"):
            return (f"{self.name}: {self.status} (relative change {self.rel_l2:.3g}, max |diff| {self.max_abs:.3g}, "
                    f"{100 * self.changed_fraction:.1f}% of values)")
        return f"{self.name}: {self.status}"


def _compare(a: np.ndarray, b: np.ndarray, atol: float, rtol: float) -> tuple:
    fa, fb = a.reshape(-1), b.reshape(-1)
    max_abs = 0.0
    na = nb = dot = dd = 0.0
    changed = 0
    for s in range(0, fa.size, CHUNK):
        x, y = fa[s:s + CHUNK].astype(np.float64), fb[s:s + CHUNK].astype(np.float64)
        same = (x == y) | (np.isnan(x) & np.isnan(y))
        with np.errstate(invalid="ignore", over="ignore"):
            ad = np.where(same, 0.0, np.abs(y - x))
            ad[np.isnan(ad)] = math.inf  # a number became NaN, or the other way round
            changed += int(np.count_nonzero(~same & (np.isinf(ad) | (ad > atol + rtol * np.abs(x)))))
            na, nb, dot, dd = na + float(x @ x), nb + float(y @ y), dot + float(x @ y), dd + float(ad @ ad)
        max_abs = max(max_abs, float(ad.max(initial=0.0)))
    if math.isinf(dd):
        return max_abs, math.inf, 0.0, changed / max(fa.size, 1)
    if not math.isfinite(na + nb + dot):  # unchanged NaN or infinite values: a norm says nothing
        return max_abs, 0.0 if dd == 0 else math.inf, 1.0 if dd == 0 else 0.0, changed / max(fa.size, 1)
    rel = math.sqrt(dd) / math.sqrt(na) if na > 0 else (0.0 if dd == 0 else math.inf)
    cos = dot / math.sqrt(na * nb) if na > 0 and nb > 0 else (1.0 if na == nb else 0.0)
    return max_abs, rel, cos, changed / max(fa.size, 1)


class ParameterDiff:
    """Tensor-by-tensor differences between two models (matched by name)."""

    def __init__(self, a: str, b: str, changes: list) -> None:
        self.a, self.b, self.changes = a, b, changes

    def count(self, status: str) -> int:
        return sum(c.status == status for c in self.changes)

    @property
    def identical(self) -> bool:
        return all(c.status == "same" for c in self.changes)

    def __getitem__(self, name: str) -> TensorChange:
        for c in self.changes:
            if c.name == name:
                return c
        raise KeyError(name)

    def summary(self, top: int = 20) -> str:
        counts = ", ".join(f"{self.count(s)} {s}" for s in ("same", "changed", "reshaped", "added", "removed"))
        lines = [f"{self.a} -> {self.b}: {counts}"]
        moved = sorted((c for c in self.changes if c.status == "changed"), key=lambda c: -c.rel_l2)
        for c in moved[:top] + [c for c in self.changes if c.status in ("reshaped", "added", "removed")][:top]:
            lines.append(f"  {c!r}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"a": self.a, "b": self.b, "changes": [c.to_dict() for c in self.changes]}

    def __repr__(self) -> str:
        return f"ParameterDiff({self.a!r} -> {self.b!r}: {self.count('changed')} changed of {len(self.changes)})"


def diff(a: Any, b: Any, *, atol: float = 0.0, rtol: float = 0.0) -> ParameterDiff:
    """Compare the parameters of two models (anything :func:`load_parameters` reads). A value counts as
    changed when ``|b - a| > atol + rtol * |a|``; ``rel_l2`` is ``||b - a|| / ||a||``."""
    pa, pb = load_parameters(a), load_parameters(b)
    changes = []
    for name in list(pa) + [n for n in pb if n not in pa]:
        if name not in pb:
            changes.append(TensorChange(name, "removed", shape_a=list(pa[name].shape)))
        elif name not in pa:
            changes.append(TensorChange(name, "added", shape_b=list(pb[name].shape)))
        elif pa[name].shape != pb[name].shape:
            changes.append(TensorChange(name, "reshaped", list(pa[name].shape), list(pb[name].shape)))
        else:
            max_abs, rel, cos, frac = _compare(pa[name], pb[name], atol, rtol)
            status = "changed" if frac > 0 else "same"
            changes.append(TensorChange(name, status, list(pa[name].shape), list(pb[name].shape), max_abs, rel, cos,
                                        frac))
    return ParameterDiff(_describe(a), _describe(b), changes)

