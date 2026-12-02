"""Read ``.axm`` / ``.onnx`` files (or live models) into a format-neutral :class:`ModelGraph`.

Everything here needs only NumPy: ONNX files are decoded with the built-in protobuf
codec. When the optional ``onnx`` package is installed it is used for shape inference
on ONNX files that do not record intermediate shapes.
"""

from __future__ import annotations

import json
import os
import zipfile
from typing import Any, Optional, Sequence, Union

import numpy as np

__all__ = ["ModelGraph", "load_graph", "op_category", "CATEGORIES"]

#: display categories, in legend order
CATEGORIES = ("layer", "activation", "normalization", "pool", "attention", "shape", "reduce", "quantize",
              "math", "logic", "data", "control", "random", "fused", "io")

_CATEGORY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("fused", ("fused",)),
    ("quantize", ("quantize", "dequantize", "dynamicquantize")),
    ("attention", ("attention", "rotary")),
    ("layer", ("conv", "linear", "gemm", "matmul", "einsum", "lstm", "gru", "rnn", "embedding", "int8")),
    ("normalization", ("norm", "lrn")),
    ("pool", ("pool",)),
    ("activation", ("relu", "gelu", "sigmoid", "tanh", "silu", "swish", "elu", "softmax", "softplus", "softsign",
                    "hardswish", "hardsigmoid", "mish", "celu", "selu", "prelu", "erf", "logsigmoid")),
    ("random", ("random", "dropout", "bernoulli", "multinomial")),
    ("shape", ("reshape", "flatten", "squeeze", "unsqueeze", "expanddims", "transpose", "concat", "split", "slice",
               "getitem", "gather", "scatter", "pad", "tile", "repeat", "expand", "broadcast", "shape", "size",
               "unflatten", "flip", "depthtospace", "spacetodepth", "resize", "upsample", "takealongaxis",
               "indexupdate", "tril", "triu", "trilu", "compress", "nonzero", "topk", "argsort")),
    ("reduce", ("reduce", "sum", "mean", "prod", "var", "logsumexp", "cumsum", "argmax", "argmin", "max", "min")),
    ("logic", ("equal", "greater", "less", "logical", "bitwise", "where", "isnan", "isinf", "isfinite")),
    ("control", ("loop", "scan")),
    ("data", ("constant", "cast", "identity", "range", "arange", "linspace", "full", "eye", "copy", "todevice",
              "stopgradient")),
)


def op_category(op: str) -> str:
    """Display category of an op name (Axyvora or ONNX), e.g. ``Conv2d`` -> ``layer``."""
    key = op.lower()
    if key in _EXACT:
        return _EXACT[key]
    for cat, words in _CATEGORY_RULES:
        if any(w in key for w in words):
            return cat
    return "math"


_EXACT = {"if": "control", "and": "logic", "or": "logic", "xor": "logic", "not": "logic",
          "maximum": "math", "minimum": "math"}


# input names of common ops, as shown in node boxes and the sidebar
_AXM_INPUTS = {
    "Conv2d": ("input", "weight", "bias"), "ConvTranspose2d": ("input", "weight", "bias"),
    "Linear": ("input", "weight", "bias"), "Int8Linear": ("input", "weight_q", "weight_scale", "bias"),
    "Dequantize": ("q", "scale"), "MatMul": ("a", "b"), "Where": ("condition", "x", "y"),
    "Attention": ("query", "key", "value", "mask"), "GetItem": ("input", "index"),
    "TakeAlongAxis": ("input", "indices"), "Clip": ("input", "min", "max"),
}
for _op in ("Add", "Sub", "Mul", "Div", "Pow", "Maximum", "Minimum", "Remainder", "FloorDivide", "Equal",
            "NotEqual", "Greater", "GreaterEqual", "Less", "LessEqual", "LogicalAnd", "LogicalOr", "LogicalXor"):
    _AXM_INPUTS[_op] = ("a", "b")

_ONNX_INPUTS = {
    "Conv": ("X", "W", "B"), "ConvTranspose": ("X", "W", "B"), "Gemm": ("A", "B", "C"), "MatMul": ("A", "B"),
    "MatMulInteger": ("A", "B", "a_zero_point", "b_zero_point"),
    "ConvInteger": ("x", "w", "x_zero_point", "w_zero_point"),
    "BatchNormalization": ("X", "scale", "B", "input_mean", "input_var"),
    "LayerNormalization": ("X", "Scale", "B"), "InstanceNormalization": ("input", "scale", "B"),
    "GroupNormalization": ("X", "scale", "bias"),
    "QuantizeLinear": ("x", "y_scale", "y_zero_point"), "DequantizeLinear": ("x", "x_scale", "x_zero_point"),
    "DynamicQuantizeLinear": ("x",), "Reshape": ("data", "shape"), "Expand": ("input", "shape"),
    "Gather": ("data", "indices"), "GatherElements": ("data", "indices"), "GatherND": ("data", "indices"),
    "Slice": ("data", "starts", "ends", "axes", "steps"), "Unsqueeze": ("data", "axes"),
    "Squeeze": ("data", "axes"), "Transpose": ("data",), "Where": ("condition", "X", "Y"),
    "Clip": ("input", "min", "max"), "Pad": ("data", "pads", "constant_value", "axes"),
    "Tile": ("input", "repeats"), "Split": ("input", "split"), "TopK": ("X", "K"),
    "ReduceSum": ("data", "axes"), "ReduceMean": ("data", "axes"), "ReduceMax": ("data", "axes"),
    "ReduceMin": ("data", "axes"), "Range": ("start", "limit", "delta"), "ConstantOfShape": ("input",),
    "LSTM": ("X", "W", "R", "B", "sequence_lens", "initial_h", "initial_c", "P"),
    "GRU": ("X", "W", "R", "B", "sequence_lens", "initial_h"), "RNN": ("X", "W", "R", "B", "sequence_lens",
                                                                      "initial_h"),
    "Resize": ("X", "roi", "scales", "sizes"), "ScatterND": ("data", "indices", "updates"),
    "ScatterElements": ("data", "indices", "updates"), "Einsum": (), "Concat": (), "Sum": (), "Max": (),
    "Min": (), "Mean": (), "CumSum": ("x", "axis"), "OneHot": ("indices", "depth", "values"),
    "Trilu": ("input", "k"), "PRelu": ("X", "slope"), "Pow": ("X", "Y"),
}
for _op in ("Add", "Sub", "Mul", "Div", "Mod", "Equal", "Greater", "GreaterOrEqual", "Less", "LessOrEqual", "And",
            "Or", "Xor", "BitShift"):
    _ONNX_INPUTS[_op] = ("A", "B")
_ONNX_OUTPUTS = {"LSTM": ("Y", "Y_h", "Y_c"), "GRU": ("Y", "Y_h"), "RNN": ("Y", "Y_h"), "TopK": ("Values", "Indices"),
                 "DynamicQuantizeLinear": ("y", "y_scale", "y_zero_point"),
                 "BatchNormalization": ("Y", "running_mean", "running_var")}

_PREVIEW = 48  # values shown in a tensor's preview
_BINS = 32


def _input_label(table: dict, op: str, k: int, n: int) -> str:
    names = table.get(op)
    if names and k < len(names):
        return names[k]
    return "input" if n == 1 else f"input_{k}"


def _fmt_value(v: Any, limit: int = 400) -> str:
    """Human-readable attribute value."""
    from ..jit.graph import Sym

    def conv(x: Any) -> Any:
        if isinstance(x, Sym):
            return str(x)
        if isinstance(x, np.ndarray):
            return x.tolist() if x.size <= 16 else f"<{x.dtype} {'×'.join(map(str, x.shape))}>"
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, (list, tuple)):
            return [conv(i) for i in x]
        if isinstance(x, dict):
            return {str(k): conv(i) for k, i in x.items()}
        if isinstance(x, (np.dtype, type)):
            return str(np.dtype(x)) if not isinstance(x, type) or issubclass(x, np.generic) else x.__name__
        if isinstance(x, bytes):
            return x.decode("utf-8", "replace")
        if isinstance(x, (str, int, float, bool)) or x is None:
            return x
        return repr(x)

    out = conv(v)
    text = out if isinstance(out, str) else json.dumps(out)
    return text if len(text) <= limit else text[:limit - 1] + "…"


def tensor_stats(arr: np.ndarray) -> dict:
    """Summary statistics, a histogram and a value preview for the sidebar."""
    arr = np.asarray(arr)
    info: dict[str, Any] = {"size": int(arr.size), "nbytes": int(arr.nbytes)}
    flat = arr.reshape(-1)
    if arr.size:
        info["preview"] = np.array2string(flat[:_PREVIEW], precision=5, separator=", ", threshold=_PREVIEW + 1,
                                          max_line_width=10_000) + (" …" if arr.size > _PREVIEW else "")
    if arr.size == 0 or arr.dtype.kind not in "biuf":
        return info
    x = flat.astype(np.float64)
    finite = np.isfinite(x)
    n_bad = int(x.size - finite.sum())
    if n_bad:
        info["non_finite"] = n_bad
        x = x[finite]
    if x.size == 0:
        return info
    info.update(min=float(x.min()), max=float(x.max()), mean=float(x.mean()), std=float(x.std()),
                zeros=float(np.mean(x == 0)))
    if arr.dtype.kind != "b" and x.size > 1 and info["max"] > info["min"]:
        counts, edges = np.histogram(x, bins=_BINS)
        info["hist"] = {"lo": float(edges[0]), "hi": float(edges[-1]), "counts": counts.astype(int).tolist()}
    return info


class ModelGraph:
    """A model as nodes and named tensors, independent of the file format.

    Attributes:
        format: ``"axm"`` or ``"onnx"``.
        properties: model-level facts (producer, opset, file size, ...), shown in the model panel.
        metadata: user metadata stored in the file.
        inputs / outputs: names of the graph's input / output tensors.
        nodes: dicts ``{op, name, category, domain, scope, module, attrs, inputs, outputs[, profile_ms]}``
            where ``inputs``/``outputs`` are lists of ``{"label", "tensor"}``.
        tensors: ``name -> {dtype, shape, kind, producer, consumers[, stats]}``; ``kind`` is
            ``input``, ``output``, ``initializer`` or ``value``.
        notes: caveats shown to the user (e.g. shapes could not be inferred).
    """

    def __init__(self, fmt: str, name: str = "model") -> None:
        self.format = fmt
        self.name = name
        self.properties: dict[str, Any] = {}
        self.metadata: dict[str, Any] = {}
        self.inputs: list[str] = []
        self.outputs: list[str] = []
        self.nodes: list[dict] = []
        self.tensors: dict[str, dict] = {}
        self.notes: list[str] = []

    # -- construction helpers ----------------------------------------------- #
    def tensor(self, name: str, dtype: Optional[str] = None, shape: Optional[Sequence[Any]] = None,
               kind: str = "value") -> dict:
        t = self.tensors.get(name)
        if t is None:
            t = self.tensors[name] = {"name": name, "dtype": dtype, "shape": None if shape is None else list(shape),
                                      "kind": kind, "producer": None, "consumers": []}
        else:
            if dtype and not t["dtype"]:
                t["dtype"] = dtype
            if shape is not None and t["shape"] is None:
                t["shape"] = list(shape)
        return t

    def _link(self) -> None:
        for t in self.tensors.values():
            t["producer"], t["consumers"] = None, []
        for k, n in enumerate(self.nodes):
            for i in n["inputs"]:
                if i["tensor"]:
                    self.tensor(i["tensor"])["consumers"].append(k)
            for o in n["outputs"]:
                if o["tensor"]:
                    self.tensor(o["tensor"])["producer"] = k
        for n in self.nodes:
            n["category"] = op_category(n["op"])

    # -- queries ---------------------------------------------------------- #
    def op_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for n in self.nodes:
            counts[n["op"]] = counts.get(n["op"], 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    def num_parameters(self) -> int:
        """Number of values in weight / constant tensors."""
        return int(sum(t.get("stats", {}).get("size", 0) for t in self.tensors.values() if t["kind"] == "initializer"))

    def to_dict(self) -> dict:
        return {"format": self.format, "name": self.name, "properties": self.properties, "metadata": self.metadata,
                "inputs": self.inputs, "outputs": self.outputs, "nodes": self.nodes, "tensors": self.tensors,
                "notes": self.notes, "op_counts": self.op_counts(), "parameters": self.num_parameters()}

    def summary(self) -> str:
        lines = [f"{self.name} ({self.properties.get('format', self.format)})"]
        for label, names in (("inputs", self.inputs), ("outputs", self.outputs)):
            lines.append(f"  {label}:")
            for nm in names:
                t = self.tensors[nm]
                lines.append(f"    {t.get('display', nm)}: {t['dtype']} {_shape_str(t['shape'])}")
        lines.append(f"  nodes: {len(self.nodes)}  weight values: {self.num_parameters():,}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"<ModelGraph {self.name!r}: {len(self.nodes)} nodes, format={self.format}>"


def _shape_str(shape: Optional[Sequence[Any]]) -> str:
    if shape is None:
        return "?"
    return "[" + ", ".join(str(s) for s in shape) + "]"


# --------------------------------------------------------------------------- #
# Axyvora programs (.axm)
# --------------------------------------------------------------------------- #
def _from_program(prog: Any, name: str, *, optimize: bool = False, profile: int = 0,
                  dims: Optional[dict[str, int]] = None) -> ModelGraph:
    from ..deploy import ExportedProgram, InferenceSession

    mg = ModelGraph("axm", name)
    report = None
    shown = prog
    if optimize:
        sess = InferenceSession(prog, optimize=True)
        g = sess.graph
        shown = ExportedProgram(g, prog.weights, {v: prog.const_names.get(v, f"const_{v}") for v in g.constants},
                                prog.inputs, prog.outputs, prog.out_tree, prog.metadata, prog.example_dims,
                                prog.modules)
        report = sess.optimization_report
    if dims:
        shown.example_dims = {**shown.example_dims, **{k: int(v) for k, v in dims.items()}}
    graph = shown.graph
    shapes = shown.value_shapes()
    if shapes is None:
        mg.notes.append("Intermediate shapes could not be inferred (the graph failed to run on synthetic inputs).")
    has_dyn = any(isinstance(d, str) for s in shown.inputs for d in s.shape)

    def vname(v: int) -> str:
        if v in graph.constants:
            return shown.const_names.get(v, f"const_{v}")
        return f"%{v}"

    def meta(v: int) -> tuple[Optional[str], Optional[list]]:
        if shapes is not None and v in shapes:
            dt, shp = shapes[v]
            return str(dt), list(shp)
        if v in graph.constants:
            arr = np.asarray(graph.constants[v])
            return str(arr.dtype), list(arr.shape)
        return None, None

    for v, spec in zip(graph.inputs, shown.inputs):
        mg.tensor(f"%{v}", str(spec.dtype), spec.shape, "input")["display"] = spec.name
        mg.inputs.append(f"%{v}")
    for v, arr in graph.constants.items():
        t = mg.tensor(vname(v), str(np.asarray(arr).dtype), np.shape(arr), "initializer")
        if "stats" not in t:
            t["stats"] = tensor_stats(np.asarray(arr))
    for n in graph.nodes:
        ins = []
        for k, v in enumerate(n.inputs):
            dt, shp = meta(v)
            mg.tensor(vname(v), dt, shp)
            ins.append({"label": _input_label(_AXM_INPUTS, n.op, k, len(n.inputs)), "tensor": vname(v)})
        dt, shp = meta(n.output)
        mg.tensor(vname(n.output), dt, shp)
        scope = getattr(n, "scope", "")
        node = {"op": n.op, "name": f"{scope}:%{n.output}" if scope else f"%{n.output}", "domain": "",
                "scope": scope, "module": shown.modules.get(scope, ""),
                "attrs": {k: _fmt_value(a) for k, a in (n.attrs or {}).items()},
                "inputs": ins, "outputs": [{"label": "output", "tensor": vname(n.output)}]}
        mg.nodes.append(node)
    for v, spec in zip(graph.outputs, shown.outputs):
        t = mg.tensor(vname(v), str(spec.dtype), spec.shape)
        t["display"] = spec.name
        t["is_output"] = True
        mg.outputs.append(vname(v))
    mg._link()
    for nm in mg.outputs:
        if mg.tensors[nm]["kind"] == "value":
            mg.tensors[nm]["kind"] = "output"

    if profile:
        _profile_program(shown, mg, int(profile))

    manifest = prog.manifest()
    mg.properties.update({
        "format": "Axyvora .axm (" + manifest["format"] + ")",
        "producer": manifest["producer"],
        "graph": "optimized (graph compiler passes applied)" if optimize else "as stored in the file",
        "dynamic dims": ", ".join(f"{k} (example {v})" for k, v in shown.example_dims.items()) or "none",
    })
    if report:
        mg.properties["optimizations"] = report
    if has_dyn and shapes is not None:
        mg.notes.append("Dynamic dimensions are shown by name; intermediate shapes were inferred by running the "
                        "graph at several sizes.")
    mg.metadata = dict(prog.metadata or {})
    return mg


def _profile_program(prog: Any, mg: ModelGraph, runs: int) -> None:
    """Time every node (mean over ``runs`` executions at the example sizes)."""
    import time

    from ..jit.graph import Executor

    rng = np.random.default_rng(0)
    dims = dict(prog.example_dims)
    feeds = []
    for spec in prog.inputs:
        shape = [dims.get(s, 1) if isinstance(s, str) else s for s in spec.shape]
        feeds.append(rng.standard_normal(shape).astype(spec.dtype) if spec.dtype.kind == "f"
                     else np.zeros(shape, dtype=spec.dtype))
    ex = Executor(prog.graph)
    consts = {k: np.asarray(v) for k, v in prog.graph.constants.items()}
    try:
        ex.run(feeds, consts, dims)  # warm-up
        acc = [0.0] * len(prog.graph.nodes)
        t0 = time.perf_counter()
        for _ in range(runs):
            ex.run(feeds, consts, dims, profile=acc)
        total = (time.perf_counter() - t0) / runs
    except Exception as e:  # noqa: BLE001
        mg.notes.append(f"Profiling failed: {e}")
        return
    for node, secs in zip(mg.nodes, acc):
        node["profile_ms"] = secs / runs * 1e3
    mg.properties["profile"] = (f"{total * 1e3:.3f} ms per run (mean of {runs}, inputs at "
                                + (", ".join(f"{k}={v}" for k, v in dims.items()) or "static shapes") + ")")


# --------------------------------------------------------------------------- #
# ONNX
# --------------------------------------------------------------------------- #
def _onnx_dtype(elem: int) -> Optional[str]:
    from ..onnx._proto import ONNX_TO_NP, DataType

    if elem == DataType.BFLOAT16:
        return "bfloat16"
    if elem == DataType.STRING:
        return "string"
    dt = ONNX_TO_NP.get(elem)
    return str(dt) if dt is not None else None


def _value_infos(infos: list[dict]) -> dict[str, tuple[Optional[str], Optional[list]]]:
    out = {}
    for vi in infos:
        tt = (vi.get("type") or {}).get("tensor_type")
        if not tt:
            out[vi.get("name", "")] = (None, None)
            continue
        shape = None
        if "shape" in tt:
            shape = []
            for d in tt["shape"].get("dim", []):
                shape.append(int(d["dim_value"]) if "dim_value" in d else d.get("dim_param") or "?")
        out[vi.get("name", "")] = (_onnx_dtype(tt.get("elem_type", 0)), shape)
    return out


def _onnx_attr(a: dict) -> str:
    from ..onnx._proto import AttrType

    t = a.get("type", 0)
    if t == AttrType.FLOAT or (not t and "f" in a):
        return _fmt_value(float(a.get("f", 0.0)))
    if t == AttrType.INT or (not t and "i" in a):
        return str(int(a.get("i", 0)))
    if t == AttrType.STRING:
        return _fmt_value(a.get("s", b""))
    if t == AttrType.TENSOR:
        return _tensor_attr(a.get("t", {}))
    if t == AttrType.GRAPH:
        return f"<graph {a.get('g', {}).get('name', '')}: {len(a.get('g', {}).get('node', []))} nodes>"
    if t == AttrType.FLOATS:
        return _fmt_value([float(f) for f in a.get("floats", [])])
    if t == AttrType.INTS:
        return _fmt_value([int(i) for i in a.get("ints", [])])
    if t == AttrType.STRINGS:
        return _fmt_value([s.decode("utf-8", "replace") for s in a.get("strings", [])])
    if t == AttrType.TENSORS:
        return "[" + ", ".join(_tensor_attr(x) for x in a.get("tensors", [])) + "]"
    if t == AttrType.GRAPHS:
        return f"<{len(a.get('graphs', []))} graphs>"
    return "?"


def _tensor_attr(tp: dict) -> str:
    from ..onnx._proto import tensor_to_numpy

    try:
        arr = tensor_to_numpy(tp)
    except Exception:  # noqa: BLE001
        return f"<tensor {_onnx_dtype(tp.get('data_type', 0))} {list(tp.get('dims', []))}>"
    return _fmt_value(arr) if arr.size <= 16 else f"<tensor {arr.dtype} {list(arr.shape)}>"


def _infer_onnx_shapes(data: bytes) -> Optional[dict]:
    """Use the optional ``onnx`` package's shape inference when it is installed."""
    try:
        import onnx
        from onnx import shape_inference
    except ImportError:
        return None
    try:
        model = shape_inference.infer_shapes(onnx.load_from_string(data))
    except Exception:  # noqa: BLE001 - e.g. custom domains, external data
        return None
    from ..onnx._proto import decode

    g = decode("ModelProto", model.SerializeToString()).get("graph", {})
    return _value_infos(g.get("value_info", []))


def _from_onnx(data: bytes, name: str, base_dir: str = "") -> ModelGraph:
    from ..onnx._proto import decode, tensor_to_numpy

    model = decode("ModelProto", data)
    g = model.get("graph", {})
    mg = ModelGraph("onnx", name)
    infos = _value_infos(g.get("input", []) + g.get("output", []) + g.get("value_info", []))
    produced = {o for n in g.get("node", []) for o in n.get("output", []) if o}
    missing = [o for o in produced if o not in infos]
    if missing and len(data) < (1 << 31):
        inferred = _infer_onnx_shapes(data)
        if inferred:
            for k, v in inferred.items():
                infos.setdefault(k, v)
            mg.notes.append("Intermediate shapes were inferred with onnx.shape_inference.")
        elif len(missing) > 0.5 * max(len(produced), 1):
            mg.notes.append("The file records few intermediate shapes (install `onnx` to infer them).")

    init_names = set()
    for tp in g.get("initializer", []):
        nm = tp.get("name", "")
        init_names.add(nm)
        t = mg.tensor(nm, _onnx_dtype(tp.get("data_type", 0)), [int(d) for d in tp.get("dims", [])], "initializer")
        try:
            t["stats"] = tensor_stats(tensor_to_numpy(tp, base_dir))
        except Exception as e:  # noqa: BLE001 - external data not found, strings, ...
            t["stats"] = {"size": int(np.prod(t["shape"])) if t["shape"] else 1, "error": str(e)}
    for vi in g.get("input", []):
        nm = vi.get("name", "")
        if nm in init_names:  # IR < 4 lists initializers among the inputs
            continue
        dt, shp = infos.get(nm, (None, None))
        mg.tensor(nm, dt, shp, "input")
        mg.inputs.append(nm)
    for k, n in enumerate(g.get("node", [])):
        op = n.get("op_type", "?")
        ins = n.get("input", [])
        nname = n.get("name", "") or f"{op}_{k}"
        scope = nname.strip("/").rsplit("/", 1)[0] if nname.startswith("/") and nname.count("/") >= 2 else ""
        node = {"op": op, "name": nname, "domain": n.get("domain", ""),
                "scope": scope, "module": "", "doc": n.get("doc_string", ""),
                "attrs": {a.get("name", ""): _onnx_attr(a) for a in n.get("attribute", [])},
                "inputs": [], "outputs": []}
        for j, t in enumerate(ins):
            if not t:  # omitted optional input
                continue
            dt, shp = infos.get(t, (None, None))
            mg.tensor(t, dt, shp)
            node["inputs"].append({"label": _input_label(_ONNX_INPUTS, op, j, len(ins)), "tensor": t})
        outs = n.get("output", [])
        for j, t in enumerate(outs):
            if not t:
                continue
            dt, shp = infos.get(t, (None, None))
            mg.tensor(t, dt, shp)
            names = _ONNX_OUTPUTS.get(op)
            label = names[j] if names and j < len(names) else ("output" if len(outs) == 1 else f"output_{j}")
            node["outputs"].append({"label": label, "tensor": t})
        if op == "Constant":
            for a in n.get("attribute", []):
                if a.get("name") == "value" and outs:
                    try:
                        arr = tensor_to_numpy(a.get("t", {}))
                        mg.tensor(outs[0], str(arr.dtype), list(arr.shape))["stats"] = tensor_stats(arr)
                    except Exception:  # noqa: BLE001
                        pass
        mg.nodes.append(node)
    for vi in g.get("output", []):
        nm = vi.get("name", "")
        dt, shp = infos.get(nm, (None, None))
        t = mg.tensor(nm, dt, shp)
        t["is_output"] = True
        mg.outputs.append(nm)
    mg._link()
    for nm in mg.outputs:
        if mg.tensors[nm]["kind"] == "value":
            mg.tensors[nm]["kind"] = "output"

    opsets = ", ".join(f"{o.get('domain') or 'ai.onnx'} v{o.get('version', '?')}"
                       for o in model.get("opset_import", []))
    producer = " ".join(x for x in (model.get("producer_name", ""), model.get("producer_version", "")) if x)
    mg.properties.update({
        "format": f"ONNX v{model.get('ir_version', '?')}",
        "producer": producer or "unknown",
        "opset": opsets or "unknown",
        "graph name": g.get("name", ""),
    })
    for key in ("domain", "model_version", "doc_string"):
        if model.get(key):
            mg.properties[key.replace("_", " ")] = model[key]
    if g.get("doc_string"):
        mg.properties["graph doc"] = g["doc_string"]
    for p in model.get("metadata_props", []):
        val = p.get("value", "")
        try:
            val = json.loads(val)
        except (ValueError, TypeError):
            pass
        mg.metadata[p.get("key", "")] = val
    if any(n.get("domain") not in ("", "ai.onnx", None) for n in g.get("node", [])):
        mg.notes.append("The model uses custom operator domains.")
    if any(a.get("type") in (5, 11) for n in g.get("node", []) for a in n.get("attribute", [])):
        mg.notes.append("Control-flow subgraphs (If/Loop/Scan bodies) are listed as attributes, not drawn.")
    return mg


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def load_graph(model: Any, example_inputs: Any = None, *, name: Optional[str] = None, optimize: bool = False,
               profile: Union[bool, int] = False, dims: Optional[dict[str, int]] = None,
               **export_kwargs: Any) -> ModelGraph:
    """Read a model for viewing.

    Args:
        model: a path to an ``.axm`` / ``.onnx`` file, the file's bytes, an
            :class:`~axyvora.deploy.ExportedProgram`, or an ``nn.Module`` / function
            (traced with ``example_inputs``; extra keyword arguments go to :func:`axyvora.export`).
        name: display name (default: the file name).
        optimize: show the graph after the compiler's fusion passes (``.axm`` / Modules only).
        profile: time every node over this many runs (``True`` = 20) and overlay the timings
            (``.axm`` / Modules only).
        dims: sizes for dynamic dimensions used to probe shapes and profile, e.g. ``{"batch": 8}``.
    """
    from ..deploy import ExportedProgram

    runs = 20 if profile is True else int(profile or 0)
    size = None
    if isinstance(model, (str, os.PathLike)):
        path = os.fspath(model)
        with open(path, "rb") as f:
            data = f.read()
        size = len(data)
        name = name or os.path.basename(path)
        base_dir = os.path.dirname(os.path.abspath(path))
        mg = _from_bytes(data, name, base_dir, optimize=optimize, profile=runs, dims=dims)
        mg.properties["file"] = os.path.abspath(path)
    elif isinstance(model, (bytes, bytearray, memoryview)):
        data = bytes(model)
        size = len(data)
        mg = _from_bytes(data, name or "model", "", optimize=optimize, profile=runs, dims=dims)
    elif isinstance(model, ExportedProgram):
        mg = _from_program(model, name or "model", optimize=optimize, profile=runs, dims=dims)
    else:
        if example_inputs is None:
            raise ValueError("example_inputs are required to view a Module or function")
        from ..deploy import export

        prog = export(model, example_inputs, **export_kwargs)
        mg = _from_program(prog, name or type(model).__name__, optimize=optimize, profile=runs, dims=dims)
    if size is not None:
        mg.properties["file size"] = f"{size / 1e6:.2f} MB" if size >= 1e5 else f"{size / 1e3:.1f} kB"
    return mg


def _from_bytes(data: bytes, name: str, base_dir: str, *, optimize: bool, profile: int,
                dims: Optional[dict[str, int]]) -> ModelGraph:
    if data[:2] == b"PK":  # zip container: .axm
        from ..deploy import ExportedProgram

        try:
            prog = ExportedProgram.from_bytes(data)
        except (KeyError, zipfile.BadZipFile) as e:
            raise ValueError(f"{name}: not an Axyvora .axm file ({e})") from e
        mg = _from_program(prog, name, optimize=optimize, profile=profile, dims=dims)
        try:
            with zipfile.ZipFile(__import__("io").BytesIO(data)) as zf:
                mg.properties["created"] = json.loads(zf.read("graph.json")).get("created", "")
        except Exception:  # noqa: BLE001
            pass
        return mg
    if optimize or profile:
        raise ValueError("optimize/profile need an .axm model: convert first with `axyvora convert model.onnx "
                         "model.axm`")
    try:
        return _from_onnx(data, name, base_dir)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"{name}: could not read the file as ONNX or .axm ({e})") from e
