"""Export models to portable graph files and run them in production.

``ax.export(model, example_inputs)`` traces a model into a static graph of
primitive ops, optimises it (identity elimination, constant folding, dead-code
elimination) and packages it with its weights into a single ``.axm`` file
(a zip with ``graph.json`` + ``weights.safetensors``).

:class:`InferenceSession` executes such files with nothing but NumPy and the
Axyvora op kernels: no Python model code, no autograd, thread-safe, with
liveness-based buffer freeing.

:func:`to_javascript` writes a model (MLP, CNN, Transformer encoder, LSTM, ...) as a dependency-free
JavaScript module for browsers and Node; :func:`to_cpp` writes the same models as one self-contained
C++17 header.

Dynamic dimensions (``dynamic_batch=True`` or ``dynamic_axes``) are inferred by
re-tracing with different sizes and fitting every shape-dependent attribute as
an integer polynomial of the named dimensions (e.g. ``batch*seq``).  Models whose
op *structure* depends on a size (e.g. a Python loop over time steps) cannot be
made dynamic along that axis; export raises an explanatory error instead.
"""

from __future__ import annotations

import io
import itertools
import json
import os
import tempfile
import zipfile
import zlib
from typing import Any, Optional, Sequence, Union

import numpy as np

from . import dtypes as _dtypes
from ._tensor import Tensor, _make
from ._version import __version__
from .jit.api import trace
from .jit.graph import (
    NULL_CTX,
    Executor,
    Graph,
    Sym,
    decode_attr,
    decode_tree,
    encode_attr,
    encode_tree,
    has_sym,
    resolve,
    resolve_function,
)
from .jit.tracer import RANDOM_OPS, Node, scope_stack
from .serialization import FILE_MODE, export_time, load_safetensors_bytes, safetensors_bytes, zip_entry
from .tree import tree_unflatten

__all__ = ["export", "load_model", "ExportedProgram", "InferenceSession", "TensorSpec", "ExportError", "to_javascript",
           "to_cpp"]

FORMAT = "axyvora.axm/1"
NO_FOLD = {"Dequantize"}


class ExportError(RuntimeError):
    pass


class TensorSpec:
    """Name, dtype and shape (ints, or strings naming dynamic dimensions) of a graph input/output."""

    __slots__ = ("name", "dtype", "shape")

    def __init__(self, name: str, dtype: Any, shape: Sequence[Union[int, str]]) -> None:
        self.name, self.dtype, self.shape = name, np.dtype(dtype), tuple(shape)

    def to_json(self) -> dict:
        return {"name": self.name, "dtype": self.dtype.name, "shape": list(self.shape)}

    @classmethod
    def from_json(cls, d: dict) -> "TensorSpec":
        return cls(d["name"], d["dtype"], d["shape"])

    def __repr__(self) -> str:
        dims = ", ".join(str(s) for s in self.shape)
        return f"{self.name}: {self.dtype.name}[{dims}]"


# --------------------------------------------------------------------------- #
# dynamic-shape inference
# --------------------------------------------------------------------------- #
def _resize(arr: np.ndarray, axes: dict[int, str], sizes: dict[str, int]) -> np.ndarray:
    for axis, name in axes.items():
        n = sizes[name]
        if arr.shape[axis] == 0:  # nothing to repeat: an empty example batch
            arr = np.zeros(arr.shape[:axis] + (1,) + arr.shape[axis + 1:], arr.dtype)
        arr = np.take(arr, np.arange(n) % arr.shape[axis], axis=axis)
    return arr


def _variants(base: dict[str, int]) -> list[dict[str, int]]:
    names = sorted(base)
    out = []
    for name in names:
        for delta in (1, 2):
            v = dict(base)
            v[name] = base[name] + delta
            out.append(v)
    out.append({n: base[n] + 3 for n in names})
    out.append({n: base[n] + (5 if i % 2 == 0 else 4) for i, n in enumerate(names)})
    return out


def _basis(names: list[str]) -> list[tuple[str, ...]]:
    mons: list[tuple[str, ...]] = [()] + [(n,) for n in names]
    mons += [tuple(c) for c in itertools.combinations(names, 2)]
    if len(names) >= 3:
        mons.append(tuple(names))
    return mons


def _fit(obs: list[tuple[dict[str, int], int]], names: list[str]) -> Optional[Sym]:
    basis = _basis(names)
    a = np.array([[np.prod([d[n] for n in mono]) if mono else 1 for mono in basis] for d, _ in obs], dtype=np.float64)
    b = np.array([v for _, v in obs], dtype=np.float64)
    coef = np.linalg.lstsq(a, b, rcond=None)[0]
    coef = np.round(coef).astype(np.int64)
    if not np.array_equal(a @ coef, b):
        return None
    return Sym((int(c), mono) for c, mono in zip(coef, basis) if c != 0)


def _walk_diff(values: list[Any], path: tuple, out: dict) -> None:
    """Record attribute positions whose values differ between traces."""
    first = values[0]
    if all(type(v) is type(first) for v in values) and isinstance(first, (tuple, list)):
        if any(len(v) != len(first) for v in values):
            raise ExportError("attribute structure depends on a dynamic dimension")
        for i in range(len(first)):
            _walk_diff([v[i] for v in values], path + (i,), out)
        return
    if all(type(v) is type(first) for v in values) and isinstance(first, dict):
        for k in first:
            _walk_diff([v[k] for v in values], path + (k,), out)
        return
    if all(_eq(v, first) for v in values[1:]):
        return
    if all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in values):
        out[path] = [int(v) for v in values]
        return
    raise ExportError(f"a non-integer attribute changes with the dynamic dimensions: {values[:3]}")


def _eq(a: Any, b: Any) -> bool:
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001
        return a is b


def _set_path(obj: Any, path: tuple, value: Any) -> Any:
    if not path:
        return value
    key, rest = path[0], path[1:]
    if isinstance(obj, tuple):
        lst = list(obj)
        lst[key] = _set_path(lst[key], rest, value)
        return tuple(lst)
    if isinstance(obj, list):
        obj = list(obj)
        obj[key] = _set_path(obj[key], rest, value)
        return obj
    new = dict(obj)
    new[key] = _set_path(new[key], rest, value)
    return new


# --------------------------------------------------------------------------- #
# optimisation helpers
# --------------------------------------------------------------------------- #
def _fold_constants(graph: Graph, consts: dict[int, np.ndarray], no_fold: set[str]) -> None:
    """Pre-compute nodes whose inputs are all constants (in place)."""
    keep = []
    for n in graph.nodes:
        foldable = (n.op not in RANDOM_OPS and n.op not in no_fold and not has_sym(n.attrs)
                    and all(i in consts for i in n.inputs))
        if foldable:
            fn = n.fn if n.fn is not None else resolve_function(n.op)
            try:
                val = np.asarray(fn.forward(NULL_CTX, *[consts[i] for i in n.inputs], **n.attrs))
            except Exception:  # noqa: BLE001 - leave the node in the graph
                keep.append(n)
                continue
            in_bytes = sum(consts[i].nbytes for i in n.inputs)
            if val.nbytes <= max(4 * in_bytes, 1 << 20):
                consts[n.output] = np.asarray(val, order="C")  # (ascontiguousarray would make 0-d values 1-d)
                continue
        keep.append(n)
    graph.nodes = keep
    graph.constants = {k: v for k, v in consts.items()}


# --------------------------------------------------------------------------- #
# exported program
# --------------------------------------------------------------------------- #
class ExportedProgram:
    """A self-contained, serialisable inference graph with its weights."""

    def __init__(self, graph: Graph, weights: dict[str, np.ndarray], const_names: dict[int, str],
                 inputs: list[TensorSpec], outputs: list[TensorSpec], out_tree: Any, metadata: dict,
                 example_dims: Optional[dict[str, int]] = None, modules: Optional[dict[str, str]] = None) -> None:
        self.graph, self.weights, self.const_names = graph, weights, const_names
        self.inputs, self.outputs, self.out_tree, self.metadata = inputs, outputs, out_tree, metadata
        #: sizes the dynamic dimensions had in the example inputs (used to probe the graph)
        self.example_dims = dict(example_dims or {})
        #: module path -> class name, for the ``scope`` recorded on each node (``{}`` for functions)
        self.modules = dict(modules or {})

    def manifest(self) -> dict:
        return {
            "format": FORMAT,
            "producer": f"axyvora-ml {__version__}",
            "created": export_time(),  # SOURCE_DATE_EPOCH when set: the same model gives the same file
            "metadata": self.metadata,
            "inputs": [s.to_json() for s in self.inputs],
            "outputs": [s.to_json() for s in self.outputs],
            "output_tree": encode_tree(self.out_tree),
            "example_dims": self.example_dims,
            "graph": {
                "inputs": self.graph.inputs,
                "outputs": self.graph.outputs,
                "constants": {str(v): name for v, name in self.const_names.items()},
                "nodes": [_node_json(n) for n in self.graph.nodes],
                **({"modules": self.modules} if self.modules else {}),
            },
        }

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(zip_entry("graph.json"), json.dumps(self.manifest(), indent=1),
                        compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr(zip_entry("weights.safetensors"), safetensors_bytes(self.weights),
                        compress_type=zipfile.ZIP_STORED)
        return buf.getvalue()

    def save(self, path: str) -> str:
        """Write the ``.axm`` file atomically; returns the path."""
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=d, suffix=".axm.part")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(self.to_bytes())
            os.chmod(tmp, FILE_MODE)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        return path

    @classmethod
    def from_bytes(cls, data: bytes, path: str = "") -> "ExportedProgram":
        """Parse the contents of an ``.axm`` file (``path`` is only used in error messages)."""
        manifest, weights = _read_axm(data, path)
        g = manifest["graph"]
        nodes = _nodes_from_json(g["nodes"])
        const_names = {int(v): name for v, name in g["constants"].items()}
        graph = Graph(nodes, g["inputs"], g["outputs"], {v: weights[name] for v, name in const_names.items()})
        return cls(graph, weights, const_names, [TensorSpec.from_json(d) for d in manifest["inputs"]],
                   [TensorSpec.from_json(d) for d in manifest["outputs"]], decode_tree(manifest["output_tree"]),
                   manifest.get("metadata", {}), manifest.get("example_dims"), g.get("modules"))

    @classmethod
    def load(cls, path: str) -> "ExportedProgram":
        """Read an ``.axm`` file back into an :class:`ExportedProgram` (e.g. to convert it to ONNX)."""
        with open(path, "rb") as f:
            return cls.from_bytes(f.read(), os.fspath(path))

    def session(self, **kwargs: Any) -> "InferenceSession":
        return InferenceSession(self, **kwargs)

    def num_weights(self) -> int:
        return int(sum(w.size for w in self.weights.values()))

    def value_shapes(self) -> Optional[dict[int, tuple[np.dtype, tuple]]]:
        """dtype and shape of every graph value, found by running the graph on synthetic inputs.

        Dynamic axes are given by name (``"batch"``, ``"2*seq"``, ...) or ``"?"`` when the size
        is not a polynomial of the dynamic dimensions. Returns ``None`` if the graph cannot be
        probed at some of the sizes tried.
        """
        base = dict(self.example_dims)
        try:
            dtypes, shapes = _probe_values(self, base)
            alt = _probe_values(self, base, alt=True)[1]
            obs = [(base, shapes)] + [(sizes, _probe_values(self, sizes)[1]) for sizes in _variants(base)]
        except Exception:  # noqa: BLE001 - e.g. a size the model cannot run at
            return None
        for v, spec in zip(self.graph.outputs, self.outputs):  # data-dependent output shapes: don't guess
            got = shapes.get(v, ())
            if len(got) != len(spec.shape) or any(isinstance(d, int) and d != g for d, g in zip(spec.shape, got)):
                return None
        names = sorted(base)
        out: dict[int, tuple[np.dtype, tuple]] = {}
        for v, shape in shapes.items():
            dims: list[Union[int, str]] = []
            for ax, size in enumerate(shape):
                seen = [(d, sh[v][ax]) for d, sh in obs if len(sh[v]) == len(shape)]
                if len(alt[v]) != len(shape) or alt[v][ax] != size:  # depends on the input values
                    dims.append("?")
                elif len(seen) == len(obs) and all(x == size for _, x in seen):
                    dims.append(int(size))
                else:
                    sym = _fit(seen, names) if len(seen) == len(obs) else None
                    dims.append(repr(sym) if sym is not None else "?")
            out[v] = (dtypes[v], tuple(dims))
        return out

    def summary(self) -> str:
        lines = ["ExportedProgram", "  inputs:"]
        lines += [f"    {s}" for s in self.inputs]
        lines.append("  outputs:")
        lines += [f"    {s}" for s in self.outputs]
        nbytes = sum(w.nbytes for w in self.weights.values())
        lines.append(f"  weights: {len(self.weights)} tensors, {self.num_weights():,} values, {nbytes / 1e6:.2f} MB")
        counts = self.graph.op_counts()
        lines.append(f"  nodes: {len(self.graph.nodes)}  (" + ", ".join(f"{k}x{v}" for k, v in counts.items()) + ")")
        return "\n".join(lines)

    __repr__ = summary


def _node_json(n: Node) -> dict:
    d = {"op": n.op, "inputs": n.inputs, "attrs": encode_attr(n.attrs), "out": n.output}
    if n.scope:
        d["scope"] = n.scope
    return d


def _nodes_from_json(nodes: list[dict]) -> list[Node]:
    return [Node(n["op"], resolve_function(n["op"]), list(n["inputs"]), decode_attr(n["attrs"]), int(n["out"]),
                 n.get("scope", "")) for n in nodes]


def _probe_values(prog: "ExportedProgram", dims: dict[str, int],
                  alt: bool = False) -> tuple[dict[int, np.dtype], dict[int, tuple]]:
    """Run the graph once on synthetic inputs; record every value's dtype and shape.

    ``alt`` uses different input values (to detect shapes that depend on the data).
    """
    rng = np.random.default_rng(1 if alt else 0)
    env: dict[int, Any] = {}
    for v, spec in zip(prog.graph.inputs, prog.inputs):
        shape = [dims.get(s, 2) if isinstance(s, str) else s for s in spec.shape]
        if spec.dtype.kind == "f":
            env[v] = rng.uniform(-1.0 if alt else 0.1, 1.0, size=shape).astype(spec.dtype)
        elif spec.dtype.kind == "b" and alt:
            env[v] = np.ones(shape, dtype=spec.dtype)
        else:
            env[v] = np.zeros(shape, dtype=spec.dtype)
    for v, arr in prog.graph.constants.items():
        env[v] = np.asarray(arr)
    from .random import get_rng_state, set_rng_state

    rng_state = get_rng_state()  # random ops in the graph must not advance the global generator
    try:
        with np.errstate(all="ignore"):
            for node in prog.graph.nodes:
                fn = node.fn if node.fn is not None else resolve_function(node.op)
                attrs = resolve(node.attrs, dims) if has_sym(node.attrs) else node.attrs
                env[node.output] = np.asarray(fn.forward(NULL_CTX, *[env[i] for i in node.inputs], **attrs))
    finally:
        set_rng_state(rng_state)
    return {k: np.asarray(a).dtype for k, a in env.items()}, {k: np.shape(a) for k, a in env.items()}


class _module_scopes:
    """While tracing, record which submodule (dotted path) each op ran in."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.types: dict[str, str] = {}

    def __enter__(self) -> "_module_scopes":
        stack = scope_stack()
        self.depth = len(stack)
        self.handles = []
        for name, mod in self.model.named_modules():
            if not name:
                continue
            self.types[name] = type(mod).__name__

            def pre(m: Any, args: Any, _n: str = name) -> None:
                stack.append(_n)

            def post(m: Any, args: Any, out: Any, _n: str = name) -> None:
                if stack and stack[-1] == _n:
                    stack.pop()

            self.handles += [mod.register_forward_pre_hook(pre), mod.register_forward_hook(post)]
        return self

    def __exit__(self, *exc: object) -> None:
        for h in self.handles:
            h.remove()
        del scope_stack()[self.depth:]


def _read_entry(zf: zipfile.ZipFile, name: str) -> bytes:
    info = zf.getinfo(name)
    if info.file_size > max(64 << 20, 200 * info.compress_size):
        raise ValueError(f"{name} would unpack from {info.compress_size:,} to {info.file_size:,} bytes")
    return zf.read(info)


def _read_axm(data: bytes, path: str = "") -> tuple[dict, dict[str, np.ndarray]]:
    """Read and check an ``.axm`` file; a damaged or malformed one raises ValueError, whatever is wrong with it."""
    where = f"{path}: " if path else ""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            manifest = json.loads(_read_entry(zf, "graph.json").decode("utf-8"))
            weights, _ = load_safetensors_bytes(_read_entry(zf, "weights.safetensors"))
    except (zipfile.BadZipFile, zlib.error, KeyError, ValueError, RuntimeError, RecursionError, EOFError) as e:
        raise ValueError(f"{where}not a valid .axm file, or a damaged one ({e.args[0] if e.args else e})") from e
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        found = manifest.get("format") if isinstance(manifest, dict) else manifest
        raise ValueError(f"{where}unsupported model format {found!r}")
    try:
        _check_manifest(manifest, weights)
    except ValueError as e:
        raise ValueError(f"{where}malformed model graph: {e}") from None
    except (KeyError, TypeError, AttributeError, IndexError, RecursionError) as e:
        raise ValueError(f"{where}malformed model graph ({type(e).__name__}: {e})") from None
    return manifest, weights


def _check_manifest(manifest: dict, weights: dict[str, np.ndarray]) -> None:
    """Raise if the graph cannot be executed as written: values must be defined once and before their use."""
    g = manifest["graph"]
    specs = [[TensorSpec.from_json(d) for d in manifest[k]] for k in ("inputs", "outputs")]
    for spec in specs[0] + specs[1]:
        if spec.dtype.kind not in "biufc":
            raise ValueError(f"{spec.name!r} has dtype {spec.dtype}")
        if not all(isinstance(d, str) or (type(d) is int and d >= 0) for d in spec.shape):
            raise ValueError(f"{spec.name!r} has shape {list(spec.shape)}")
    if len(specs[0]) != len(g["inputs"]) or len(specs[1]) != len(g["outputs"]):
        raise ValueError("the numbers of named and of graph inputs or outputs differ")
    tree = decode_tree(manifest["output_tree"])
    if tree.num_leaves != len(g["outputs"]):
        raise ValueError(f"{len(g['outputs'])} outputs do not fit the output structure")
    nodes, constants = g["nodes"], {int(v): name for v, name in g["constants"].items()}
    limit = 1_000_000 + 1000 * (len(nodes) + len(constants) + len(g["inputs"]))  # ids size the value table
    defined: set = set()

    def define(v: Any, what: str) -> None:
        if type(v) is not int or not 0 <= v < limit:
            raise ValueError(f"{what} has the value id {v!r}")
        if v in defined:
            raise ValueError(f"value {v} is defined twice")
        defined.add(v)

    for v in g["inputs"]:
        define(v, "an input")
    for v, name in constants.items():
        define(v, "a constant")
        if name not in weights:
            raise ValueError(f"the weights lack {name!r}")
    for i, n in enumerate(nodes):
        what = f"node {i} ({n['op']})"
        for v in n["inputs"]:
            if type(v) is not int or v not in defined:
                raise ValueError(f"{what} uses value {v!r} before it is defined")
        attrs = decode_attr(n["attrs"])
        if not isinstance(attrs, dict):
            raise ValueError(f"{what} has no attribute dictionary")
        define(n["out"], what)
    for v in g["outputs"]:
        if type(v) is not int or v not in defined:
            raise ValueError(f"output value {v!r} is not defined")


def _as_array(x: Any) -> np.ndarray:
    if isinstance(x, Tensor):
        return x.numpy()
    return np.asarray(x)


def export(model: Any, example_inputs: Any, path: Optional[str] = None, *,
           input_names: Optional[Sequence[str]] = None, output_names: Optional[Sequence[str]] = None,
           dynamic_batch: bool = False, dynamic_axes: Optional[dict] = None, metadata: Optional[dict] = None,
           optimize: bool = True) -> ExportedProgram:
    """Trace ``model`` (a Module or function) into a portable :class:`ExportedProgram`.

    Args:
        model: ``nn.Module`` (exported in eval mode) or a function of tensors.
        example_inputs: a tensor/array or tuple of them.
        path: if given, the ``.axm`` file is written there.
        input_names: one per example input (default ``input``, or ``input_0``, ``input_1``, ...).
        output_names: names of the outputs, in order; outputs without one are called ``output_<i>``.
        dynamic_batch: make axis 0 of every input a dynamic ``"batch"`` dimension.
        dynamic_axes: ``{input_name_or_index: {axis: "dim_name"}}`` for finer control.
        metadata: JSON-serialisable dict stored in the file (labels, version, ...).
    """
    from .nn.modules.module import Module

    examples = (example_inputs,) if isinstance(example_inputs, (Tensor, np.ndarray)) else tuple(example_inputs)
    arrays = [_as_array(x) for x in examples]
    for i, a in enumerate(arrays):
        if a.dtype == np.float64 and isinstance(examples[i], (list, tuple, float)):
            arrays[i] = a.astype(_dtypes.get_default_dtype())
    if input_names is None:
        input_names = ["input"] if len(arrays) == 1 else [f"input_{i}" for i in range(len(arrays))]
    input_names = list(input_names)
    if len(input_names) != len(arrays):
        raise ValueError("input_names must match the number of example inputs")

    dyn: dict[int, dict[int, str]] = {}
    if dynamic_batch:
        for i, a in enumerate(arrays):
            if a.ndim:
                dyn[i] = {0: "batch"}
    for key, axes in (dynamic_axes or {}).items():
        if key not in (input_names if isinstance(key, str) else range(len(arrays))):
            raise ValueError(f"dynamic_axes: there is no input {key!r}; the inputs are {input_names} (see input_names)")
        idx = input_names.index(key) if isinstance(key, str) else int(key)
        ndim = arrays[idx].ndim
        for ax, name in axes.items():
            if not -ndim <= int(ax) < ndim:
                raise ValueError(f"dynamic_axes: {input_names[idx]!r} has shape {arrays[idx].shape}, no axis {ax}")
            dyn.setdefault(idx, {})[int(ax) % ndim] = str(name)
    base_sizes: dict[str, int] = {}
    for i, axes in dyn.items():
        for ax, name in axes.items():
            size = arrays[i].shape[ax]
            if base_sizes.setdefault(name, size) != size:
                raise ValueError(f"dynamic dimension {name!r} has inconsistent example sizes")

    is_module = isinstance(model, Module)
    fn = model
    names: dict[int, str] = {}
    if is_module:
        names = {id(t): n for n, t in itertools.chain(model.named_parameters(), model.named_buffers())}
        prev_modes = [(m, m.training) for m in model.modules()]
        model.eval()
    scopes = _module_scopes(model) if is_module else None
    try:
        if scopes is not None:
            scopes.__enter__()
        base = trace(fn, *[_make(a) for a in arrays])
        if base.statics:
            raise ExportError("exported functions must return tensors only (found non-tensor outputs)")
        graph = base.graph
        out_shapes_obs: list[list[tuple[dict, tuple]]] = [[(base_sizes, t.shape)] for t in base.out_tensors]
        if base_sizes:
            graph = _make_dynamic(fn, arrays, dyn, base_sizes, base, out_shapes_obs)
    finally:
        if scopes is not None:
            scopes.__exit__()
        if is_module:
            for m, mode in prev_modes:
                m.__dict__["training"] = mode

    # snapshot constants, name them, optimise
    consts = {v: np.array(t.data) for v, t in graph.constants.items()}
    const_src = {v: names.get(id(t)) for v, t in graph.constants.items()}
    if optimize:
        graph.eliminate_identities()
        graph.dead_code_elimination()
        graph.constants = consts
        _fold_constants(graph, consts, NO_FOLD)
        graph.dead_code_elimination()
    else:
        graph.constants = consts
    const_names: dict[int, str] = {}
    weights: dict[str, np.ndarray] = {}
    dedupe: dict[tuple, str] = {}
    for v, arr in graph.constants.items():
        key = (arr.dtype.str, arr.shape, arr.tobytes()) if arr.size <= 256 else None
        if key is not None and key in dedupe:
            const_names[v] = dedupe[key]
            continue
        name = const_src.get(v) or f"const_{v}"
        if name in weights:
            name = f"{name}_{v}"
        weights[name] = arr
        const_names[v] = name
        if key is not None:
            dedupe[key] = name

    in_specs = []
    for i, (a, nm) in enumerate(zip(arrays, input_names)):
        shape = [dyn.get(i, {}).get(ax, s) for ax, s in enumerate(a.shape)]
        in_specs.append(TensorSpec(nm, a.dtype, shape))
    n_out = len(base.out_tensors)
    if output_names is None:
        output_names = ["output"] if n_out == 1 else []
    if len(output_names) > n_out:
        raise ValueError(f"output_names has {len(output_names)} names, but the model has {n_out} output(s)")
    output_names = [*output_names, *(f"output_{i}" for i in range(len(output_names), n_out))]
    out_specs = []
    for nm, t, obs in zip(output_names, base.out_tensors, out_shapes_obs):
        shape: list[Union[int, str]] = []
        for ax in range(t.ndim):
            vals = [s[ax] for _, s in obs]
            if all(v == vals[0] for v in vals):
                shape.append(int(vals[0]))
            else:
                sym = _fit([(d, s[ax]) for d, s in obs], sorted(base_sizes))
                shape.append(repr(sym) if sym is not None else "?")
        out_specs.append(TensorSpec(nm, t.dtype, shape))
    for kind, specs in (("input", in_specs), ("output", out_specs)):
        if len({s.name for s in specs}) != len(specs):  # run_dict and the server would drop all but one
            raise ValueError(f"{kind}_names must be different, got {[s.name for s in specs]}")

    used = {n.scope for n in graph.nodes if n.scope}
    modules = {k: v for k, v in (scopes.types if scopes else {}).items()
               if k in used or any(u.startswith(k + ".") for u in used)}
    prog = ExportedProgram(graph, weights, const_names, in_specs, out_specs, base.out_def, dict(metadata or {}),
                           example_dims=base_sizes, modules=modules)
    if path is not None:
        prog.save(path)
    return prog


def _make_dynamic(fn: Any, arrays: list[np.ndarray], dyn: dict, base_sizes: dict, base: Any,
                  out_shapes_obs: list) -> Graph:
    names = sorted(base_sizes)
    variants = _variants(base_sizes)
    traces = []
    for sizes in variants:
        inputs = [_resize(a, dyn.get(i, {}), sizes) for i, a in enumerate(arrays)]
        try:
            tr = trace(fn, *[_make(a) for a in inputs])
        except Exception as e:  # noqa: BLE001
            raise ExportError(f"tracing with dynamic sizes {sizes} failed: {e}") from e
        traces.append((sizes, tr))
        for obs, t in zip(out_shapes_obs, tr.out_tensors):
            obs.append((sizes, t.shape))
    g0 = base.graph
    for _sizes, tr in traces:
        g = tr.graph
        if len(g.nodes) != len(g0.nodes) or any(a.op != b.op or a.inputs != b.inputs
                                                for a, b in zip(g0.nodes, g.nodes)):
            raise ExportError(
                f"the model's op structure changes when {names} change (e.g. a Python loop over a "
                "dynamic dimension). Export with static shapes or keep that axis static.")
        if g.outputs != g0.outputs or set(g.constants) != set(g0.constants):
            raise ExportError("graph outputs/constants differ between traces with different dynamic sizes")
        for v, t0 in g0.constants.items():
            t1 = g.constants[v]
            if t0 is not t1 and (t0.shape != t1.shape or not np.array_equal(t0.data, t1.data)):
                raise ExportError(
                    "a constant tensor depends on a dynamic dimension (e.g. `x / x.shape[0]` or a tensor "
                    "built from Python data inside forward). Use shape-agnostic ops such as mean().")
    new_nodes = []
    for k, n0 in enumerate(g0.nodes):
        diffs: dict[tuple, list[int]] = {}
        _walk_diff([n0.attrs] + [tr.graph.nodes[k].attrs for _, tr in traces], (), diffs)
        attrs = n0.attrs
        for path, values in diffs.items():
            obs = [(base_sizes, values[0])] + [(s, v) for (s, _), v in zip(traces, values[1:])]
            sym = _fit(obs, names)
            if sym is None:
                raise ExportError(
                    f"could not express attribute {path} of op {n0.op} (values {values}) as a polynomial of "
                    f"the dynamic dimensions {names}")
            attrs = _set_path(attrs, path, sym)
        new_nodes.append(Node(n0.op, n0.fn, n0.inputs, attrs, n0.output, n0.scope))
    return Graph(new_nodes, g0.inputs, g0.outputs, g0.constants)


# --------------------------------------------------------------------------- #
# runtime
# --------------------------------------------------------------------------- #
class InferenceSession:
    """Run an exported model: ``InferenceSession("model.axm").run(x)``.

    Args:
        source: path to an ``.axm`` file, raw bytes, or an :class:`ExportedProgram`.
        precompute: fold constant sub-graphs at load time (e.g. de-quantise int8
            weights once; faster, uses more memory).
        optimize: run the graph compiler's passes (BatchNorm/affine folding, LayerNorm,
            RMSNorm, attention and element-wise fusion — see :mod:`axyvora.compiler`).
            Results are equal up to floating-point rounding. ``optimization_report``
            describes what changed.
        passes: the compiler passes to run when ``optimize`` is true (default: all).
    """

    def __init__(self, source: Union[str, bytes, ExportedProgram], precompute: bool = True,
                 optimize: bool = False, passes: Optional[Sequence[str]] = None) -> None:
        if isinstance(source, ExportedProgram):
            manifest = json.loads(json.dumps(source.manifest()))
            weights = dict(source.weights)
        else:
            if isinstance(source, bytes):
                data = source
            else:
                with open(source, "rb") as f:
                    data = f.read()
            manifest, weights = _read_axm(data, "" if isinstance(source, bytes) else os.fspath(source))
        if manifest.get("format") != FORMAT:
            raise ValueError(f"unsupported model format {manifest.get('format')!r}")
        self.manifest = manifest
        self.metadata = manifest.get("metadata", {})
        self.inputs = [TensorSpec.from_json(d) for d in manifest["inputs"]]
        self.outputs = [TensorSpec.from_json(d) for d in manifest["outputs"]]
        self.out_tree = decode_tree(manifest["output_tree"])
        g = manifest["graph"]
        nodes = _nodes_from_json(g["nodes"])
        consts = {int(v): weights[name] for v, name in g["constants"].items()}
        graph = Graph(nodes, g["inputs"], g["outputs"], consts)
        if precompute:
            _fold_constants(graph, dict(consts), set())
            graph.dead_code_elimination()
        self.optimization_report: Optional[dict] = None
        if optimize:
            from .compiler.passes import DEFAULT_PASSES, optimize_graph

            graph.constants = {k: np.asarray(v) for k, v in graph.constants.items()}
            graph.input_types = [(s.dtype, len(s.shape)) for s in self.inputs]
            graph, self.optimization_report = optimize_graph(graph, passes or DEFAULT_PASSES)
        self.graph = graph
        self._consts = graph.constants
        self._executor = Executor(graph)

    @property
    def input_names(self) -> list[str]:
        return [s.name for s in self.inputs]

    @property
    def output_names(self) -> list[str]:
        return [s.name for s in self.outputs]

    def _prepare(self, values: Sequence[Any]) -> tuple[list[np.ndarray], dict[str, int]]:
        if len(values) != len(self.inputs):
            raise ValueError(f"expected {len(self.inputs)} inputs ({self.input_names}), got {len(values)}")
        arrays, dims = [], {}
        for spec, v in zip(self.inputs, values):
            arr = _as_array(v)
            if arr.dtype != spec.dtype:
                if arr.dtype.kind not in "biuf":
                    raise TypeError(f"input {spec.name!r}: expected {spec.dtype.name}, got {arr.dtype}")
                if spec.dtype.kind in "iu" and arr.dtype.kind == "f" and not np.all(np.mod(arr, 1) == 0):
                    raise TypeError(
                        f"input {spec.name!r}: expected integers ({spec.dtype.name}), got fractional values")
                if spec.dtype.kind in "iu" and arr.dtype.kind != "b" and arr.size \
                        and not np.can_cast(arr.dtype, spec.dtype):  # astype would wrap around silently
                    lo, hi, info = arr.min().item(), arr.max().item(), np.iinfo(spec.dtype)
                    if lo < info.min or hi > info.max:
                        raise ValueError(f"input {spec.name!r}: values from {lo:g} to {hi:g} do not fit "
                                         f"{spec.dtype.name}")
                arr = arr.astype(spec.dtype)
            if arr.ndim != len(spec.shape):
                raise ValueError(f"input {spec.name!r}: expected rank {len(spec.shape)} {list(spec.shape)}, "
                                 f"got shape {list(arr.shape)}")
            for ax, (want, got) in enumerate(zip(spec.shape, arr.shape)):
                if isinstance(want, str):
                    if dims.setdefault(want, got) != got:
                        raise ValueError(f"dimension {want!r} is {dims[want]} elsewhere but {got} for {spec.name!r}")
                elif want != got:
                    raise ValueError(f"input {spec.name!r}: axis {ax} must be {want}, got {got}")
            arrays.append(np.asarray(arr, order="C"))
        return arrays, dims

    def _by_name(self, feed: dict[str, Any]) -> list[Any]:
        missing = [n for n in self.input_names if n not in feed]
        if missing:
            raise ValueError(f"missing inputs {missing}; the model takes {self.input_names}")
        return [feed[n] for n in self.input_names]

    def run_flat(self, values: Sequence[Any]) -> list[np.ndarray]:
        """Run with positional inputs; returns the flat list of output arrays."""
        arrays, dims = self._prepare(values)
        return self._executor.run(arrays, self._consts, dims)

    def run(self, *args: Any, **kwargs: Any) -> Any:
        """Run with positional or named inputs; returns outputs in the exported structure."""
        if kwargs:
            if args:
                raise TypeError("pass inputs either positionally or by name, not both")
            values = self._by_name(kwargs)
        elif len(args) == 1 and isinstance(args[0], dict):
            values = self._by_name(args[0])
        else:
            values = list(args)
        return tree_unflatten(self.out_tree, self.run_flat(values))

    __call__ = run

    def profile(self, *args: Any, runs: int = 10, warmup: int = 2) -> Any:
        """Time every op on positional inputs ``args``; returns an :class:`~axyvora.compiler.ExecutionProfile`."""
        from .compiler.api import ExecutionProfile

        arrays, dims = self._prepare(list(args))
        for _ in range(warmup):
            self._executor.run(arrays, self._consts, dims)
        seconds = [0.0] * len(self._executor.plan)
        for _ in range(runs):
            self._executor.run(arrays, self._consts, dims, profile=seconds)
        return ExecutionProfile(self.graph, seconds, runs)

    def run_dict(self, feed: dict[str, Any]) -> dict[str, np.ndarray]:
        """``{input_name: array} -> {output_name: array}`` (used by the model server)."""
        outs = self.run_flat(self._by_name(feed))
        return dict(zip(self.output_names, outs))

    @property
    def dynamic_batch(self) -> bool:
        return all(s.shape and s.shape[0] == "batch" for s in self.inputs)

    def rows_independent(self) -> bool:
        """True if rows of different callers can share a batch: every input and output has the batch as
        its first axis (and only there), and running the model shows that a row's result does not depend
        on the other rows, as it does for in-batch similarities or statistics over the batch."""
        for s in self.inputs + self.outputs:
            if not s.shape or s.shape[0] != "batch" or any("batch" in d for d in s.shape[1:] if isinstance(d, str)):
                return False
        if not self.inputs:
            return False
        from .random import get_rng_state, set_rng_state

        example = self.manifest.get("example_dims") or {}
        rng = np.random.default_rng(0)

        def rows(spec: TensorSpec) -> np.ndarray:
            shape = [3] + [example.get(d, 2) if isinstance(d, str) else d for d in spec.shape[1:]]
            if spec.dtype.kind in "biu":  # 0 and 1 are valid as token ids, masks and class indices
                return rng.integers(0, 2, size=shape).astype(spec.dtype)
            return rng.uniform(-1, 1, size=shape).astype(spec.dtype)

        def same(a: list, b: list, tol: float) -> bool:
            return all(np.allclose(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), rtol=tol,
                                   atol=tol * max(1e-6, float(np.nanmax(np.abs(y), initial=0))), equal_nan=True)
                       for x, y in zip(a, b))

        rng_state = get_rng_state()  # random ops in the graph must not advance the global generator
        try:
            with np.errstate(all="ignore"):
                for _ in range(2):
                    x, other = [rows(s) for s in self.inputs], [rows(s) for s in self.inputs]
                    full = self.run_flat(x)
                    mixed = self.run_flat([np.concatenate([a[:1], b[1:]]) for a, b in zip(x, other)])
                    if any(np.ndim(v) == 0 or v.shape[0] != 3 for v in full):
                        return False
                    if not same([v[:1] for v in mixed], [v[:1] for v in full], 1e-4):  # other rows changed row 0
                        return False
                    # position or batch size; loose, because BLAS rounds differently for other sizes
                    if not same(self.run_flat([a[2:] for a in x]), [v[2:] for v in full], 1e-2):
                        return False
        except Exception:  # noqa: BLE001 - cannot be shown for these inputs, so requests run one at a time
            return False
        finally:
            set_rng_state(rng_state)
        return True

    def __repr__(self) -> str:
        ins = ", ".join(repr(s) for s in self.inputs)
        outs = ", ".join(repr(s) for s in self.outputs)
        return f"InferenceSession(inputs=[{ins}], outputs=[{outs}], nodes={len(self.graph.nodes)})"


def load_model(path: Union[str, bytes], precompute: bool = True, optimize: bool = False,
               **onnx_options: Any) -> InferenceSession:
    """Load a model file for inference.

    ``.axm`` files (and raw ``.axm`` bytes) are loaded directly.  ``.onnx`` files are
    imported with :func:`axyvora.onnx.load_session` (``onnx_options`` such as
    ``dim_sizes`` are forwarded to it). ``optimize=True`` runs the graph compiler.
    """
    if isinstance(path, (str, os.PathLike)) and os.fspath(path).lower().endswith(".onnx"):
        try:
            from .onnx import load_program
        except ImportError as e:  # runtime-only package: the ONNX importer needs axyvora.nn
            raise ImportError("loading .onnx files needs the full axyvora-ml package; convert the model once with "
                              "`axyvora convert model.onnx model.axm` and load the .axm file") from e

        prog = load_program(os.fspath(path), **onnx_options)
        return InferenceSession(prog, precompute=precompute, optimize=optimize)
    if onnx_options:
        raise TypeError(f"unexpected options for an .axm model: {sorted(onnx_options)}")
    return InferenceSession(path, precompute=precompute, optimize=optimize)


def to_javascript(model: Any, example_inputs: Any = None, path: Optional[str] = None, *,
                  quantize: Optional[str] = None, module: str = "esm", name: str = "model") -> str:
    """A dependency-free JavaScript module running ``model`` in browsers, Node, Deno and Bun.

    Covers MLPs, CNNs, residual graphs, norms, attention and Transformer encoders, embeddings and
    LSTM / GRU; ops that would mix the samples of a batch, or that the module's interpreter lacks,
    raise ``ChainError``. See :func:`axyvora._javascript.to_javascript`: weights are embedded
    (float32, or int8 with ``quantize="int8"``); the module exports ``predict(x)``. For speed,
    export to ONNX instead (``ax.onnx.export`` + onnxruntime-web).
    """
    from ._javascript import to_javascript as _to_js

    return _to_js(model, example_inputs, path, quantize=quantize, module=module, name=name)


def to_cpp(model: Any, example_inputs: Any = None, path: Optional[str] = None, *, quantize: Optional[str] = None,
           name: str = "model") -> str:
    """A self-contained C++17 header running ``model``: no dependencies beyond the standard library.

    The models :func:`to_javascript` covers, compiled to straight-line C++ with the weights embedded
    (float32, or int8 with ``quantize="int8"``). ``name`` is the C++ namespace; the header defines
    ``predict(x)`` (thread-safe) and ``Session`` (keeps its buffers between calls). See
    :func:`axyvora._cpp.to_cpp`.
    """
    from ._cpp import to_cpp as _to_cpp

    return _to_cpp(model, example_inputs, path, quantize=quantize, name=name)
