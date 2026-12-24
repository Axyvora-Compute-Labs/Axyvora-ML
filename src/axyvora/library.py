"""Custom operator SDK: define, test, export and distribute your own primitives.

::

    import numpy as np
    import axyvora as ax

    @ax.library.custom_op("mylib::bias_gelu")
    def bias_gelu(x: np.ndarray, b: np.ndarray, *, approximate: str = "none") -> np.ndarray:
        h = x + b
        return 0.5 * h * (1 + np.tanh(0.7978845608 * (h + 0.044715 * h ** 3)))   # any NumPy / CuPy / C code

    @bias_gelu.register_backward
    def _(ctx, g):                        # ctx.inputs are Tensors; write the rule with differentiable ops
        x, b = ctx.inputs
        h = x + b
        ...
        return dx, db                     # one gradient (or None) per input

    y = bias_gelu(x, b, approximate="tanh")        # behaves like a built-in op
    ax.library.opcheck(bias_gelu, x, b, approximate="tanh")   # forward, gradients, jit, .axm, ONNX

A custom op is a real primitive: autograd records it, ``ax.jit`` / ``ax.export`` capture it as
one graph node, the compiler and the viewer see it by name, and ``InferenceSession`` runs it
(import the module that defines it before loading a model that uses it, or ship it as a plugin,
below). The forward function receives NumPy (or CuPy) arrays plus keyword *attributes*, which
must be JSON-serialisable to be exportable.

**ONNX.** Without a lowering, the op exports as a node in a custom domain (the part of the name
before ``::``, e.g. ``mylib``) — usable by runtimes that register a kernel for it (ONNX Runtime
custom-op libraries). ``op.register_onnx(fn)`` instead lowers it to standard ONNX ops.

**C++.** :func:`cpp_op` compiles ``forward`` / ``backward`` kernels written in C++ (any
c++/clang++/g++; no Python headers or pybind11) into such an op, cached on disk.

**Plugins.** A package can expose ops through the ``axyvora.ops`` entry-point group
(``[project.entry-points."axyvora.ops"] mylib = "mylib.ops"``); :func:`load_plugins` imports
them, and model loading tries it automatically when it meets an unknown op.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

import numpy as np

from ._tensor import OP_REGISTRY, Context, Function, Tensor, _make

__all__ = ["custom_op", "CustomOp", "opcheck", "OpCheckError", "list_ops", "load_plugins", "get_op", "cpp_op",
           "CppOpError", "find_cxx"]

_OPS: dict[str, "CustomOp"] = {}
_PLUGINS_LOADED = False


class OpCheckError(AssertionError):
    """:func:`opcheck` found a problem with a custom operator."""


class CustomOp:
    """A user-defined primitive created by :func:`custom_op`. Call it like a function."""

    def __init__(self, name: str, forward: Callable[..., Any], backward: Optional[Callable] = None,
                 onnx_domain: Optional[str] = None, n_outputs: int = 1) -> None:
        if not name or any(c.isspace() for c in name):
            raise ValueError(f"invalid operator name {name!r}")
        if name in OP_REGISTRY and name not in _OPS:
            raise ValueError(f"operator name {name!r} is already used by a built-in op")
        if n_outputs != 1:
            raise NotImplementedError("custom ops currently return exactly one array")
        self.name = name
        self.forward_fn = forward
        self.backward_fn = backward
        self.onnx_domain = onnx_domain if onnx_domain is not None else (name.split("::")[0] if "::" in name else
                                                                        "ai.axyvora.custom")
        self.onnx_op_type = name.split("::")[-1].split(".")[-1]
        self.__doc__ = getattr(forward, "__doc__", None)
        self.__name__ = getattr(forward, "__name__", name)
        self.__module__ = getattr(forward, "__module__", __name__)
        op = self

        def _forward(ctx: Context, *arrays: Any, **attrs: Any) -> Any:
            return op.forward_fn(*arrays, **attrs)

        def _backward(ctx: Context, grad: Tensor) -> Any:
            if op.backward_fn is None:
                raise RuntimeError(f"custom op {op.name!r} has no backward; register one with "
                                   f"@{op.__name__}.register_backward")
            grads = op.backward_fn(ctx, grad)
            return grads if isinstance(grads, tuple) else (grads,) if not isinstance(grads, list) else tuple(grads)

        self.function: type[Function] = type(f"CustomOp[{name}]", (Function,), {
            "op_name": name, "forward": staticmethod(_forward), "backward": staticmethod(_backward),
            "differentiable": backward is not None, "__module__": self.__module__,
        })
        _OPS[name] = self
        self._register_default_onnx()

    # -- registration -------------------------------------------------------------------------- #
    def register_backward(self, fn: Callable[[Context, Tensor], Any]) -> Callable:
        """Decorator: ``fn(ctx, grad) -> grads`` (one per input; ``ctx.inputs``, ``ctx.attrs``, ``ctx.output``)."""
        self.backward_fn = fn
        self.function.differentiable = True
        return fn

    def register_onnx(self, fn: Callable) -> Callable:
        """Decorator: an ONNX lowering ``fn(builder, node) -> output name`` (see ``ax.onnx.register_op``)."""
        from .onnx.export import register_op

        register_op(self.name)(fn)
        return fn

    def _register_default_onnx(self) -> None:
        import importlib

        _ox = importlib.import_module(".onnx.export", __package__)

        if self.name in _ox._TRANSLATORS:
            return
        op = self

        def lower(b: Any, n: Any) -> str:
            attrs = {k: v for k, v in n.attrs.items() if v is not None}
            return b.node(op.onnx_op_type, n.inputs, domain=op.onnx_domain, **attrs)

        lower.__axyvora_custom_domain__ = True  # type: ignore[attr-defined]
        _ox._TRANSLATORS[self.name] = lower

    # -- calling ------------------------------------------------------------------------------- #
    def __call__(self, *inputs: Any, **attrs: Any) -> Tensor:
        ts = tuple(x if isinstance(x, Tensor) else _make(np.asarray(x)) for x in inputs)
        return self.function.apply(*ts, **attrs)

    def __repr__(self) -> str:
        grad = "differentiable" if self.backward_fn is not None else "no backward"
        return f"<custom op {self.name} ({grad}, ONNX domain {self.onnx_domain!r})>"


def custom_op(name: str, fn: Optional[Callable] = None, *, backward: Optional[Callable] = None,
              onnx_domain: Optional[str] = None) -> Any:
    """Define a custom primitive named ``name`` (``"namespace::op"`` is the convention).

    Use as ``@custom_op("ns::op")`` on the forward function, or ``custom_op("ns::op", fwd,
    backward=bwd)``. Defining the same name again replaces the earlier definition.
    """

    def make(f: Callable) -> CustomOp:
        return CustomOp(name, f, backward, onnx_domain)

    return make(fn) if fn is not None else make


def get_op(name: str) -> CustomOp:
    return _OPS[name]


def list_ops() -> list[str]:
    """Names of the custom ops defined in this process."""
    return sorted(_OPS)


def load_plugins(group: str = "axyvora.ops") -> list[str]:
    """Import every module registered under the ``group`` entry point; returns the names loaded.

    Uses :mod:`axyvora.plugins`: a plugin that fails to import is reported with a
    ``PluginWarning`` (and in ``axyvora.plugins.errors()``) and skipped, so one broken package
    cannot stop models that do not need it from loading.
    """
    global _PLUGINS_LOADED
    from . import plugins

    if group in plugins.GROUPS:
        loaded = sorted(plugins.load(group))
    else:  # a custom group: import each entry point's module
        loaded = [ep.name for ep in plugins.entry_points(group) if plugins._load_one(group, ep) is not None]
    _PLUGINS_LOADED = True
    return loaded


def _plugins_loaded() -> bool:
    return _PLUGINS_LOADED


# --------------------------------------------------------------------------- #
# opcheck
# --------------------------------------------------------------------------- #
def _close(a: np.ndarray, b: np.ndarray, rtol: float, atol: float) -> bool:
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def opcheck(op: CustomOp, *inputs: Any, rtol: float = 1e-4, atol: float = 1e-5,
            checks: tuple[str, ...] = ("forward", "attrs", "gradients", "jit", "export", "onnx"),
            **attrs: Any) -> dict[str, str]:
    """Test a custom op on example ``inputs``; raise :class:`OpCheckError` on the first failure.

    Checks: the forward returns an array and is deterministic; attributes are JSON-serialisable
    (needed for export); the backward matches finite differences in float64 (``gradcheck``);
    ``ax.jit`` and an exported ``.axm`` (saved, reloaded, run by ``InferenceSession``) give the
    eager result; ONNX export succeeds, and ONNX Runtime reproduces the result when the op is
    lowered to standard ONNX and ``onnxruntime`` is installed. Returns ``{check: "ok" | reason skipped}``.
    """
    import os
    import tempfile

    if not isinstance(op, CustomOp):
        raise TypeError("opcheck expects an op created with ax.library.custom_op")
    xs = [x if isinstance(x, Tensor) else _make(np.asarray(x)) for x in inputs]
    report: dict[str, str] = {}
    ref = op(*xs, **attrs).numpy()

    if "forward" in checks:
        if not isinstance(ref, np.ndarray):
            raise OpCheckError(f"{op.name}: forward must return an array, got {type(ref).__name__}")
        again = op(*xs, **attrs).numpy()
        if not np.array_equal(ref, again, equal_nan=True):
            raise OpCheckError(f"{op.name}: forward is not deterministic for identical inputs")
        report["forward"] = "ok"

    if "attrs" in checks:
        try:
            json.dumps(attrs)
        except TypeError as e:
            raise OpCheckError(f"{op.name}: attributes must be JSON-serialisable to export ({e})") from e
        report["attrs"] = "ok"

    if "gradients" in checks:
        float_idx = [i for i, x in enumerate(xs) if x.dtype.kind == "f"]
        if op.backward_fn is None:
            report["gradients"] = "skipped: no backward registered"
        elif not float_idx:
            report["gradients"] = "skipped: no floating-point inputs"
        else:
            from .autograd.gradcheck import gradcheck

            x64 = [_make(x.numpy().astype(np.float64)) if i in float_idx else x for i, x in enumerate(xs)]
            for i in float_idx:
                x64[i].requires_grad_(True)
            try:
                ok = gradcheck(lambda *a: op(*a, **attrs), tuple(x64), raise_exception=True)
            except Exception as e:  # noqa: BLE001 - re-raised as an OpCheckError with context
                raise OpCheckError(f"{op.name}: backward does not match finite differences: {e}") from e
            if not ok:
                raise OpCheckError(f"{op.name}: backward does not match finite differences")
            report["gradients"] = "ok"

    if "jit" in checks:
        from .jit import jit

        got = jit(lambda *a: op(*a, **attrs))(*xs).numpy()
        if not _close(got, ref, rtol, atol):
            raise OpCheckError(f"{op.name}: ax.jit result differs from eager")
        report["jit"] = "ok"

    prog = None
    if "export" in checks or "onnx" in checks:
        from .deploy import export, load_model

        prog = export(lambda *a: op(*a, **attrs), tuple(xs))
    if "export" in checks:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "op.axm")
            prog.save(path)
            out = load_model(path).run(*[x.numpy() for x in xs])
        out = out[0] if isinstance(out, (list, tuple)) else out
        if not _close(np.asarray(out), ref, rtol, atol):
            raise OpCheckError(f"{op.name}: exported .axm result differs from eager")
        report["export"] = "ok"

    if "onnx" in checks:
        import importlib

        _ox = importlib.import_module(".onnx.export", __package__)

        model_bytes = _ox.export(prog)
        custom = getattr(_ox._TRANSLATORS.get(op.name), "__axyvora_custom_domain__", False)
        if custom:
            report["onnx"] = f"ok (custom domain {op.onnx_domain!r}; needs a runtime kernel to execute)"
        else:
            from ._onnxruntime import load

            try:
                ort = load()
            except ImportError:
                report["onnx"] = "ok (export only: onnxruntime not installed)"
            else:
                sess = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
                feeds = {i.name: x.numpy() for i, x in zip(sess.get_inputs(), xs)}
                got = sess.run(None, feeds)[0]
                if not _close(np.asarray(got), ref, max(rtol, 1e-4), max(atol, 1e-5)):
                    raise OpCheckError(f"{op.name}: ONNX Runtime result differs from eager")
                report["onnx"] = "ok (ONNX Runtime matches)"
    return report


# -- C++ operators ------------------------------------------------------------------------------- #

class CppOpError(RuntimeError):
    """A C++ operator could not be compiled, loaded or called."""


_CPP_PRELUDE = "#include <algorithm>\n#include <cmath>\n#include <cstddef>\n#include <cstdint>\n#include <limits>\n"
_CPP_TYPES = {"float32": "float", "float64": "double"}
_WARNED_HIGHER_ORDER: set = set()


def find_cxx() -> Optional[str]:
    """The C++ compiler :func:`cpp_op` uses: ``$CXX``, else the first of c++, clang++, g++ on PATH."""
    import os
    import shutil

    env = os.environ.get("CXX")
    if env and shutil.which(env.split()[0]):
        return env
    for cxx in ("c++", "clang++", "g++"):
        if shutil.which(cxx) and _targets_this_machine(cxx):
            return cxx
    return None


def _arch(name: str) -> str:
    name = name.lower()
    if name in ("amd64", "x86_64", "x64", "i686", "i386", "x86"):
        return "x86_64" if "64" in name else "x86"
    if name in ("arm64", "aarch64"):
        return "aarch64"
    return name


_TARGET_CACHE: dict = {}


def _targets_this_machine(cxx: str) -> bool:
    """Whether ``cxx`` builds for this interpreter's processor (``-dumpmachine``). A compiler for another
    one (x86-64 MinGW on Windows on ARM) builds libraries this Python cannot load; unknown counts as yes."""
    import platform
    import struct
    import subprocess

    if cxx not in _TARGET_CACHE:
        try:
            target = subprocess.run([cxx, "-dumpmachine"], capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            target = ""
        machine = _arch(platform.machine())
        if machine == "x86_64" and struct.calcsize("P") == 4:
            machine = "x86"
        _TARGET_CACHE[cxx] = not target or _arch(target.split("-")[0]) == machine
    return _TARGET_CACHE[cxx]


def _cpp_source(user: str, kind: str, n_in: int, attrs: tuple, dtypes: tuple, with_backward: bool) -> str:
    """The user's kernels compiled once per dtype (``scalar_t``) plus ``extern "C"`` entry points."""
    import re

    includes = "".join(line + "\n" for line in user.splitlines() if re.match(r"\s*#\s*include\b", line))
    body = "".join(line + "\n" for line in user.splitlines() if not re.match(r"\s*#\s*include\b", line))
    sizes = "a" if kind == "elementwise" else "a, b"
    extra = "".join(f", attrs[{i}]" for i in range(len(attrs)))
    out = [_CPP_PRELUDE, includes, "#if defined(_WIN32)\n#define AXY_EXPORT __declspec(dllexport)\n#else\n"
           "#define AXY_EXPORT __attribute__((visibility(\"default\")))\n#endif\n"]
    for dt in dtypes:
        ns, ct = f"axy_{dt}", _CPP_TYPES[dt]
        out.append(f"namespace {ns} {{\nusing scalar_t = {ct};\n#line 1 \"kernel\"\n{body}}}  // namespace {ns}\n")
        ins = ", ".join(f"static_cast<const {ct}*>(in[{i}])" for i in range(n_in))
        out.append(f'extern "C" AXY_EXPORT void axy_forward_{dt}(const void* const* in, void* out, int64_t a, '
                   f'int64_t b, const double* attrs) {{\n  (void)b; (void)attrs;\n'
                   f'  {ns}::forward({ins}, static_cast<{ct}*>(out), {sizes}{extra});\n}}\n')
        if with_backward:
            dins = ", ".join(f"static_cast<{ct}*>(din[{i}])" for i in range(n_in))
            out.append(f'extern "C" AXY_EXPORT void axy_backward_{dt}(const void* const* in, const void* out, '
                       f'const void* grad, void* const* din, int64_t a, int64_t b, const double* attrs) {{\n'
                       f'  (void)b; (void)attrs;\n  {ns}::backward({ins}, static_cast<const {ct}*>(out), '
                       f'static_cast<const {ct}*>(grad), {dins}, {sizes}{extra});\n}}\n')
    return "".join(out)


def _targets_mingw(cxx: str) -> bool:
    """True when ``cxx`` builds for MinGW (GCC or clang): its C++ runtime then lives in DLLs of its own."""
    import subprocess

    try:
        out = subprocess.run(cxx.split() + ["-dumpmachine"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "mingw" in out.lower()


def _compile_cpp(name: str, code: str, cxx: str, flags: tuple, cache_dir: Optional[str], verbose: bool,
                 hint: str = "") -> str:
    """Build ``code`` into a shared library (cached by content, compiler and flags); returns its path."""
    import hashlib
    import os
    import platform
    import re
    import subprocess
    import sys

    from ._version import __version__

    root = cache_dir or os.path.join(os.environ.get("AXYVORA_CACHE_DIR")
                                     or os.path.join(os.path.expanduser("~"), ".cache", "axyvora"), "cpp_ops")
    os.makedirs(root, exist_ok=True)
    pic = [] if os.name == "nt" else ["-fPIC"]  # DLLs have no -fPIC; clang targeting MSVC rejects it
    # MinGW links libstdc++, libgcc and winpthread as DLLs, and since Python 3.8 ctypes does not look on
    # PATH for a DLL's dependencies ("Could not find module ... or one of its dependencies"): link them in.
    static = ["-static"] if os.name == "nt" and _targets_mingw(cxx) else []
    cmd = cxx.split() + ["-O3", "-std=c++17", "-shared", *pic, *static, *flags]
    key = hashlib.sha256("\0".join([__version__, code, " ".join(cmd), sys.platform, platform.machine()])
                         .encode()).hexdigest()[:20]
    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
    lib = os.path.join(root, f"{stem}-{key}{'.dll' if os.name == 'nt' else '.so'}")
    if os.path.exists(lib):
        return lib
    src = os.path.join(root, f"{stem}-{key}.cpp")
    with open(src, "w", encoding="utf-8") as f:
        f.write(code)
    tmp = f"{lib}.{os.getpid()}.tmp"
    full = cmd + ["-o", tmp, src]
    if verbose:
        print(" ".join(full))
    proc = subprocess.run(full, capture_output=True, text=True)
    if proc.returncode != 0:
        raise CppOpError(f"compiling C++ op {name!r} failed:\n{' '.join(full)}\n{proc.stdout}{proc.stderr}{hint}")
    os.replace(tmp, lib)  # atomic: a concurrent build of the same op is never seen half-written
    return lib


def cpp_op(name: str, source: str, *, kind: str = "elementwise", inputs: int = 1, attrs: Any = (),
           backward: Optional[bool] = None, dtypes: tuple = ("float32", "float64"), compiler: Optional[str] = None,
           flags: tuple = (), cache_dir: Optional[str] = None, verbose: bool = False) -> CustomOp:
    """Compile C++ kernels into a custom op: autograd, ``ax.jit``, ``.axm`` export and :func:`opcheck` all work.

    ``source`` defines ``forward`` (and optionally ``backward``) over contiguous buffers of
    ``scalar_t``, which is ``float`` and then ``double`` (one build per entry of ``dtypes``)::

        swish = ax.library.cpp_op("mylib::swish", '''
            void forward(const scalar_t* x, scalar_t* y, int64_t n) {
                for (int64_t i = 0; i < n; ++i) y[i] = x[i] / (1 + std::exp(-x[i]));
            }
            void backward(const scalar_t* x, const scalar_t* y, const scalar_t* g, scalar_t* dx, int64_t n) {
                for (int64_t i = 0; i < n; ++i) {
                    scalar_t s = 1 / (1 + std::exp(-x[i]));
                    dx[i] = g[i] * (s + x[i] * s * (1 - s));
                }
            }''')

    ``kind="elementwise"``: the ``inputs`` arrays are broadcast to one shape and the kernels see
    ``n`` elements: ``forward(x0, ..., out, n, attrs...)`` and
    ``backward(x0, ..., out, grad, dx0, ..., n, attrs...)`` (gradients of broadcast inputs are
    summed back to their shapes). ``kind="rows"``: the inputs share one shape ``(..., cols)`` and
    the kernels get ``rows, cols`` instead of ``n`` (softmax- or norm-like ops).

    ``attrs`` names numeric attributes passed as trailing ``double`` arguments, in order: a tuple
    of names (required) or a dict of defaults. Inputs are cast to float64 when one of them is
    float64 and it was built, else to float32; outputs have that dtype. The library is cached
    under ``$AXYVORA_CACHE_DIR/cpp_ops`` (default ``~/.cache/axyvora``) by source, compiler and
    flags, so a process that imports the definition again does not recompile. ``flags`` adds
    compiler flags (``-march=native``, ``-fopenmp``); ``$CXX`` picks the compiler.

    The kernel runs in this process on CPU arrays, with the GIL released: an out-of-bounds write
    crashes Python. Gradients are first order (constants in higher-order derivatives). Exported
    models that use the op need its definition imported before ``load_model``.
    """
    import ctypes
    import re

    from ._state import STATE
    from .ops._helpers import unbroadcast

    if kind not in ("elementwise", "rows"):
        raise ValueError(f"kind must be 'elementwise' or 'rows', got {kind!r}")
    n_in = int(inputs)
    if n_in < 1:
        raise ValueError("a C++ op takes at least one input")
    dtypes = tuple(dtypes)
    if not dtypes or any(d not in _CPP_TYPES for d in dtypes):
        raise ValueError(f"dtypes must be a non-empty subset of {tuple(_CPP_TYPES)}, got {dtypes}")
    defaults = dict(attrs) if isinstance(attrs, dict) else {a: None for a in attrs}
    attr_names = tuple(defaults)
    has_bwd = bool(re.search(r"\bvoid\s+backward\s*\(", source)) if backward is None else bool(backward)
    cxx = compiler or find_cxx()
    if cxx is None:
        raise CppOpError("no C++ compiler found: install one (c++, clang++ or g++) or set $CXX")
    code = _cpp_source(source, kind, n_in, attr_names, dtypes, has_bwd)
    hint = ("\n(the kernels are built for float32 and float64: write them with scalar_t, or pass "
            "dtypes=('float32',))") if len(dtypes) > 1 and "scalar_t" not in source else ""
    lib = ctypes.CDLL(_compile_cpp(name, code, cxx, tuple(flags), cache_dir, verbose, hint))
    p, i64 = ctypes.c_void_p, ctypes.c_int64
    fwd_fns, bwd_fns = {}, {}
    for dt in dtypes:
        f = getattr(lib, f"axy_forward_{dt}")
        f.argtypes, f.restype = [p, p, i64, i64, p], None
        fwd_fns[dt] = f
        if has_bwd:
            b = getattr(lib, f"axy_backward_{dt}")
            b.argtypes, b.restype = [p, p, p, p, i64, i64, p], None
            bwd_fns[dt] = b

    def attr_array(values: dict) -> Any:
        unknown = set(values) - set(attr_names)
        if unknown:
            raise TypeError(f"{name}: unknown attribute(s) {sorted(unknown)}; declared: {list(attr_names)}")
        vals = []
        for a in attr_names:
            v = values.get(a, defaults[a])
            if v is None:
                raise TypeError(f"{name}: missing attribute {a!r}")
            vals.append(float(v))
        return (ctypes.c_double * max(1, len(vals)))(*vals)

    def prepare(arrays: tuple) -> tuple:
        if len(arrays) != n_in:
            raise TypeError(f"{name} takes {n_in} input(s), got {len(arrays)}")
        for a in arrays:
            if not isinstance(a, np.ndarray):
                raise CppOpError(f"{name} runs on CPU (NumPy) arrays, got {type(a).__module__}.{type(a).__name__}")
        dt = "float64" if "float64" in dtypes and any(a.dtype == np.float64 for a in arrays) else (
            "float32" if "float32" in dtypes else "float64")
        if kind == "elementwise":
            shape = np.broadcast_shapes(*(a.shape for a in arrays))
            xs = [np.ascontiguousarray(np.broadcast_to(a.astype(dt, copy=False), shape)) for a in arrays]
            size = int(np.prod(shape, dtype=np.int64))
            dims = (size, 0)
        else:
            shape = arrays[0].shape
            if any(a.shape != shape for a in arrays) or not shape:
                raise ValueError(f"{name}: rows ops take inputs of one shape (..., cols); got "
                                 f"{[a.shape for a in arrays]}")
            xs = [np.ascontiguousarray(a, dtype=dt) for a in arrays]
            size = int(np.prod(shape, dtype=np.int64))
            dims = (size // shape[-1] if shape[-1] else 0, shape[-1])
        return dt, shape, size, dims, xs

    def ptrs(arrays: list) -> Any:
        return (ctypes.c_void_p * len(arrays))(*[a.ctypes.data for a in arrays])

    def forward(*arrays: Any, **attr_values: Any) -> np.ndarray:
        dt, shape, size, dims, xs = prepare(arrays)
        av = attr_array(attr_values)
        out = np.empty(shape, dtype=dt)
        if size:
            fwd_fns[dt](ptrs(xs), out.ctypes.data, dims[0], dims[1], av)
        return out

    def backward_fn(ctx: Context, grad: Tensor) -> tuple:
        if STATE.grad_enabled and name not in _WARNED_HIGHER_ORDER:  # create_graph: this rule is not recorded
            import warnings

            _WARNED_HIGHER_ORDER.add(name)
            warnings.warn(f"the gradient of C++ op {name!r} is first order: higher-order derivatives treat it as "
                          "a constant", stacklevel=2)
        inputs_t = ctx.inputs
        arrays = tuple(t.numpy() for t in inputs_t)
        dt, shape, size, dims, xs = prepare(arrays)
        av = attr_array(ctx.attrs)
        try:
            out = np.ascontiguousarray(ctx.output.numpy(), dtype=dt)
        except RuntimeError:  # the output tensor was freed: recompute it
            out = forward(*arrays, **ctx.attrs)
        g = np.ascontiguousarray(np.broadcast_to(grad.numpy().astype(dt, copy=False), shape))
        dxs = [np.zeros(shape, dtype=dt) for _ in range(n_in)]
        if size:
            bwd_fns[dt](ptrs(xs), out.ctypes.data, g.ctypes.data, ptrs(dxs), dims[0], dims[1], av)
        result = []
        for t, dx, need in zip(inputs_t, dxs, ctx.needs_input_grad):
            if not need or t.dtype.kind != "f":
                result.append(None)
                continue
            result.append(unbroadcast(_make(dx.astype(t.dtype, copy=False)), tuple(t.shape)))
        return tuple(result)

    forward.__name__ = name.split("::")[-1]
    forward.__doc__ = f"C++ op {name} ({kind}, {n_in} input(s), attrs {list(attr_names)})"
    op = custom_op(name, forward, backward=backward_fn if has_bwd else None)
    op._cpp_library = lib  # keeps the shared library loaded as long as the op lives
    return op
