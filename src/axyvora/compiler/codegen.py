"""Code generation for fused element-wise programs.

A :class:`~axyvora.compiler.fused_ops.FusedElementwise` program is turned into a
single expression tree, which is emitted

* as CUDA C for ``cupy.ElementwiseKernel`` — one kernel launch, no intermediate
  arrays — used automatically when the fused node runs on a GPU;
* as a NumPy expression, used by the tests to check the generated expression
  against the reference interpreter on any machine (the C emission differs only
  in the spelling of each function).

Programs with ops outside :data:`C_TEMPLATES`, mixed dtypes or non-float data
are not compiled (:func:`build` returns ``None``) and run through the
interpreter instead.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

__all__ = ["C_TEMPLATES", "TRITON_TEMPLATES", "build", "cuda_kernel", "numpy_function", "triton_source",
           "triton_kernel"]

# op -> (C template, NumPy template); {0}, {1} are operands, {a[...]} attributes
C_TEMPLATES = {
    "Add": ("({0} + {1})", "({0} + {1})"), "Sub": ("({0} - {1})", "({0} - {1})"),
    "Mul": ("({0} * {1})", "({0} * {1})"), "Div": ("({0} / {1})", "({0} / {1})"),
    "Neg": ("(-{0})", "(-{0})"), "Exp": ("exp({0})", "np.exp({0})"), "Log": ("log({0})", "np.log({0})"),
    "Sqrt": ("sqrt({0})", "np.sqrt({0})"), "Reciprocal": ("(1 / {0})", "(1 / {0})"),
    "Tanh": ("tanh({0})", "np.tanh({0})"), "Abs": ("fabs({0})", "np.abs({0})"),
    "Sin": ("sin({0})", "np.sin({0})"), "Cos": ("cos({0})", "np.cos({0})"),
    "Maximum": ("max({0}, {1})", "np.maximum({0}, {1})"), "Minimum": ("min({0}, {1})", "np.minimum({0}, {1})"),
    "Relu": ("max({0}, (T)0)", "np.maximum({0}, 0)"),
    "Sigmoid": ("(1 / (1 + exp(-{0})))", "(1 / (1 + np.exp(-{0})))"),
    "Silu": ("({0} / (1 + exp(-{0})))", "({0} / (1 + np.exp(-{0})))"),
    "Erf": ("erf({0})", "erf({0})"),
}


def _gelu(arg: str, attrs: dict, lang: str) -> str:
    if attrs.get("approximate") == "tanh":
        inner = f"(0.7978845608028654 * ({arg} + 0.044715 * {arg} * {arg} * {arg}))"
        if lang == "triton":
            return f"(0.5 * {arg} * (1 + (2.0 * tl.sigmoid(2.0 * {inner}) - 1.0)))"
        t = "tanh" if lang == "c" else "np.tanh"
        return f"(0.5 * {arg} * (1 + {t}({inner})))"
    erf = "tl.erf" if lang == "triton" else "erf"
    return f"(0.5 * {arg} * (1 + {erf}({arg} * 0.7071067811865476)))"


def _pow(arg: str, attrs: dict, lang: str) -> str:
    e = float(attrs["exponent"])
    if e == 2.0:
        return f"({arg} * {arg})"
    if lang == "triton":
        return f"tl.exp({e!r} * tl.log({arg}))"
    return f"pow({arg}, (T){e!r})" if lang == "c" else f"np.power({arg}, {e!r})"


_SPECIAL = {"Gelu": _gelu, "PowScalar": _pow}


def _expr(program: tuple, n_inputs: int, lang: str) -> Optional[str]:
    """Expression for the last step (inputs named x0..xN), or None if an op is unsupported."""
    exprs: list[str] = []
    for op, attrs, args in program:
        attrs = dict(attrs)
        operands = [f"x{k}" if kind == "i" else exprs[k] for kind, k in args]
        if op in _SPECIAL and len(operands) == 1:
            exprs.append(_SPECIAL[op](operands[0], attrs, lang))
        elif lang == "triton" and op in TRITON_TEMPLATES:
            exprs.append(TRITON_TEMPLATES[op].format(*operands))
        elif lang != "triton" and op in C_TEMPLATES:
            tmpl = C_TEMPLATES[op][0 if lang == "c" else 1]
            exprs.append(tmpl.format(*operands))
        else:
            return None
    return exprs[-1]


# op -> Triton (``triton.language as tl``) template
TRITON_TEMPLATES = {
    "Add": "({0} + {1})", "Sub": "({0} - {1})", "Mul": "({0} * {1})", "Div": "({0} / {1})", "Neg": "(-{0})",
    "Exp": "tl.exp({0})", "Log": "tl.log({0})", "Sqrt": "tl.sqrt({0})", "Reciprocal": "(1.0 / {0})",
    "Tanh": "(2.0 * tl.sigmoid(2.0 * {0}) - 1.0)", "Abs": "tl.abs({0})", "Sin": "tl.sin({0})", "Cos": "tl.cos({0})",
    "Maximum": "tl.maximum({0}, {1})", "Minimum": "tl.minimum({0}, {1})", "Relu": "tl.maximum({0}, 0.0)",
    "Sigmoid": "tl.sigmoid({0})", "Silu": "({0} * tl.sigmoid({0}))", "Erf": "tl.erf({0})",
}


def build(program: tuple, dtypes: list[Any]) -> Optional[dict]:
    """Kernel description ``{"c": ..., "numpy": ..., "params": ...}`` or None if not compilable."""
    dts = {np.dtype(d) for d in dtypes}
    if len(dts) != 1 or next(iter(dts)).kind != "f":
        return None
    c_expr = _expr(program, len(dtypes), "c")
    if c_expr is None:
        return None
    params = ", ".join(f"T x{i}" for i in range(len(dtypes)))
    return {"c": f"y = {c_expr};", "numpy": _expr(program, len(dtypes), "numpy"), "params": params}


def numpy_function(program: tuple, n_inputs: int) -> Any:
    """Compile the NumPy emission into a Python function (used to validate code generation)."""
    from ..ops.elementwise import erf_array

    expr = _expr(program, n_inputs, "numpy")
    if expr is None:
        return None
    args = ", ".join(f"x{i}" for i in range(n_inputs))
    namespace = {"np": np, "erf": erf_array}
    exec(f"def _fused({args}):\n    return {expr}\n", namespace)  # noqa: S102 - expression built from a fixed op table
    return namespace["_fused"]


_kernels: dict[tuple, Any] = {}


def cuda_kernel(program: tuple, dtypes: list[Any]) -> Optional[Any]:  # pragma: no cover - requires a CUDA GPU
    """A cached ``cupy.ElementwiseKernel`` for ``program`` or None if it cannot be generated."""
    key = (program, tuple(np.dtype(d).str for d in dtypes))
    if key in _kernels:
        return _kernels[key]
    desc = build(program, dtypes)
    kernel = None
    if desc is not None:
        import cupy  # type: ignore

        kernel = cupy.ElementwiseKernel(desc["params"], "T y", desc["c"], f"axyvora_fused_{abs(hash(key)) % 10**8}")
    _kernels[key] = kernel
    return kernel


def triton_source(program: tuple, n_inputs: int, name: str = "axyvora_fused") -> Optional[str]:
    """Source of a Triton kernel computing ``program`` element-wise over ``n_inputs`` same-shape inputs.

    The kernel takes ``(x0, ..., x{n-1}, y, n_elements, BLOCK: tl.constexpr)`` pointers and is
    launched on ``ceil(n / BLOCK)`` programs. Returns None if an op has no Triton template.
    Generating the source needs nothing; compiling and running it needs ``triton`` and a GPU.
    """
    expr = _expr(program, n_inputs, "triton")
    if expr is None:
        return None
    ptrs = ", ".join(f"x{i}_ptr" for i in range(n_inputs))
    loads = "\n".join(f"    x{i} = tl.load(x{i}_ptr + offs, mask=mask).to(tl.float32)" for i in range(n_inputs))
    return (f"import triton\nimport triton.language as tl\n\n\n@triton.jit\n"
            f"def {name}({ptrs}, y_ptr, n_elements, BLOCK: tl.constexpr):\n"
            f"    pid = tl.program_id(axis=0)\n    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
            f"    mask = offs < n_elements\n{loads}\n    y = {expr}\n"
            f"    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask)\n")


_triton_kernels: dict[tuple, Any] = {}


def triton_kernel(program: tuple, n_inputs: int) -> Optional[Any]:  # pragma: no cover - requires triton + GPU
    """Compile :func:`triton_source` (cached); returns ``run(*torch_cuda_tensors) -> tensor`` or None.

    Triton operates on PyTorch CUDA tensors (or any object exposing ``data_ptr()``); this is an
    optional backend for users who already run Triton. Raises ImportError if triton is missing.
    """
    import importlib.util
    import sys
    import tempfile

    key = (program, n_inputs)
    if key in _triton_kernels:
        return _triton_kernels[key]
    src = triton_source(program, n_inputs)
    if src is None:
        _triton_kernels[key] = None
        return None
    import triton  # noqa: F401 - fail early with ImportError when triton is not installed

    # @triton.jit needs the function's source file: write it to a module and import it
    path = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)
    path.write(src)
    path.close()
    spec = importlib.util.spec_from_file_location(f"axyvora_triton_{abs(hash(key))}", path.name)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    fn = mod.axyvora_fused

    def run(*xs: Any, block: int = 1024) -> Any:
        import torch  # type: ignore

        y = torch.empty_like(xs[0])
        n = xs[0].numel()
        fn[(triton.cdiv(n, block),)](*xs, y, n, BLOCK=block)
        return y

    _triton_kernels[key] = run
    return run
