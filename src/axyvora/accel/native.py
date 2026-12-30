"""Backends that run Axyvora models: eager, jit, compile, export and ONNX Runtime.

=================  =========================================================================
``eager``          the model called op by op under ``no_grad`` (the baseline)
``jit``            :func:`axyvora.jit`: trace once per input shape, replay without Python model code
``compile``        :func:`axyvora.compile`: graph passes (CSE, BN/affine folding, norm and attention
                   fusion, element-wise fusion), one graph for every batch size. Modes:
                   ``default``; ``reduce-overhead`` (straight-line generated executor,
                   :class:`~axyvora.compiler.pyexec.CodegenExecutor`); ``max-autotune``
                   (:func:`axyvora.compiler.autotune` measures pass pipelines and kernel settings)
``export``         the deployment path: :func:`axyvora.export` to an ``.axm`` program run by an
                   :class:`~axyvora.deploy.InferenceSession` (``default`` optimises the graph,
                   ``plain`` runs it as exported)
``onnxruntime``    :func:`axyvora.onnx.export` and ONNX Runtime's kernels (``default``: all graph
                   optimisations, ``basic``: basic ones only). Needs ``onnxruntime``.
=================  =========================================================================

Precisions: ``fp32`` and ``fp16`` (float16 runs on a float16 copy of the model; on CPUs NumPy
emulates float16, so it saves memory but is slower). NumPy has no bfloat16 arithmetic, so
``bf16`` is left to the torch backends. These backends run on the CPU.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Optional

import numpy as np

from .. import _onnxruntime
from .._state import no_grad
from .._tensor import Tensor, _make
from ..tree import tree_leaves, tree_map, tree_unflatten
from .base import Backend, Runner, register_backend, to_numpy

__all__ = ["EagerBackend", "JitBackend", "CompileBackend", "ExportBackend", "OnnxRuntimeBackend"]

_DTYPES = {"fp32": np.float32, "fp16": np.float16}


def _cast_model(model: Any, precision: str) -> Any:
    if precision == "fp32":
        return model
    from ..amp import cast_model
    from ..nn.modules.module import Module

    if not isinstance(model, Module):
        return model  # a plain function: only its inputs are cast
    return cast_model(copy.deepcopy(model), _DTYPES[precision])


def _array(a: Any, dtype: Any) -> np.ndarray:
    arr = to_numpy(a)
    if dtype is not None and arr.dtype.kind == "f" and arr.dtype != dtype:
        arr = arr.astype(dtype)
    return arr


def _ax_numpy(out: Any) -> list:
    return [to_numpy(o) for o in tree_leaves(out) if isinstance(o, Tensor)]


class _TensorRunner(Runner):
    """Calls ``fn`` on Axyvora tensors with autograd off."""

    def __init__(self, fn: Callable[..., Any], dtype: Any, stats: Optional[Callable[[], dict]] = None,
                 lazy: bool = False) -> None:
        self.fn, self.dtype, self._stats, self.lazy = fn, dtype, stats, lazy

    def prepare(self, args: Any) -> tuple:
        return tuple(a if isinstance(a, Tensor) and (a.data.dtype.kind != "f" or a.data.dtype == self.dtype)
                     else _make(_array(a, self.dtype)) for a in args)

    def __call__(self, *args: Any) -> Any:
        with no_grad():
            return self.fn(*args)

    def to_numpy(self, out: Any) -> list:
        return _ax_numpy(out)

    def stats(self) -> dict:
        return self._stats() if self._stats else {}


class _ArrayRunner(Runner):
    """Calls ``fn`` on NumPy arrays (compiled graphs and sessions take arrays directly)."""

    def __init__(self, fn: Callable[..., Any], dtype: Any, stats: Optional[Callable[[], dict]] = None) -> None:
        self.fn, self.dtype, self._stats = fn, dtype, stats

    def prepare(self, args: Any) -> tuple:
        return tuple(_array(a, self.dtype) for a in args)

    def __call__(self, *arrays: Any) -> Any:
        return self.fn(*arrays)

    def to_numpy(self, out: Any) -> list:
        return _ax_numpy(out)

    def stats(self) -> dict:
        return self._stats() if self._stats else {}


class _NativeBackend(Backend):
    framework = "axyvora"
    precisions = ("fp32", "fp16")
    memory_visible = True

    def availability(self, device: str = "cpu") -> Optional[str]:
        if device != "cpu":
            return "the native backends run on the CPU (device='cpu')"
        return super().availability(device)


@register_backend
class EagerBackend(_NativeBackend):
    name = "eager"
    description = "op-by-op execution under no_grad (the baseline)"

    def build(self, model: Any, example: Optional[tuple], *, mode: str, dynamic: bool, precision: str,
              device: str) -> Runner:
        return _TensorRunner(_cast_model(model, precision), _DTYPES[precision])


@register_backend
class JitBackend(_NativeBackend):
    name = "jit"
    captures_graph = True
    description = "ax.jit: trace once per input shape, replay the graph (guards for data-dependent branches)"

    def build(self, model: Any, example: Optional[tuple], *, mode: str, dynamic: bool, precision: str,
              device: str) -> Runner:
        from ..jit import jit

        fn = jit(_cast_model(model, precision))

        def stats() -> dict:
            return {"graphs": fn.num_specializations, "traces": fn.stats["traces"],
                    "guard_failures": fn.stats["guard_failures"], "eager_calls": fn.stats["eager"]}

        runner = _TensorRunner(fn, _DTYPES[precision], stats, lazy=True)
        if example is not None:  # trace now, so compile time is not hidden in the first call
            runner(*runner.prepare(example))
        return runner


@register_backend
class CompileBackend(_NativeBackend):
    name = "compile"
    modes = ("default", "reduce-overhead", "max-autotune")
    captures_graph = True
    description = "ax.compile: optimised inference graph (fusion, folding); reduce-overhead adds a generated " \
                  "executor, max-autotune measures pass pipelines"

    def build(self, model: Any, example: Optional[tuple], *, mode: str, dynamic: bool, precision: str,
              device: str) -> Runner:
        from ..compiler import compile as ax_compile

        m = _cast_model(model, precision)
        dtype = _DTYPES[precision]
        if mode == "max-autotune":
            if example is None:
                raise ValueError("compile mode 'max-autotune' needs example_inputs")
            tuned = ax_compile(m, autotune=tuple(_make(_array(a, dtype)) for a in example), dynamic_batch=dynamic)
            return _ArrayRunner(tuned, dtype, lambda: {"graphs": len(tuned.compiled._cache),
                                                       "config": dict(tuned.config)})
        comp = ax_compile(m, dynamic_batch=dynamic, executor="codegen" if mode == "reduce-overhead" else "interpreter")
        runner = _ArrayRunner(comp, dtype, lambda: {"graphs": len(comp._cache)})
        if example is not None:  # trace + optimise now (compile time), not on the first call
            runner(*runner.prepare(example))
        return runner


@register_backend
class ExportBackend(_NativeBackend):
    name = "export"
    modes = ("default", "plain")
    needs_example = True
    captures_graph = True
    description = "ax.export -> .axm program -> InferenceSession (the serving path)"

    def build(self, model: Any, example: Optional[tuple], *, mode: str, dynamic: bool, precision: str,
              device: str) -> Runner:
        from ..deploy import InferenceSession, export

        dtype = _DTYPES[precision]
        arrays = [_array(a, dtype) for a in example or ()]
        prog = export(_cast_model(model, precision), tuple(_make(a) for a in arrays),
                      dynamic_batch=dynamic and all(a.ndim for a in arrays))
        sess = InferenceSession(prog, optimize=mode == "default")

        def run(*xs: np.ndarray) -> Any:
            return tree_map(_make, sess.run(*xs))

        runner = _ArrayRunner(run, dtype)
        runner.session = sess  # type: ignore[attr-defined]
        return runner


_ORT_TYPES = {"tensor(float)": np.float32, "tensor(float16)": np.float16, "tensor(double)": np.float64,
              "tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(int8)": np.int8,
              "tensor(uint8)": np.uint8, "tensor(bool)": np.bool_}


class _OrtRunner(Runner):
    def __init__(self, sess: Any, out_tree: Any) -> None:
        self.sess, self.out_tree = sess, out_tree
        self.names = [i.name for i in sess.get_inputs()]
        self.dtypes = [_ORT_TYPES.get(i.type) for i in sess.get_inputs()]

    def prepare(self, args: Any) -> tuple:
        out = []
        for a, dt in zip(args, self.dtypes):
            arr = to_numpy(a)
            out.append(np.ascontiguousarray(arr, dtype=dt) if dt is not None else np.ascontiguousarray(arr))
        return tuple(out)

    def __call__(self, *arrays: Any) -> Any:
        outs = self.sess.run(None, dict(zip(self.names, arrays)))
        return tree_unflatten(self.out_tree, [_make(o) for o in outs])

    def to_numpy(self, out: Any) -> list:
        return _ax_numpy(out)


@register_backend
class OnnxRuntimeBackend(Backend):
    name = "onnxruntime"
    framework = "axyvora"
    modes = ("default", "basic")
    precisions = ("fp32", "fp16")
    requires = ("onnxruntime",)
    needs_example = True
    captures_graph = True
    description = "ax.onnx.export -> ONNX Runtime (CPU, or CUDA when onnxruntime-gpu is installed)"

    def availability(self, device: str = "cpu") -> Optional[str]:
        reason = super().availability(device)
        if reason or device == "cpu":
            return reason
        ort = _onnxruntime.load()
        if device == "cuda" and "CUDAExecutionProvider" not in ort.get_available_providers():
            return "onnxruntime has no CUDAExecutionProvider here (install onnxruntime-gpu)"
        return None if device == "cuda" else f"unknown device {device!r}"

    def build(self, model: Any, example: Optional[tuple], *, mode: str, dynamic: bool, precision: str,
              device: str) -> Runner:
        from ..deploy import export
        from ..onnx import export as onnx_export

        dtype = _DTYPES[precision]
        arrays = [_array(a, dtype) for a in example or ()]
        prog = export(_cast_model(model, precision), tuple(_make(a) for a in arrays),
                      dynamic_batch=dynamic and all(a.ndim for a in arrays))
        ort = _onnxruntime.load()
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_ALL if mode == "default"
                                       else ort.GraphOptimizationLevel.ORT_ENABLE_BASIC)
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
        sess = ort.InferenceSession(onnx_export(prog), so, providers=providers)
        return _OrtRunner(sess, prog.out_tree)
