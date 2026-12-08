"""Backend plugin interface, the backend registry, and :func:`optimize`.

A *backend* turns a model into a :class:`Runner`: something that converts inputs to the
backend's native form, runs, and converts outputs back to NumPy. Backends declare what they
need (``requires``: importable modules), which models they accept (``framework``), their
``modes`` and ``precisions``. A backend whose dependency is missing is never an import error:
:meth:`Backend.availability` returns the reason, :func:`backends` lists it, and
:func:`optimize` raises :class:`BackendUnavailable` with that reason (the benchmark harness
records it as *skipped*).
"""

from __future__ import annotations

import importlib.util
import logging
import time
from typing import Any, Optional, Sequence, Union

import numpy as np

logger = logging.getLogger("axyvora.accel")

__all__ = ["Backend", "Runner", "OptimizedModel", "BackendUnavailable", "AccuracyError", "register_backend",
           "get_backend", "backends", "optimize", "framework_of", "TOLERANCES", "PRECISIONS", "compare_outputs"]

#: precisions the harness knows; each backend lists the subset it supports
PRECISIONS = ("fp32", "fp16", "bf16")

#: accuracy tolerance per precision: ``max|out - ref| / max|ref|`` must not exceed it
TOLERANCES = {"fp32": 1e-4, "fp16": 1e-2, "bf16": 5e-2}


class BackendUnavailable(RuntimeError):
    """The backend cannot run here: missing optional dependency, no GPU, unsupported precision, ..."""


class AccuracyError(AssertionError):
    """The optimized model's outputs differ from eager execution by more than the tolerance."""


# --------------------------------------------------------------------------- #
# model / tensor helpers (no framework is imported unless the model comes from it)
# --------------------------------------------------------------------------- #
def framework_of(model: Any) -> str:
    """``"torch"``, ``"tensorflow"`` or ``"axyvora"`` (any other callable of Axyvora tensors)."""
    for cls in type(model).__mro__:
        mod = cls.__module__ or ""
        if mod.startswith("torch.") and cls.__name__ == "Module":
            return "torch"
        if mod.startswith(("keras", "tensorflow", "tf_keras")) and cls.__name__ in ("Model", "Module", "Layer"):
            return "tensorflow"
    return "axyvora"


def to_numpy(x: Any) -> np.ndarray:
    """An array from an Axyvora/torch/TensorFlow tensor, CuPy array or anything array-like."""
    if isinstance(x, np.ndarray):
        return x
    from .._tensor import Tensor

    if isinstance(x, Tensor):
        x = x.data
    if hasattr(x, "__cuda_array_interface__") and hasattr(x, "get"):  # CuPy
        return x.get()
    if type(x).__module__.startswith("torch"):
        x = x.detach()
        if x.dtype.is_floating_point and x.dtype not in (_torch().float32, _torch().float64):
            x = x.float()  # bf16 / fp16 -> fp32 (NumPy has no bf16)
        return x.cpu().numpy()
    if hasattr(x, "numpy") and not isinstance(x, np.generic):  # TensorFlow eager tensors
        return np.asarray(x.numpy())
    return np.asarray(x)


def _torch() -> Any:
    import torch

    return torch


def flat_outputs(out: Any) -> list:
    """Leaves of a (nested) tuple / list / dict output, in order."""
    if isinstance(out, (list, tuple)):
        return [leaf for o in out for leaf in flat_outputs(o)]
    if isinstance(out, dict):
        return [leaf for k in out for leaf in flat_outputs(out[k])]
    if out is None:
        return []
    return [out]


def compare_outputs(got: Sequence[np.ndarray], ref: Sequence[np.ndarray]) -> dict:
    """``max_abs`` and ``max_rel`` (= max_abs / max|ref|) over all outputs; NaNs in the same place match."""
    if len(got) != len(ref):
        return {"max_abs": float("inf"), "max_rel": float("inf"), "detail": f"{len(got)} outputs, expected {len(ref)}"}
    max_abs, scale = 0.0, 0.0
    for g, r in zip(got, ref):
        g64, r64 = np.asarray(g, dtype=np.float64), np.asarray(r, dtype=np.float64)
        if g64.shape != r64.shape:
            return {"max_abs": float("inf"), "max_rel": float("inf"),
                    "detail": f"shape {g64.shape}, expected {r64.shape}"}
        if g64.size == 0:
            continue
        both_nan = np.isnan(g64) & np.isnan(r64)
        diff = np.abs(np.where(both_nan, 0.0, g64 - r64))
        max_abs = max(max_abs, float(np.nanmax(np.where(np.isnan(diff), np.inf, diff))))
        finite = np.abs(r64[np.isfinite(r64)])
        scale = max(scale, float(finite.max()) if finite.size else 0.0)
    return {"max_abs": max_abs, "max_rel": max_abs / scale if scale > 0 else max_abs}


# --------------------------------------------------------------------------- #
# plugin interface
# --------------------------------------------------------------------------- #
class Runner:
    """What a backend builds. Subclasses implement ``__call__`` and usually ``prepare``/``to_numpy``.

    ``prepare`` converts inputs (NumPy arrays or native tensors) to what ``__call__`` takes, once,
    outside any timed region; ``sync`` waits for queued device work (GPU timing).
    """

    #: compiles on the first call (torch.compile, ax.jit): that cost shows up as first-call time
    lazy = False

    def prepare(self, args: Sequence[Any]) -> tuple:
        return tuple(args)

    def __call__(self, *args: Any) -> Any:
        raise NotImplementedError

    def to_numpy(self, out: Any) -> list:
        return [to_numpy(o) for o in flat_outputs(out)]

    def sync(self) -> None:
        return None

    def stats(self) -> dict:
        """Backend counters, e.g. ``{"graphs": 2}`` (graphs compiled so far: recompiles + 1)."""
        return {}


class Backend:
    """Base class of execution backends (see the module docstring)."""

    #: registry key, e.g. ``"compile"`` or ``"torch-compile"``
    name: str = ""
    #: models it accepts: ``"axyvora"``, ``"torch"`` or ``"tensorflow"``
    framework: str = "axyvora"
    modes: tuple = ("default",)
    precisions: tuple = ("fp32",)
    #: importable modules it needs; missing ones make it unavailable (never an import error)
    requires: tuple = ()
    #: ``build`` needs example inputs (export-based backends trace them)
    needs_example: bool = False
    #: its allocations are visible to ``tracemalloc`` (peak memory and ``memory_limit`` work)
    memory_visible: bool = False
    #: captures a graph (graph breaks are reported for it)
    captures_graph: bool = False
    description: str = ""

    def availability(self, device: str = "cpu") -> Optional[str]:
        """``None`` if the backend can run on ``device``, else the reason it cannot."""
        missing = [m for m in self.requires if importlib.util.find_spec(m) is None]
        if missing:
            return f"needs the optional package(s) {', '.join(missing)}"
        return None

    def accepts(self, model: Any) -> bool:
        return framework_of(model) == self.framework

    def build(self, model: Any, example: Optional[tuple], *, mode: str, dynamic: bool, precision: str,
              device: str) -> Runner:
        raise NotImplementedError

    def info(self, device: str = "cpu") -> dict:
        reason = self.availability(device)
        return {"name": self.name, "framework": self.framework, "modes": list(self.modes),
                "precisions": list(self.precisions), "available": reason is None, "reason": reason or "",
                "description": self.description}

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name!r} ({self.framework})>"


_REGISTRY: dict = {}


def register_backend(backend: Union[Backend, type], *, replace: bool = False) -> Backend:
    """Add a backend (an instance or a :class:`Backend` subclass) to the registry; usable as a decorator."""
    inst = backend() if isinstance(backend, type) else backend
    if not inst.name:
        raise ValueError("a backend needs a name")
    if inst.name in _REGISTRY and not replace:
        raise ValueError(f"a backend named {inst.name!r} is already registered (pass replace=True)")
    _REGISTRY[inst.name] = inst
    return backend if isinstance(backend, type) else inst


def get_backend(name: str) -> Backend:
    _ensure_builtins()
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown backend {name!r}; known: {sorted(_REGISTRY)}") from None


def backends(device: str = "cpu") -> list:
    """Every registered backend with its availability on ``device`` (dicts, see :meth:`Backend.info`)."""
    _ensure_builtins()
    order = {"axyvora": 0, "torch": 1, "tensorflow": 2}
    return [b.info(device) for b in sorted(_REGISTRY.values(), key=lambda b: order.get(b.framework, 3))]


def _ensure_builtins() -> None:
    if "eager" not in _REGISTRY:
        from . import external, native  # noqa: F401 - registers the built-in backends


# --------------------------------------------------------------------------- #
# optimize()
# --------------------------------------------------------------------------- #
class OptimizedModel:
    """What :func:`optimize` returns: call it like the original model.

    Attributes: ``backend``, ``mode``, ``precision``, ``dynamic``, ``compile_seconds`` (time spent
    in :func:`optimize`: tracing, passes, export, session creation), ``first_call_seconds`` (the
    first call; includes lazy compilation for ``torch-compile`` / ``jit``), ``accuracy``
    (``max_abs`` / ``max_rel`` against eager, with ``ok``), ``graph_breaks`` (an
    :class:`~axyvora.accel.explain.ExplainReport` or ``None``) and ``memory`` (a
    :class:`~axyvora.accel.memory.MemoryReport` when ``memory_limit`` was given).
    """

    def __init__(self, model: Any, backend: Backend, runner: Runner, *, mode: str, precision: str, dynamic: bool,
                 device: str, compile_seconds: float) -> None:
        self.model, self.backend, self.runner = model, backend.name, runner
        self.framework = backend.framework
        self.mode, self.precision, self.dynamic, self.device = mode, precision, dynamic, device
        self.compile_seconds = compile_seconds
        self.first_call_seconds: Optional[float] = None
        self.accuracy: Optional[dict] = None
        self.graph_breaks: Any = None
        self.memory: Any = None
        self.micro_batch: Optional[int] = None
        self._out_def: Any = None

    def __call__(self, *args: Any) -> Any:
        if self.micro_batch is not None:
            return self._wrap(self.run(*args))
        native = self.runner.prepare(args)
        if self.first_call_seconds is None:
            t0 = time.perf_counter()
            out = self.runner(*native)
            self.runner.sync()
            self.first_call_seconds = time.perf_counter() - t0
            return out
        return self.runner(*native)

    def run(self, *args: Any) -> list:
        """Flat list of NumPy outputs (split into micro-batches when a memory limit requires it)."""
        if self.micro_batch is None:
            return self.runner.to_numpy(self(*args))
        from .memory import run_micro_batched

        return run_micro_batched(self.runner, [to_numpy(a) for a in args], self.micro_batch)

    def _wrap(self, arrays: list) -> Any:
        if self.framework != "axyvora" or self._out_def is None:
            return arrays
        from .._tensor import _make
        from ..tree import tree_unflatten

        return tree_unflatten(self._out_def, [_make(a) for a in arrays])

    def stats(self) -> dict:
        return self.runner.stats()

    def summary(self) -> str:
        parts = [f"backend={self.backend}", f"mode={self.mode}", f"precision={self.precision}",
                 f"compile={self.compile_seconds:.3f}s"]
        if self.first_call_seconds is not None:
            parts.append(f"first_call={self.first_call_seconds * 1e3:.1f}ms")
        if self.accuracy:
            parts.append(f"max_rel_err={self.accuracy['max_rel']:.2e}")
        if self.graph_breaks is not None:
            parts.append(f"graph_breaks={self.graph_breaks.num_breaks}")
        if self.memory is not None:
            parts.append(f"micro_batch={self.memory.micro_batch}")
        return "OptimizedModel(" + ", ".join(parts) + ")"

    __repr__ = summary


def _as_example(example_inputs: Any) -> Optional[tuple]:
    if example_inputs is None:
        return None
    if not isinstance(example_inputs, (tuple, list)):
        example_inputs = (example_inputs,)
    return tuple(to_numpy(a) for a in example_inputs)


def reference_outputs(model: Any, example: tuple) -> list:
    """Eager float32 outputs of ``model`` on ``example`` (NumPy arrays), in its own framework."""
    fw = framework_of(model)
    if fw == "torch":
        torch = _torch()
        with torch.inference_mode():
            dev = next((p.device for p in model.parameters()), torch.device("cpu"))
            out = model(*[torch.from_numpy(np.ascontiguousarray(a)).to(dev) for a in example])
        return [to_numpy(o) for o in flat_outputs(out)]
    if fw == "tensorflow":
        import tensorflow as tf

        return [to_numpy(o) for o in flat_outputs(model(*[tf.constant(a) for a in example]))]
    from .._state import no_grad
    from .._tensor import Tensor, _make
    from ..tree import tree_leaves

    with no_grad():
        out = model(*[_make(a) for a in example])
    return [to_numpy(o) for o in tree_leaves(out) if isinstance(o, Tensor)]


def optimize(model: Any, backend: str = "compile", mode: str = "default", memory_limit: Union[int, str, None] = None,
             *, example_inputs: Any = None, dynamic: bool = True, precision: str = "fp32", device: str = "cpu",
             check: Union[bool, str] = True, explain: Optional[bool] = None,
             candidates: Optional[Sequence[str]] = None) -> OptimizedModel:
    """Prepare ``model`` for fast inference with one backend; returns an :class:`OptimizedModel`.

    Args:
        model: an Axyvora ``nn.Module`` (or function of tensors), a ``torch.nn.Module`` or a Keras model.
        backend: a name from :func:`backends` (``eager``, ``jit``, ``compile``, ``export``,
            ``onnxruntime``, ``torch-eager``, ``torch-compile``, ``torchscript``, ``torch-onnxrt``,
            ``tensorrt``, ``tf-eager``, ``tf-xla``, ...), or ``"auto"``: measure every available
            backend for the model's framework on ``example_inputs`` and keep the fastest one
            whose outputs match eager.
        mode: backend mode, e.g. ``"default"``, ``"reduce-overhead"``, ``"max-autotune"``.
        memory_limit: bytes or a string like ``"256MB"`` / ``"1GiB"``. Large batches are then run in
            micro-batches sized so the *measured* peak (weights + inputs + activations + outputs)
            stays under the limit; see :func:`axyvora.accel.memory.plan_inference_memory`.
        example_inputs: a tensor/array or tuple of them. Needed by export-based backends, by
            ``memory_limit`` and ``"auto"``; when given, outputs are also checked against eager.
        dynamic: one graph for every batch size (``False``: one specialisation per input shape).
        precision: ``"fp32"``, ``"fp16"`` or ``"bf16"`` (where the backend supports it).
        check: compare outputs with eager on ``example_inputs``; ``True`` raises
            :class:`AccuracyError` beyond :data:`TOLERANCES`, ``"warn"`` logs a warning, ``False`` skips.
        explain: report graph breaks (default: for graph-capturing backends when examples are given).
        candidates: backends tried by ``backend="auto"`` (default: every available one).
    """
    example = _as_example(example_inputs)
    if backend == "auto":
        return _auto(model, example, memory_limit=memory_limit, dynamic=dynamic, precision=precision,
                     device=device, check=check, candidates=candidates)
    be = get_backend(backend)
    if mode not in be.modes:
        raise ValueError(f"backend {be.name!r} has modes {list(be.modes)}, got {mode!r}")
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    if precision not in be.precisions:
        raise BackendUnavailable(f"backend {be.name!r} supports {list(be.precisions)}, not {precision}"
                                 + (" (NumPy has no bfloat16 arithmetic; use a torch backend)"
                                    if precision == "bf16" and be.framework == "axyvora" else ""))
    reason = be.availability(device)
    if reason:
        raise BackendUnavailable(f"backend {be.name!r} is unavailable: {reason}")
    if not be.accepts(model):
        raise TypeError(f"backend {be.name!r} runs {be.framework} models, got a {framework_of(model)} model")
    if example is None and (be.needs_example or memory_limit is not None):
        why = "memory_limit" if memory_limit is not None else f"backend {be.name!r}"
        raise ValueError(f"{why} needs example_inputs")
    if memory_limit is not None and not be.memory_visible:
        raise BackendUnavailable(f"memory_limit needs a backend whose allocations can be measured "
                                 f"(eager, jit, compile, export), not {be.name!r}")
    graph_breaks = None
    if explain is None:
        explain = be.captures_graph and example is not None
    if explain and example is not None:  # before building: analysing must not disturb compiled caches
        from .explain import explain as _explain

        try:
            graph_breaks = _explain(model, *example)
            if graph_breaks.num_breaks:
                logger.warning("%s: %d graph break(s):\n%s", be.name, graph_breaks.num_breaks, graph_breaks.format())
        except Exception as e:  # noqa: BLE001 - explaining is informational
            logger.info("graph-break analysis failed: %s", e)
    t0 = time.perf_counter()
    backend_bytes = 0
    if memory_limit is not None:  # what the backend keeps (graph constants, a cast copy) counts towards the limit
        from .memory import measure_peak

        runner, _, backend_bytes = measure_peak(be.build, model, example, mode=mode, dynamic=dynamic,
                                                precision=precision, device=device)
    else:
        runner = be.build(model, example, mode=mode, dynamic=dynamic, precision=precision, device=device)
    om = OptimizedModel(model, be, runner, mode=mode, precision=precision, dynamic=dynamic, device=device,
                        compile_seconds=time.perf_counter() - t0)
    om.graph_breaks = graph_breaks
    if check and example is not None:
        got = om.run(*example)
        acc = compare_outputs(got, reference_outputs(model, example))
        acc["tolerance"] = TOLERANCES[precision]
        acc["ok"] = acc["max_rel"] <= acc["tolerance"]
        om.accuracy = acc
        if not acc["ok"]:
            msg = (f"{be.name} ({mode}, {precision}) differs from eager: max_rel {acc['max_rel']:.3g} > "
                   f"{acc['tolerance']:g} (max_abs {acc['max_abs']:.3g}) {acc.get('detail', '')}".rstrip())
            if check == "warn":
                logger.warning(msg)
            else:
                raise AccuracyError(msg)
    if memory_limit is not None:
        from .memory import parse_bytes, plan_inference_memory

        om.memory = plan_inference_memory(om, model, example, parse_bytes(memory_limit), backend_bytes)
        batch = example[0].shape[0] if example[0].ndim else 1
        om.micro_batch = om.memory.micro_batch if om.memory.micro_batch < batch else None
        if om.micro_batch is not None and framework_of(model) == "axyvora":
            from .._tensor import _make
            from ..tree import tree_flatten

            with _no_grad():
                _, om._out_def = tree_flatten(model(*[_make(a[:1]) for a in example]))
    return om


def _no_grad() -> Any:
    from .._state import no_grad

    return no_grad()


def _auto(model: Any, example: Optional[tuple], *, memory_limit: Any, dynamic: bool, precision: str, device: str,
          check: Union[bool, str], candidates: Optional[Sequence[str]]) -> OptimizedModel:
    if example is None:
        raise ValueError("backend='auto' needs example_inputs to measure the candidates")
    from .stats import time_calls

    fw = framework_of(model)
    names = list(candidates) if candidates else [b["name"] for b in backends(device)
                                                 if b["available"] and b["framework"] == fw]
    tried, best = [], None
    for name in names:
        be = get_backend(name)
        if precision not in be.precisions or (memory_limit is not None and not be.memory_visible):
            continue
        try:
            om = optimize(model, name, be.modes[0], memory_limit, example_inputs=example, dynamic=dynamic,
                          precision=precision, device=device, check=True, explain=False)
            native = om.runner.prepare(example)
            ms = time_calls(lambda r=om.runner, a=native: r(*a), om.runner.sync, min_time=0.2, rounds=3)["p50_ms"]
        except Exception as e:  # noqa: BLE001 - a failing candidate is skipped, with its reason
            tried.append({"backend": name, "error": f"{type(e).__name__}: {e}"})
            continue
        tried.append({"backend": name, "p50_ms": ms})
        if best is None or ms < best[0]:
            best = (ms, om)
    if best is None:
        raise BackendUnavailable(f"no backend could run the model: {tried}")
    best[1].candidates = tried  # type: ignore[attr-defined]
    logger.info("auto: picked %s (%.3f ms) out of %s", best[1].backend, best[0], tried)
    return best[1]

