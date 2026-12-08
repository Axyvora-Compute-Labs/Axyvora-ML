"""Accel: compiler-accelerated execution, graph-break reports, memory limits and benchmarks.

One function prepares a model for fast inference with any backend, behind one interface::

    import axyvora as ax

    fast = ax.accel.optimize(model, "compile", "reduce-overhead", example_inputs=x)   # Axyvora graph compiler
    ort = ax.accel.optimize(model, "onnxruntime", example_inputs=x)                   # ONNX Runtime kernels
    best = ax.accel.optimize(model, "auto", example_inputs=x)                         # measure all, keep fastest
    small = ax.accel.optimize(model, "compile", memory_limit="64MB", example_inputs=x_big)  # micro-batches
    y = fast(x)                         # same outputs as model(x) (checked against eager on `x`)

    print(ax.accel.explain(model, x))   # what prevents graph capture, where, how to fix it
    plan = ax.accel.plan_training_memory(model, loss_fn, (x, y), "512MB")   # checkpointing / accumulation

Backends (:func:`backends` lists them with their availability): ``eager``, ``jit``, ``compile``
(modes ``default``, ``reduce-overhead``, ``max-autotune``), ``export`` (the ``.axm`` serving path),
``onnxruntime``; for PyTorch models ``torch-eager``, ``torch-compile`` (``default``,
``reduce-overhead``, ``max-autotune``), ``torchscript``, ``torch-onnxrt``, ``tensorrt``; for Keras
models ``tf-eager`` and ``tf-xla``. Optional packages are never required: a backend whose package
is missing is reported as unavailable, with the reason. :func:`register_backend` adds your own.

The benchmark harness (:func:`run_benchmark`, ``python -m axyvora.accel bench``) sweeps models,
backends, modes, precisions and batch sizes and reports compile time, first-call cost, p50/p95/p99
latency, throughput, peak memory and the error against eager, with geometric-mean speed-ups;
``docs/accel.md`` explains the methodology and how to read the results.
"""

from __future__ import annotations

from .base import (
    PRECISIONS,
    TOLERANCES,
    AccuracyError,
    Backend,
    BackendUnavailable,
    OptimizedModel,
    Runner,
    backends,
    compare_outputs,
    framework_of,
    get_backend,
    optimize,
    register_backend,
)
from .bench import BenchConfig, BenchReport, environment, run_benchmark
from .explain import ExplainReport, GraphBreak, explain
from .memory import (
    MemoryLimitError,
    MemoryReport,
    TrainingMemoryPlan,
    format_bytes,
    measure_peak,
    parse_bytes,
    plan_inference_memory,
    plan_training_memory,
    run_micro_batched,
)
from .models import ModelSpec, get_model, list_models
from .stats import geomean, time_calls

__all__ = [
    "optimize", "OptimizedModel", "backends", "get_backend", "register_backend", "Backend", "Runner",
    "BackendUnavailable", "AccuracyError", "framework_of", "compare_outputs", "TOLERANCES", "PRECISIONS",
    "explain", "ExplainReport", "GraphBreak",
    "measure_peak", "parse_bytes", "format_bytes", "MemoryReport", "MemoryLimitError", "plan_inference_memory",
    "run_micro_batched", "plan_training_memory", "TrainingMemoryPlan",
    "BenchConfig", "BenchReport", "run_benchmark", "environment", "ModelSpec", "get_model", "list_models",
    "time_calls", "geomean",
]
