"""Memory limits: measured peaks, micro-batching for inference, checkpointing / accumulation for training.

Peak memory here is *measured*, not estimated: NumPy reports every array allocation to Python's
:mod:`tracemalloc`, so the peak of a call (activations, temporaries, outputs) is exact for the
NumPy-backed backends (``eager``, ``jit``, ``compile``, ``export``). ONNX Runtime and PyTorch
allocate outside Python's allocator, so ``memory_limit`` is not offered for them.

**Inference** (:func:`plan_inference_memory`, used by ``optimize(..., memory_limit=...)``): the
call is probed at two small batch sizes, a linear model ``peak(b) = a + k*b`` gives the largest
micro-batch that should fit, and the micro-batched call is then *measured* at the example batch
size; the micro-batch shrinks until the measured peak (weights + backend constants + inputs +
activations + outputs) is under the limit. This is the batch-splitting strategy of memory-safe
compilers, applied at the model boundary: every op sees smaller tensors, so the activation
peak shrinks proportionally.

**Training** (:func:`plan_training_memory`): candidates combine activation checkpointing
(rematerialisation: recompute activations in the backward pass; applies to ``nn.Sequential`` and
transformer stacks) with gradient accumulation over micro-batches. Each candidate's training step
is measured (peak and time); the plan keeps the fastest one that fits and runs steps with it. A
strategy with more overhead is kept only if it is at least 5% faster than a simpler one that fits.

Measurements use the process-wide ``tracemalloc`` tracer: allocations made by other threads
during a measurement are counted too.
"""

from __future__ import annotations

import contextlib
import re
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional, Sequence, Union

import numpy as np

__all__ = ["parse_bytes", "format_bytes", "measure_peak", "model_bytes", "MemoryReport", "MemoryLimitError",
           "plan_inference_memory", "run_micro_batched", "TrainingMemoryPlan", "plan_training_memory"]

_UNITS = {"b": 1, "kb": 10 ** 3, "mb": 10 ** 6, "gb": 10 ** 9, "tb": 10 ** 12, "kib": 2 ** 10, "mib": 2 ** 20,
          "gib": 2 ** 30, "tib": 2 ** 40, "k": 2 ** 10, "m": 2 ** 20, "g": 2 ** 30}


class MemoryLimitError(RuntimeError):
    """No strategy keeps the measured peak under the limit."""


def parse_bytes(value: Union[int, float, str]) -> int:
    """``64 * 2**20``, ``"64MB"`` (10**6), ``"64MiB"`` (2**20), ``"1.5GiB"`` -> bytes."""
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, float):
        return int(value)
    m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*([a-zA-Z]*)\s*", str(value))
    unit = (m.group(2).lower() or "b") if m else ""
    if not m or unit not in _UNITS:
        raise ValueError(f"cannot parse a memory size from {value!r} (examples: 512MB, 2GiB, 1048576)")
    return int(float(m.group(1)) * _UNITS[unit])


def format_bytes(n: Optional[float]) -> str:
    if n is None:
        return "n/a"
    for unit, size in (("GiB", 2 ** 30), ("MiB", 2 ** 20), ("KiB", 2 ** 10)):
        if abs(n) >= size:
            return f"{n / size:.2f} {unit}"
    return f"{int(n)} B"


@contextlib.contextmanager
def _tracing() -> Iterator[None]:
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    try:
        yield
    finally:
        if started:
            tracemalloc.stop()


def measure_peak(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple:
    """Run ``fn(*args, **kwargs)``; returns ``(result, peak_bytes, retained_bytes)``.

    ``peak_bytes``: the highest amount of memory allocated during the call on top of what was
    allocated before it; ``retained_bytes``: what is still allocated afterwards (e.g. outputs).
    """
    with _tracing():
        tracemalloc.reset_peak()
        before, _ = tracemalloc.get_traced_memory()
        out = fn(*args, **kwargs)
        after, peak = tracemalloc.get_traced_memory()
    return out, max(0, peak - before), max(0, after - before)


def model_bytes(model: Any) -> int:
    """Bytes held by an Axyvora module's parameters and buffers (0 for a plain function)."""
    from .base import to_numpy

    sd = getattr(model, "state_dict", None)
    if sd is None:
        return 0
    seen, total = set(), 0
    for v in sd().values():
        arr = to_numpy(v)
        if id(arr) not in seen:
            seen.add(id(arr))
            total += arr.nbytes
    return total


# --------------------------------------------------------------------------- #
# inference
# --------------------------------------------------------------------------- #
@dataclass
class MemoryReport:
    """How a model is run under a memory limit, with the measured peak."""

    limit: int
    batch: int
    micro_batch: int
    weights_bytes: int
    backend_bytes: int
    input_bytes: int
    estimated_unsplit_bytes: float
    measured_bytes: int
    probes: list = field(default_factory=list)

    @property
    def fits(self) -> bool:
        return self.measured_bytes <= self.limit

    @property
    def chunks(self) -> int:
        return -(-self.batch // self.micro_batch)

    def format(self) -> str:
        how = "no split needed" if self.micro_batch >= self.batch else \
            f"{self.chunks} micro-batches of {self.micro_batch}"
        return (f"limit {format_bytes(self.limit)}: batch {self.batch} -> {how}; measured peak "
                f"{format_bytes(self.measured_bytes)} (weights {format_bytes(self.weights_bytes)}, backend "
                f"{format_bytes(self.backend_bytes)}, inputs {format_bytes(self.input_bytes)}); unsplit estimate "
                f"{format_bytes(self.estimated_unsplit_bytes)}; {'fits' if self.fits else 'DOES NOT FIT'}")

    __str__ = format

    def to_dict(self) -> dict:
        return {"limit": self.limit, "batch": self.batch, "micro_batch": self.micro_batch,
                "weights_bytes": self.weights_bytes, "backend_bytes": self.backend_bytes,
                "input_bytes": self.input_bytes, "estimated_unsplit_bytes": self.estimated_unsplit_bytes,
                "measured_bytes": self.measured_bytes, "fits": self.fits, "probes": self.probes}


def run_micro_batched(runner: Any, arrays: Sequence[np.ndarray], micro_batch: int) -> list:
    """Run ``runner`` on ``arrays`` in slices of ``micro_batch`` rows; outputs are written into one buffer each."""
    batch = arrays[0].shape[0]
    outs: Optional[list] = None
    for s in range(0, batch, micro_batch):
        e = min(batch, s + micro_batch)
        res = runner.to_numpy(runner(*runner.prepare([a[s:e] for a in arrays])))
        if outs is None:
            if any(r.ndim == 0 or r.shape[0] != e - s for r in res):
                raise ValueError("micro-batching needs every output to have the batch as its first dimension")
            outs = [np.empty((batch,) + r.shape[1:], r.dtype) for r in res]
        for o, r in zip(outs, res):
            o[s:e] = r
    return outs or []


def _probe(runner: Any, arrays: Sequence[np.ndarray], b: int) -> tuple:
    native = runner.prepare([a[:b] for a in arrays])
    runner(*native)  # warm-up: lazy tracing for a new shape is not part of the steady-state peak
    out, peak, _ = measure_peak(runner, *native)
    out_bytes = sum(r.nbytes for r in runner.to_numpy(out))
    return peak, out_bytes


def plan_inference_memory(om: Any, model: Any, example: tuple, limit: int, backend_bytes: int = 0) -> MemoryReport:
    """Choose and verify a micro-batch size for ``om`` (an :class:`~axyvora.accel.base.OptimizedModel`)."""
    runner = om.runner
    arrays = [np.asarray(a) for a in example]
    if not arrays or arrays[0].ndim == 0:
        raise ValueError("memory_limit needs batched example inputs (batch = first dimension)")
    batch = arrays[0].shape[0]
    if any(a.ndim == 0 or a.shape[0] != batch for a in arrays):
        raise ValueError("memory_limit needs every input to have the same batch size in its first dimension")
    weights = model_bytes(model)
    inputs = sum(a.nbytes for a in runner.prepare(arrays) if hasattr(a, "nbytes"))
    fixed = weights + backend_bytes + inputs
    if fixed > limit:
        raise MemoryLimitError(f"weights ({format_bytes(weights)}) + backend constants ({format_bytes(backend_bytes)}) "
                               f"+ inputs ({format_bytes(inputs)}) alone exceed the limit {format_bytes(limit)}")
    sizes = sorted({max(1, batch // 8), max(1, batch // 4)}) if batch >= 8 else sorted({1, min(2, batch)})
    probes = []
    for b in sizes:
        peak, out_b = _probe(runner, arrays, b)
        probes.append({"batch": b, "peak_bytes": peak, "output_bytes": out_b})
    if len(probes) >= 2:
        (b1, p1), (b2, p2) = [(p["batch"], p["peak_bytes"]) for p in probes[:2]]
        slope = max(0.0, (p2 - p1) / (b2 - b1))
        intercept = max(0.0, p1 - slope * b1)
    else:
        slope, intercept = float(probes[0]["peak_bytes"]), 0.0
    out_per_row = probes[-1]["output_bytes"] / probes[-1]["batch"]
    unsplit = fixed + intercept + slope * batch
    if unsplit <= limit:
        micro = batch
    else:
        room = limit - fixed - intercept - out_per_row * batch
        micro = int(room // slope) if slope > 0 else batch
        micro = max(1, min(batch, micro))
    while True:
        if micro >= batch:
            _, peak, _ = measure_peak(runner, *runner.prepare(arrays))
        else:
            _, peak, _ = measure_peak(run_micro_batched, runner, arrays, micro)
        measured = fixed + peak
        if measured <= limit or micro == 1:
            break
        micro = max(1, int(micro * 0.75))
    report = MemoryReport(limit, batch, micro, weights, backend_bytes, inputs, unsplit, measured, probes)
    if not report.fits:
        raise MemoryLimitError(f"even micro-batches of 1 need {format_bytes(measured)} (limit {format_bytes(limit)}): "
                               f"{report.format()}")
    return report


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
@dataclass
class TrainingMemoryPlan:
    """The training-step strategy chosen by :func:`plan_training_memory`; :meth:`step` applies it."""

    checkpoint: bool
    micro_batches: int
    limit: int
    resident_bytes: int
    table: list
    model: Any = None
    loss_fn: Any = None

    @property
    def label(self) -> str:
        return _label(self.checkpoint, self.micro_batches)

    def step(self, optimizer: Any, *batch: Any) -> float:
        """One optimizer step on ``batch = (inputs..., target)`` with this plan; returns the mean loss.

        The loss function must average over the batch (``reduction="mean"``): micro-batch losses
        are weighted by their share of the batch, so gradients equal the full-batch ones.
        """
        optimizer.zero_grad()
        loss = _train_step(self.model, self.loss_fn, batch, self.micro_batches, self.checkpoint)
        optimizer.step()
        return loss

    def format(self) -> str:
        w = max([len("strategy")] + [len(r["strategy"]) for r in self.table]) + 2
        lines = [f"limit {format_bytes(self.limit)} (resident: weights + optimizer state "
                 f"{format_bytes(self.resident_bytes)}); chosen: {self.label}",
                 f"  {'strategy':<{w}}{'peak':>12}{'step ms':>10}  fits"]
        for r in self.table:
            lines.append(f"  {r['strategy']:<{w}}{format_bytes(r['total_bytes']):>12}{r['step_ms']:>10.1f}  "
                         f"{'yes' if r['fits'] else 'no'}")
        return "\n".join(lines)

    __str__ = format


def _label(checkpoint: bool, k: int) -> str:
    parts = (["activation checkpointing"] if checkpoint else []) + ([f"{k} micro-batches"] if k > 1 else [])
    return " + ".join(parts) or "plain"


def _train_step(model: Any, loss_fn: Callable[..., Any], batch: Sequence[Any], k: int, checkpoint: bool) -> float:
    from .._tensor import _make
    from .base import to_numpy

    *inputs, target = [to_numpy(b) for b in batch]
    if checkpoint:
        model.gradient_checkpointing_enable()
    else:
        model.gradient_checkpointing_disable()
    n = len(target)
    bounds = np.linspace(0, n, min(k, n) + 1).astype(int)
    total = 0.0
    for s, e in zip(bounds, bounds[1:]):
        out = model(*[_make(x[s:e]) for x in inputs])
        loss = loss_fn(out, _make(target[s:e])) * ((e - s) / n)
        loss.backward()
        total += float(loss.item())
    return total


_CLEAR_WIN = 0.05  # how much faster a more complex training strategy must be to be chosen


def plan_training_memory(model: Any, loss_fn: Callable[..., Any], example_batch: Sequence[Any],
                         memory_limit: Union[int, str], *, optimizer_state_factor: float = 2.0,
                         max_micro_batches: int = 16, repeat: int = 2) -> TrainingMemoryPlan:
    """Measure checkpointing / accumulation candidates and keep the fastest one under ``memory_limit``.

    ``example_batch`` is ``(inputs..., target)`` at the batch size you train with.
    ``optimizer_state_factor``: optimizer state as a multiple of the parameters (2 for Adam/AdamW,
    1 for SGD with momentum, 0 for plain SGD); weights and that state count as resident memory.
    Gradients, activations and temporaries are measured. Planning runs forward and backward passes
    but no optimizer step, so the weights do not change.
    """
    limit = parse_bytes(memory_limit)
    params = list(model.parameters())
    resident = int(sum(p.data.nbytes for p in params) * (1 + optimizer_state_factor))
    n = len(example_batch[-1])
    candidates = [(False, 1), (False, 2), (True, 1)]
    k = 2
    while k * 2 <= min(n, max_micro_batches):
        k *= 2
        candidates += [(False, k), (True, k // 2)]
    table, fitting = [], []
    was_ckpt = bool(model.__dict__.get("gradient_checkpointing"))
    try:
        for ckpt, k in candidates:
            for p in params:
                p.grad = None
            _, peak, _ = measure_peak(_train_step, model, loss_fn, example_batch, k, ckpt)
            times = []
            for _ in range(max(1, repeat)):
                for p in params:
                    p.grad = None
                t0 = time.perf_counter()
                _train_step(model, loss_fn, example_batch, k, ckpt)
                times.append(time.perf_counter() - t0)
            row = {"strategy": _label(ckpt, k), "checkpoint": ckpt, "micro_batches": k, "peak_bytes": peak,
                   "total_bytes": resident + peak, "step_ms": 1e3 * min(times),  # noise only adds time
                   "fits": resident + peak <= limit}
            table.append(row)
            if row["fits"]:
                fitting.append(row)
                if len(fitting) == 2:  # candidates come cheapest-first: compare the first two that fit
                    break
    finally:
        for p in params:
            p.grad = None
        (model.gradient_checkpointing_enable if was_ckpt else model.gradient_checkpointing_disable)()
    if not fitting:
        best = min(table, key=lambda r: r["total_bytes"])
        raise MemoryLimitError(f"no strategy fits {format_bytes(limit)}: the smallest measured peak is "
                               f"{format_bytes(best['total_bytes'])} ({best['strategy']})")
    # candidates come simplest-first: a later one must be clearly faster, not faster by timing noise
    best = fitting[0]
    for row in fitting[1:]:
        if row["step_ms"] < best["step_ms"] * (1 - _CLEAR_WIN):
            best = row
    return TrainingMemoryPlan(best["checkpoint"], best["micro_batches"], limit, resident, table, model, loss_fn)
