"""Utilities: model summaries, op-level profiling, timing and logging."""

from __future__ import annotations

import logging
import time
from typing import Any, Optional, Sequence

from .._state import STATE, no_grad
from .._tensor import Tensor

__all__ = ["summary", "count_parameters", "Profiler", "profile", "Timer", "get_logger"]


def count_parameters(model: Any) -> tuple[int, int]:
    """``(total, trainable)`` parameter counts."""
    total = trainable = 0
    for p in model.parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    return total, trainable


def _shape_of(out: Any) -> str:
    if isinstance(out, Tensor):
        return str(list(out.shape))
    if isinstance(out, (tuple, list)):
        return "[" + ", ".join(_shape_of(o) for o in out if o is not None) + "]"
    return type(out).__name__


def summary(model: Any, *example_inputs: Any, input_size: Optional[Sequence[int]] = None, dtype: Any = None,
            print_fn: Any = print) -> str:
    """Print (and return) a layer-by-layer table of output shapes and parameter counts.

    Pass example tensors, or ``input_size=(batch, ...)`` to use random inputs.
    """
    from .. import ops

    if not example_inputs:
        if input_size is None:
            raise ValueError("pass example inputs or input_size")
        example_inputs = (ops.randn(*input_size, dtype=dtype),)
    rows: list[tuple[str, str, str, int]] = []
    handles = []
    for name, mod in model.named_modules():
        if name and not list(mod.children()):
            n_params = sum(p.numel() for p in mod.parameters(recurse=False))

            def hook(m: Any, inp: Any, out: Any, name: str = name, n: int = n_params) -> None:
                rows.append((name, type(m).__name__, _shape_of(out), n))

            handles.append(mod.register_forward_hook(hook))
    was_training = model.training
    model.eval()
    try:
        with no_grad():
            out = model(*example_inputs)
    finally:
        model.train(was_training)
        for h in handles:
            h.remove()
    total, trainable = count_parameters(model)
    size_mb = sum(p.nbytes for p in model.parameters()) / 1e6
    w0 = max([len("Layer (type)")] + [len(f"{n} ({t})") for n, t, _, _ in rows]) + 2
    w1 = max([len("Output Shape")] + [len(s) for _, _, s, _ in rows]) + 2
    line = "=" * (w0 + w1 + 12)
    lines = [f"Model: {type(model).__name__}", line,
             f"{'Layer (type)':<{w0}}{'Output Shape':<{w1}}{'Param #':>12}", line]
    for n, t, s, p in rows:
        lines.append(f"{n + ' (' + t + ')':<{w0}}{s:<{w1}}{p:>12,}")
    lines += [line, f"Total params: {total:,}", f"Trainable params: {trainable:,}",
              f"Non-trainable params: {total - trainable:,}", f"Parameter size: {size_mb:.2f} MB",
              f"Output shape: {_shape_of(out)}", line]
    text = "\n".join(lines)
    if print_fn is not None:
        print_fn(text)
    return text


class Profiler:
    """Op-level profiler (forward *and* backward ops).

    Example::

        with ax.utils.profile() as prof:
            loss = model(x).sum(); loss.backward()
        print(prof.table())
    """

    records_ops = False  # observes timings only; autograd fast paths stay enabled

    def __init__(self) -> None:
        self.stats: dict[str, list[float]] = {}
        self._prev: Any = None
        self.wall = 0.0

    # observer protocol
    def begin(self, fn: Any) -> float:
        return time.perf_counter()

    def end(self, fn: Any, inputs: tuple, attrs: dict, out: Tensor, token: float) -> None:
        dt = time.perf_counter() - token
        s = self.stats.setdefault(fn.op_name, [0, 0.0, 0.0, 0.0])
        s[0] += 1
        s[1] += dt
        s[2] = max(s[2], dt)
        s[3] += out.data.nbytes if hasattr(out.data, "nbytes") else 0

    def concretize(self, t: Tensor) -> None:
        pass

    def inplace(self, t: Tensor) -> None:
        pass

    def stateful_backward(self) -> None:
        pass

    def side_effect(self, what: str) -> None:
        pass

    def __enter__(self) -> "Profiler":
        if STATE.observer is not None:
            raise RuntimeError("profile() cannot be nested inside another profiler or a jit trace")
        self._prev = STATE.observer
        STATE.observer = self
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        STATE.observer = self._prev
        self.wall = time.perf_counter() - self._t0

    @property
    def op_time(self) -> float:
        return sum(s[1] for s in self.stats.values())

    def table(self, sort_by: str = "total", limit: int = 25) -> str:
        key = {"total": 1, "count": 0, "max": 2, "bytes": 3}[sort_by]
        items = sorted(self.stats.items(), key=lambda kv: -kv[1][key])[:limit]
        total = max(self.op_time, 1e-12)
        lines = [f"{'op':<24}{'calls':>8}{'total ms':>12}{'avg us':>10}{'max us':>10}{'% time':>9}{'out MB':>10}",
                 "-" * 83]
        for name, (n, t, mx, nbytes) in items:
            lines.append(f"{name:<24}{int(n):>8}{t * 1e3:>12.2f}{t / n * 1e6:>10.1f}{mx * 1e6:>10.1f}"
                         f"{100 * t / total:>8.1f}%{nbytes / 1e6:>10.2f}")
        lines.append("-" * 83)
        n_ops = sum(int(s[0]) for s in self.stats.values())
        overhead = max(self.wall - self.op_time, 0) * 1e3
        lines.append(f"ops: {n_ops}   op time: {self.op_time * 1e3:.2f} ms   wall: {self.wall * 1e3:.2f} ms"
                     f"   (python overhead {overhead:.2f} ms)")
        return "\n".join(lines)


def profile() -> Profiler:
    return Profiler()


class Timer:
    """``with Timer() as t: ...`` then ``t.elapsed`` (seconds)."""

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed = time.perf_counter() - self.start


def get_logger(name: str = "axyvora", level: int = logging.INFO) -> logging.Logger:
    """A logger with a sensible default console handler (idempotent)."""
    log = logging.getLogger(name)
    if not log.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        log.addHandler(h)
    log.setLevel(level)
    return log

