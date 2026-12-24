"""Thread-local runtime state shared by the whole framework.

Gradient recording mode and the active op *observer* (used by the JIT tracer
and the profiler) are stored per thread, so that e.g. an inference server
thread running under ``no_grad`` never interferes with a training thread.
"""

from __future__ import annotations

import functools
import threading
from typing import Any, Callable, TypeVar

F = TypeVar("F", bound=Callable[..., Any])


class _State(threading.local):
    grad_enabled: bool = True
    observer: Any = None  # object with begin()/end() hooks, see Function.apply
    autocast: Any = None  # active ``amp.autocast`` policy (casts op inputs), see Function.apply
    attention_block: Any = None  # score elements per block of the fused attention, set by a tuned model


STATE = _State()


class _RNGHolder:
    """Holds the process-wide NumPy ``Generator`` (thread-safe; it has a lock)."""

    def __init__(self) -> None:
        import numpy as np

        self.generator = np.random.default_rng()
        self.seed = None

    def manual_seed(self, seed: int) -> None:
        import numpy as np

        self.seed = int(seed)
        self.generator = np.random.default_rng(self.seed)


RNG = _RNGHolder()


def is_grad_enabled() -> bool:
    """Return ``True`` if operations are currently recorded for autograd."""
    return STATE.grad_enabled


class _GradModeContext:
    """Base class for context managers / decorators that toggle grad mode."""

    _mode: bool = True

    def __init__(self) -> None:
        self._prev: list[bool] = []

    def __enter__(self) -> "_GradModeContext":
        self._prev.append(STATE.grad_enabled)
        STATE.grad_enabled = self._mode
        return self

    def __exit__(self, *exc: object) -> None:
        STATE.grad_enabled = self._prev.pop()

    def __call__(self, func: F) -> F:
        mode = self._mode

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            prev = STATE.grad_enabled
            STATE.grad_enabled = mode
            try:
                return func(*args, **kwargs)
            finally:
                STATE.grad_enabled = prev

        return wrapper  # type: ignore[return-value]


class no_grad(_GradModeContext):
    """Disable gradient recording (context manager or decorator).

    Example::

        with ax.no_grad():
            preds = model(x)
    """

    _mode = False


class enable_grad(_GradModeContext):
    """Enable gradient recording inside a ``no_grad`` region."""

    _mode = True


class set_grad_enabled(_GradModeContext):
    """Set gradient recording to ``mode`` (context manager or decorator)."""

    def __init__(self, mode: bool) -> None:
        super().__init__()
        self._mode = bool(mode)


# ``inference_mode`` is an alias kept for PyTorch familiarity.
inference_mode = no_grad
