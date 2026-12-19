"""The driver shared by the compiled NumPy-family backends (Numba, Cython, Pythran).

A subclass provides :meth:`KernelBackend.kernels`: an object with the functions of ``_kernels.py``
compiled by its compiler. This class lays the data out as rows, decides how many chunks to cut each
row into (backends that run in parallel), and combines the per-chunk partial results with NumPy.
Built extension modules are cached in ``$AXYVORA_CACHE_DIR/numeric`` (default ``~/.cache/axyvora``).
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Iterator, Optional

import numpy as np

from ._base import (
    REDUCTIONS,
    Backend,
    BackendUnavailable,
    as_rows,
    chunks_per_row,
    combine_moments,
    float_dtype,
    from_rows,
    threads,
)

__all__ = ["KernelBackend", "cache_dir", "build_in_subprocess", "load_extension"]

_HERE = os.path.dirname(os.path.abspath(__file__))
#: chunks shorter than this are not worth a task of their own
MIN_CHUNK = 2**14


def cache_dir(*parts: str) -> str:
    """``$AXYVORA_CACHE_DIR/numeric/<parts>`` (default root ``~/.cache/axyvora``), created if needed."""
    root = os.path.abspath(os.environ.get("AXYVORA_CACHE_DIR") or os.path.join(os.path.expanduser("~"), ".cache",
                                                                                "axyvora"))
    path = os.path.join(root, "numeric", *parts)
    os.makedirs(path, exist_ok=True)
    return path


def source_key(*texts: str) -> str:
    """A key for a build: the sources plus everything the binary depends on."""
    h = hashlib.sha256()
    for t in (*texts, sys.version, platform.platform(), np.__version__):
        h.update(t.encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


def build_in_subprocess(script: str, args: list, what: str, timeout: float = 600) -> None:
    """Run a build script in a fresh interpreter, raising :class:`BackendUnavailable` with the end of
    its output when it fails (no compiler, compile error).

    It runs in an empty directory: setuptools reads a ``pyproject.toml`` in the working directory, so
    a project's own configuration (or an older setuptools that cannot parse it) would break the build,
    and ``-c`` would put that directory on ``sys.path``. Paths in ``args`` must be absolute."""
    with tempfile.TemporaryDirectory(prefix="axyvora-build-") as cwd:
        proc = subprocess.run([sys.executable, "-c", script, *args], capture_output=True, text=True,
                              timeout=timeout, cwd=cwd)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-15:])
        raise BackendUnavailable(f"building the {what} failed (a C/C++ compiler is required):\n{tail}")


def load_extension(name: str, path: str) -> Any:
    """Import the extension module ``name`` from ``path`` without touching ``sys.path``."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise BackendUnavailable(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def built_file(directory: str, name: str) -> Optional[str]:
    """The extension ``name`` built in ``directory``, if there is one."""
    from importlib.machinery import EXTENSION_SUFFIXES

    for suffix in EXTENSION_SUFFIXES:
        path = os.path.join(directory, name + suffix)
        if os.path.exists(path):
            return path
    return None


def atomic_directory(final: str) -> str:
    """A fresh temporary directory next to ``final``; rename it there with :func:`publish`."""
    os.makedirs(os.path.dirname(final), exist_ok=True)
    return tempfile.mkdtemp(prefix=".build-", dir=os.path.dirname(final))


def publish(tmp: str, final: str) -> None:
    """Move a finished build into place; when another process got there first, keep theirs."""
    try:
        os.replace(tmp, final)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)


@contextlib.contextmanager
def building(final: str) -> Iterator[str]:
    """A fresh build directory next to ``final``: published there when the block succeeds, and removed
    when it raises, so a failed build (no compiler, a compile error) leaves nothing in the cache."""
    tmp = atomic_directory(final)
    try:
        yield tmp
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    publish(tmp, final)


class KernelBackend(Backend):
    """Reductions and moving windows through compiled loop kernels."""

    family = "numpy"
    compiles = True
    ops = frozenset({"reduce", "moving"})
    #: cut rows into chunks that run on several threads
    parallel = False

    def kernels(self) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError

    def check(self, op: str, args: tuple, kwargs: dict, auto: bool) -> Optional[str]:
        if op not in self.ops:
            return f"{self.name} does not implement {op}"
        if op == "evaluate":
            return None
        x = args[0]
        if not isinstance(x, np.ndarray):
            return f"{self.name} kernels work on NumPy arrays"
        if float_dtype(x.dtype) is None:
            return f"the {self.name} kernels handle float32 and float64, not {x.dtype}"
        if op == "reduce":
            if args[1] not in REDUCTIONS:
                return f"{self.name} has no {args[1]}"
            if isinstance(args[2], tuple):
                return f"{self.name} reduces over one axis or all of them"
            if x.size == 0:
                return "empty input: NumPy's behaviour applies"
        return None

    def _chunks(self, rows: int, n: int, min_chunk: int) -> int:
        return chunks_per_row(rows, n, min_chunk, self.nthreads()) if self.parallel else 1

    def nthreads(self) -> int:
        return threads()

    def reduce(self, x: np.ndarray, op: str, axis: Optional[int], ddof: int) -> Any:
        k = self.kernels()
        if axis is None:
            rows, shape = as_rows(x.reshape(-1), 0)
            out_shape: tuple = ()
        else:
            rows, shape = as_rows(x, axis)
            out_shape = shape[:-1]
        nrows, n = rows.shape
        nchunk = self._chunks(nrows, n, MIN_CHUNK)
        skip = op.startswith("nan")
        base = op[3:] if skip else op
        a = np.zeros((nrows, nchunk))
        b = np.zeros((nrows, nchunk))
        with np.errstate(invalid="ignore", divide="ignore"):
            if base in ("sum", "mean"):
                k.sum_partials(rows, nchunk, skip, a, b)
                total, count = a.sum(axis=1), b.sum(axis=1)
                result = total if base == "sum" else total / (count if skip else n)
            elif base in ("std", "var"):
                c = np.zeros((nrows, nchunk))
                k.moment_partials(rows, nchunk, skip, a, b, c)
                count, _, m2 = combine_moments(a, b, c)
                var = np.where(count > ddof, m2 / (count - ddof), np.nan)
                result = np.sqrt(var) if base == "std" else var
            else:
                k.minmax_partials(rows, nchunk, skip, base == "max", a, b)
                # empty chunks are neutral; a NaN chunk (only without skipping) propagates
                values = np.where(b > 0, a, -np.inf if base == "max" else np.inf)
                result = (values.max if base == "max" else values.min)(axis=1)
                if skip:
                    result = np.where(b.sum(axis=1) > 0, result, np.nan)
        result = result.astype(x.dtype, copy=False).reshape(out_shape)
        return x.dtype.type(result[()]) if result.ndim == 0 else result

    def moving(self, x: np.ndarray, window: int, op: str, axis: int, min_count: int, ddof: int) -> Any:
        k = self.kernels()
        rows, shape = as_rows(x, axis)
        nrows, n = rows.shape
        out = np.empty((nrows, n), dtype=x.dtype)
        nchunk = self._chunks(nrows, n, max(8 * window, MIN_CHUNK))
        if op in ("sum", "mean"):
            k.move_sum(rows, window, min_count, nchunk, out, op == "mean")
        elif op in ("std", "var"):
            k.move_var(rows, window, min_count, ddof, nchunk, out, op == "std")
        else:
            k.move_minmax(rows, window, min_count, nchunk, out, op == "max")
        return from_rows(out, shape, axis)
