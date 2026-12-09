"""``dask``: lazy, chunked arrays for data larger than memory, on all cores or a cluster.

Operations on Dask arrays build a task graph and return Dask arrays; nothing runs until you call
``.compute()`` or :func:`~axyvora.numeric.to_numpy`. Each chunk is a NumPy array (or a CuPy array:
``to_backend(cupy_array, "dask")`` keeps the chunks on the GPU), so peak memory is a few chunks per
worker rather than the whole array.

* ``to_backend(x, "dask")`` does not copy ``x``: the graph reads it chunk by chunk, so a
  memory-mapped file (``np.load(path, mmap_mode="r")``) larger than RAM is read one chunk per task.
  (``dask.array.from_array`` itself copies its input when it builds the graph, reading a whole
  memmap into memory.) Writes to ``x`` before the graph runs are seen by it: pass ``copy=True``
  when ``x`` will change.

* Moving windows run the NumPy-family kernels (Bottleneck when installed) on each chunk, with
  ``window - 1`` values of overlap from the neighbouring chunk (``map_overlap``), so results equal
  the in-memory computation.
* FFTs need the transformed axis in one chunk; it is rechunked (lazily) when it is not.
* :func:`local_cluster` starts a ``distributed`` cluster on this machine and :func:`connect` joins an
  existing one; while a client is active, every compute uses it.

Install: ``pip install "axyvora-ml[distributed]"`` (Dask, distributed, xarray).
"""

from __future__ import annotations

import functools
from typing import Any, Optional

import numpy as np

from ._base import Backend, ConversionError, threads

__all__ = ["DaskBackend", "backend", "local_cluster", "connect", "active_client"]


def _move_block(block: np.ndarray, window: int, op: str, axis: int, min_count: int, ddof: int) -> np.ndarray:
    from . import _ops

    fn = getattr(_ops, f"move_{op}")
    kwargs = {"ddof": ddof} if op in ("std", "var") else {}
    return fn(block, window, axis=axis, min_count=min_count, **kwargs)


class _Source:
    """A NumPy array or memmap that Dask reads one chunk at a time.

    ``dask.array.from_array`` copies any input with a ``copy`` method when it builds the graph
    (Dask 2026.11: a 61 MiB memmap was read into 61 MiB of RAM before anything ran). This wrapper
    has none, so the graph keeps a reference and each task reads its own chunk: a view of an
    in-memory array, a read from a memory-mapped file.
    """

    __slots__ = ("_x", "shape", "dtype", "ndim")

    def __init__(self, x: np.ndarray) -> None:
        self._x, self.shape, self.dtype, self.ndim = x, x.shape, x.dtype, x.ndim

    def __getitem__(self, key: Any) -> np.ndarray:
        return np.asarray(self._x[key])


class DaskBackend(Backend):
    name = "dask"
    family = "dask"
    kind = "array"
    requires = ("dask", "dask.array")
    extra = "distributed"
    ops = frozenset({"matmul", "evaluate", "reduce", "moving", "fft", "random"})
    summary = "lazy chunked arrays: larger than memory, parallel, distributed"

    def _da(self) -> Any:
        return self.load()["dask.array"]

    def check(self, op: str, args: tuple, kwargs: dict, auto: bool) -> Optional[str]:
        if op == "evaluate" and args[2] is not None:
            return "Dask arrays are lazy: evaluate(out=...) is not available (compute, then copy)"
        return None

    def matmul(self, a: Any, b: Any) -> Any:
        return self._da().matmul(a, b)

    def evaluate(self, expr: Any, env: dict, out: Any, max_memory: Optional[int]) -> Any:
        return expr.interpret(self._da(), env)

    def reduce(self, x: Any, op: str, axis: Any, ddof: int) -> Any:
        fn = getattr(self._da(), op)
        return fn(x, axis=axis, ddof=ddof) if op in ("std", "var", "nanstd", "nanvar") else fn(x, axis=axis)

    def moving(self, x: Any, window: int, op: str, axis: int, min_count: int, ddof: int) -> Any:
        da = self._da()
        if x.dtype.kind != "f":
            x = x.astype(np.float64)
        out_dtype = np.float32 if x.dtype == np.float32 else np.float64
        depth = window - 1
        block = functools.partial(_move_block, window=window, op=op, axis=axis, min_count=min_count, ddof=ddof)
        if depth == 0:
            return x.map_blocks(block, dtype=out_dtype)
        if min(x.chunks[axis]) < depth:
            x = x.rechunk({axis: max(depth, max(x.chunks[axis]))})
        return da.map_overlap(block, x, depth={axis: depth}, boundary={axis: np.nan}, trim=True, dtype=out_dtype)

    def fft(self, x: Any, kind: str, n: Optional[int], axis: int, norm: Optional[str]) -> Any:
        if len(x.chunks[axis]) > 1:
            x = x.rechunk({axis: -1})
        fn = getattr(self._da().fft, kind)
        return fn(x, n=n, axis=axis, norm=norm) if norm is not None else fn(x, n=n, axis=axis)

    def random(self, dist: str, shape: tuple, seed: Any, dtype: Any, a: float, b: float) -> Any:
        da = self._da()
        rng = da.random.default_rng(seed)
        dtype = np.dtype(dtype or np.float64)
        if dist == "normal":
            out = rng.standard_normal(shape, dtype=dtype)
            return out * dtype.type(b) + dtype.type(a) if (a, b) != (0, 1) else out
        out = rng.random(shape, dtype=dtype)
        return out * dtype.type(b - a) + dtype.type(a) if (a, b) != (0, 1) else out

    # -- arrays ---------------------------------------------------------------------------------------- #
    def namespace(self) -> Any:
        return self._da()

    def from_numpy(self, x: Any, *, device: Any, dtype: Any, copy: Optional[bool], chunks: Any) -> Any:
        if dtype is not None and x.dtype != np.dtype(dtype):
            if copy is False:
                raise ConversionError(f"casting {x.dtype} to {np.dtype(dtype)} needs a copy")
            x, copy = x.astype(dtype), None
        if copy:
            x = x.copy()
        # name=False: a unique graph name without hashing the data
        return self._da().from_array(_Source(x), chunks=chunks, name=False,
                                     meta=np.empty((0,) * x.ndim, dtype=x.dtype))

    def from_device_array(self, x: Any, chunks: Any = "auto") -> Any:
        """A Dask array whose chunks stay CuPy arrays on the GPU."""
        return self._da().from_array(x, chunks=chunks, asarray=False)

    def to_numpy(self, x: Any, copy: Optional[bool]) -> np.ndarray:
        if copy is False:
            raise ConversionError("a Dask array is computed into new memory: pass copy=None or copy=True")
        result = x.compute()
        if type(result).__module__.partition(".")[0] == "cupy":  # pragma: no cover - GPU chunks
            return result.get()
        return np.asarray(result)

    def convert(self, x: Any, *, device: Any, dtype: Any, copy: Optional[bool], chunks: Any) -> Any:
        if dtype is not None and x.dtype != np.dtype(dtype):
            x = x.astype(dtype)
        if chunks is not None and chunks != "auto":
            x = x.rechunk(chunks)
        return x.copy() if copy else x

    def devices(self) -> list:
        client = active_client()
        if client is None:
            return [{"backend": "dask", "type": "cpu", "id": 0, "name": "local threads", "threads": threads()}]
        info = client.scheduler_info()
        return [{"backend": "dask", "type": "worker", "id": i, "name": address, "threads": w.get("nthreads"),
                 "memory_limit": w.get("memory_limit")}
                for i, (address, w) in enumerate(sorted(info.get("workers", {}).items()))]


def active_client() -> Any:
    """The ``distributed.Client`` computations currently go to, or ``None``."""
    try:
        from distributed import default_client
    except ImportError:
        return None
    try:
        return default_client()
    except ValueError:
        return None


def local_cluster(n_workers: Optional[int] = None, threads_per_worker: Optional[int] = None, *,
                  processes: bool = False, memory_limit: Any = "auto", dashboard: bool = False, **kwargs: Any) -> Any:
    """Start a ``distributed`` cluster on this machine and return its ``Client`` (use it as a context
    manager, or call ``.close()``). While it is open, Dask computations run on it.

    ``processes=False`` (default) runs workers as threads of this process: no pickling, best for
    NumPy code that releases the GIL. ``processes=True`` gives each worker its own process (pure
    Python work). ``memory_limit`` is per worker; workers spill to disk beyond it. With thread
    workers the limit is off unless given: every worker measures the memory of the whole process,
    so all of them spill at 70 % and pause at 80 % of one worker's share (Dask's defaults). Measured
    with 4 thread workers of 200 MiB each in a 179 MiB process: a 64 MiB pipeline took 22 s instead
    of 0.11 s. The "auto" share was 1 GiB per one-thread worker on an 8 GiB, 8-core machine, so the
    pauses start once the process passes about 800 MiB. The dashboard is off unless
    ``dashboard=True`` (it needs ``bokeh``).
    """
    from distributed import Client

    if memory_limit == "auto" and not processes:
        memory_limit = 0  # see above: thread workers share one process
    # a Client that starts its own LocalCluster also shuts it down when it is closed
    return Client(n_workers=n_workers, threads_per_worker=threads_per_worker, processes=processes,
                  memory_limit=memory_limit, dashboard_address=":0" if dashboard else None, **kwargs)


def connect(address: str, **kwargs: Any) -> Any:
    """Connect to a running Dask scheduler (``"tcp://host:8786"``) and return the ``Client``."""
    from distributed import Client

    return Client(address, **kwargs)


backend = DaskBackend()
