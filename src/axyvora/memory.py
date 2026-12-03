"""Caching memory allocator for host (NumPy) and device (CuPy) arrays.

Large NumPy allocations come straight from the OS (``mmap``): every new buffer starts with
page faults on first touch, and freeing it returns the pages. Workloads that repeatedly
allocate same-sized buffers — batch assembly in data loaders, KV-cache blocks, activations of
a serving loop — pay that cost every time. A caching allocator keeps released buffers in
size-class bins and hands them out again (the design of PyTorch's CUDA caching allocator)::

    pool = ax.memory.CachingAllocator()
    buf = pool.empty((256, 1024), np.float32)      # a pooled buffer
    ...
    pool.release(buf)                              # back to its size class, not to the OS
    with pool.scope():                             # everything allocated inside is released on exit
        a = pool.empty((64, 64)); b = pool.zeros(1000)
    pool.stats()                                   # allocated / reserved / peak bytes, hit rate

Sizes are rounded up to size classes (multiples of 512 bytes below 1 MiB, then powers of two
split in four), so similar requests share buffers; at most ``max_cached_bytes`` stay idle
(least recently released are dropped first). ``device="cuda"`` allocates CuPy arrays (CuPy's own
pool still backs them; this layer adds the same statistics and scoping).

Pooled buffers are not zeroed by :meth:`empty`; use :meth:`zeros`. Releasing a buffer while a
view of it is still in use is a bug in the caller (as with any allocator).
"""

from __future__ import annotations

import contextlib
import threading
from collections import OrderedDict
from typing import Any, Iterator, Optional, Sequence, Union

import numpy as np

__all__ = ["CachingAllocator", "size_class", "default_allocator"]

_KIB, _MIB = 1024, 1024 * 1024


def size_class(nbytes: int) -> int:
    """Rounded allocation size for ``nbytes``."""
    nbytes = max(int(nbytes), 1)
    if nbytes <= _MIB:
        return -(-nbytes // 512) * 512
    p = 1 << (nbytes - 1).bit_length()  # next power of two
    step = p // 8  # four classes between p/2 and p
    return -(-nbytes // step) * step


class CachingAllocator:
    """Size-class caching allocator (see module docstring)."""

    def __init__(self, device: str = "cpu", max_cached_bytes: Optional[int] = 1 << 30) -> None:
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be 'cpu' or 'cuda'")
        self.device = device
        self.max_cached_bytes = max_cached_bytes
        self._bins: dict[int, list] = {}
        self._lru: "OrderedDict[int, int]" = OrderedDict()  # id(raw) -> size class (idle buffers, LRU order)
        self._raw_by_id: dict[int, Any] = {}
        self._live: dict[int, tuple[Any, int]] = {}  # id(view) -> (raw buffer, size class)
        self._lock = threading.Lock()
        self._scopes: list[list] = []
        self.allocated = self.cached = self.peak = 0
        self.hits = self.misses = 0

    def _xp(self) -> Any:
        if self.device == "cpu":
            return np
        import cupy  # type: ignore

        return cupy

    # -- allocation ----------------------------------------------------------------------- #
    def empty(self, shape: Union[int, Sequence[int]], dtype: Any = np.float32) -> Any:
        dtype = np.dtype(dtype)
        shape = (int(shape),) if isinstance(shape, (int, np.integer)) else tuple(int(s) for s in shape)
        n = int(np.prod(shape, dtype=np.int64)) if shape else 1
        cls = size_class(n * dtype.itemsize)
        with self._lock:
            stack = self._bins.get(cls)
            if stack:
                raw = stack.pop()
                self._lru.pop(id(raw), None)
                self.cached -= cls
                self.hits += 1
            else:
                raw = self._xp().empty(cls, dtype=np.uint8)
                self._raw_by_id[id(raw)] = raw
                self.misses += 1
            view = raw[: n * dtype.itemsize].view(dtype).reshape(shape)
            self._live[id(view)] = (raw, cls)
            self.allocated += cls
            self.peak = max(self.peak, self.allocated)
            if self._scopes:
                self._scopes[-1].append(view)
        return view

    def zeros(self, shape: Union[int, Sequence[int]], dtype: Any = np.float32) -> Any:
        out = self.empty(shape, dtype)
        out[...] = 0
        return out

    def release(self, array: Any) -> None:
        """Return ``array`` (a buffer from :meth:`empty` / :meth:`zeros`) to the pool."""
        with self._lock:
            entry = self._live.pop(id(array), None)
            if entry is None:
                raise ValueError("array was not allocated by this allocator (or was already released)")
            raw, cls = entry
            self.allocated -= cls
            self._bins.setdefault(cls, []).append(raw)
            self._lru[id(raw)] = cls
            self.cached += cls
            self._trim()

    def _trim(self) -> None:
        while self.max_cached_bytes is not None and self.cached > self.max_cached_bytes and self._lru:
            rid, cls = self._lru.popitem(last=False)
            stack = self._bins[cls]
            for i, r in enumerate(stack):
                if id(r) == rid:
                    stack.pop(i)
                    break
            self._raw_by_id.pop(rid, None)
            self.cached -= cls

    def empty_cache(self) -> None:
        """Drop every idle buffer (return the memory to the OS / CuPy pool)."""
        with self._lock:
            self._bins.clear()
            for rid in list(self._lru):
                self._raw_by_id.pop(rid, None)
            self._lru.clear()
            self.cached = 0

    @contextlib.contextmanager
    def scope(self) -> Iterator["CachingAllocator"]:
        """Release every buffer allocated inside the block when it ends."""
        self._scopes.append([])
        try:
            yield self
        finally:
            for v in self._scopes.pop():
                if id(v) in self._live:
                    self.release(v)

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {"device": self.device, "allocated_bytes": self.allocated, "cached_bytes": self.cached,
                "reserved_bytes": self.allocated + self.cached, "peak_allocated_bytes": self.peak,
                "hits": self.hits, "misses": self.misses, "hit_rate": self.hits / total if total else 0.0,
                "live_buffers": len(self._live)}

    def __repr__(self) -> str:
        s = self.stats()
        return (f"CachingAllocator({self.device}, allocated={s['allocated_bytes'] / _MIB:.1f} MiB, "
                f"cached={s['cached_bytes'] / _MIB:.1f} MiB, hit_rate={s['hit_rate']:.2f})")


_DEFAULT: Optional[CachingAllocator] = None


def default_allocator() -> CachingAllocator:
    """The process-wide host allocator."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = CachingAllocator()
    return _DEFAULT
