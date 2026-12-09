"""``cupy``: NumPy-compatible arrays on NVIDIA GPUs (CUDA).

CuPy arrays run every operation on the GPU: ``matmul`` through cuBLAS, FFTs through cuFFT,
element-wise expressions and reductions as CUDA kernels. Data moves only when you ask:
:func:`~axyvora.numeric.to_backend` (``x`` to ``"cupy"``, optionally ``device="cuda:1"``) copies to the
GPU and :func:`~axyvora.numeric.to_numpy` copies back. CuPy and JAX arrays on the same GPU convert
through DLPack without a copy.

Install: ``pip install "axyvora-ml[gpu]"`` (CuPy for CUDA 12) on Linux or Windows with an NVIDIA
driver for CUDA 12; there are no CuPy wheels for macOS. Without a CUDA device the backend reports
itself unavailable, and :func:`~axyvora.numeric.best_backend` returns ``"numpy"``, so code written
around it runs on the CPU unchanged. Memory controls (pool limit, freeing cached blocks, usage) are
in :mod:`axyvora.gpu`, re-exported here.

The GPU code paths are written against CuPy's documented API and tested by
``tests/test_numeric_gpu.py`` on a CUDA machine (the self-hosted GPU workflow); the hosted CI and
the development machine of this release have no NVIDIA GPU.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._base import Backend, BackendUnavailable, ConversionError

__all__ = ["CupyBackend", "backend", "memory_summary", "set_memory_limit", "free_memory", "device_index"]


def device_index(device: Any) -> Optional[int]:
    """``"cuda:1"`` -> 1, ``"cuda"`` -> 0, ``2`` -> 2, ``None`` -> ``None`` (the current device)."""
    if device is None:
        return None
    if isinstance(device, (int, np.integer)):
        return int(device)
    text = str(device).lower()
    if text in ("cuda", "gpu"):
        return 0
    if text.startswith(("cuda:", "gpu:")):
        return int(text.split(":", 1)[1])
    raise ValueError(f"not a CUDA device: {device!r} (use 'cuda', 'cuda:N' or an index)")


class CupyBackend(Backend):
    name = "cupy"
    family = "cupy"
    kind = "array"
    requires = ("cupy",)
    extra = "gpu"
    ops = frozenset({"matmul", "evaluate", "reduce", "fft", "random"})
    summary = "NVIDIA GPUs through CUDA (cuBLAS, cuFFT, CUDA kernels)"

    def _setup(self, mods: dict) -> None:  # pragma: no cover - needs CuPy
        cp = mods["cupy"]
        try:
            count = cp.cuda.runtime.getDeviceCount()
        except Exception as e:  # noqa: BLE001 - no driver, no device
            raise BackendUnavailable(f"CuPy is installed but CUDA is not usable ({type(e).__name__}: {e})") from e
        if count < 1:
            raise BackendUnavailable("CuPy is installed but there is no CUDA device")

    def check(self, op: str, args: tuple, kwargs: dict, auto: bool) -> Optional[str]:
        if op not in self.ops:
            return f"cupy does not implement {op} here (move_* windows run on NumPy-family arrays)"
        return None

    # -- operations (pragma: GPU only) --------------------------------------------------------------- #
    def _cp(self) -> Any:
        return self.load()["cupy"]

    def matmul(self, a: Any, b: Any) -> Any:  # pragma: no cover
        return self._cp().matmul(a, b)

    def evaluate(self, expr: Any, env: dict, out: Any, max_memory: Optional[int]) -> Any:  # pragma: no cover
        cp = self._cp()
        result = expr.interpret(cp, env)
        if out is None:
            return result
        out[...] = result
        return out

    def reduce(self, x: Any, op: str, axis: Any, ddof: int) -> Any:  # pragma: no cover
        fn = getattr(self._cp(), op)
        return fn(x, axis=axis, ddof=ddof) if op in ("std", "var", "nanstd", "nanvar") else fn(x, axis=axis)

    def fft(self, x: Any, kind: str, n: Optional[int], axis: int, norm: Optional[str]) -> Any:  # pragma: no cover
        return getattr(self._cp().fft, kind)(x, n=n, axis=axis, norm=norm)

    def random(self, dist: str, shape: tuple, seed: Any, dtype: Any, a: float, b: float) -> Any:  # pragma: no cover
        cp = self._cp()
        rng = cp.random.default_rng(seed)
        dtype = np.dtype(dtype or np.float64)
        if dist == "normal":
            out = rng.standard_normal(shape, dtype=dtype)
            return out * dtype.type(b) + dtype.type(a) if (a, b) != (0, 1) else out
        out = rng.random(shape, dtype=dtype)
        return out * dtype.type(b - a) + dtype.type(a) if (a, b) != (0, 1) else out

    # -- arrays ---------------------------------------------------------------------------------------- #
    def namespace(self) -> Any:
        return self._cp()

    def from_numpy(self, x: np.ndarray, *, device: Any, dtype: Any, copy: Optional[bool],
                   chunks: Any) -> Any:  # pragma: no cover
        if copy is False:
            raise ConversionError("host to GPU always copies; pass copy=None or copy=True")
        cp = self._cp()
        index = device_index(device)
        if index is None:
            return cp.asarray(x, dtype=dtype)
        with cp.cuda.Device(index):
            return cp.asarray(x, dtype=dtype)

    def to_numpy(self, x: Any, copy: Optional[bool]) -> np.ndarray:  # pragma: no cover
        if copy is False:
            raise ConversionError("GPU to host always copies; pass copy=None or copy=True")
        return self._cp().asnumpy(x)

    def convert(self, x: Any, *, device: Any, dtype: Any, copy: Optional[bool], chunks: Any) -> Any:  # pragma: no cover
        cp = self._cp()
        index = device_index(device)
        if index is not None and index != x.device.id:
            if copy is False:
                raise ConversionError("moving between GPUs copies")
            with cp.cuda.Device(index):
                x = cp.asarray(x)
            copy = None
        if dtype is not None and x.dtype != np.dtype(dtype):
            if copy is False:
                raise ConversionError(f"casting {x.dtype} to {np.dtype(dtype)} needs a copy")
            return x.astype(dtype)
        return x.copy() if copy else x

    def from_dlpack(self, x: Any, *, device: Any, dtype: Any, copy: Optional[bool]) -> Any:  # pragma: no cover
        out = self._cp().from_dlpack(x)
        return self.convert(out, device=device, dtype=dtype, copy=copy, chunks=None)

    def devices(self) -> list:  # pragma: no cover
        cp = self._cp()
        found = []
        for i in range(cp.cuda.runtime.getDeviceCount()):
            props = cp.cuda.runtime.getDeviceProperties(i)
            with cp.cuda.Device(i):
                free, total = cp.cuda.runtime.memGetInfo()
            name = props["name"]
            found.append({"backend": "cupy", "type": "cuda", "id": i,
                          "name": name.decode() if isinstance(name, bytes) else str(name),
                          "free": int(free), "total": int(total)})
        return found


def memory_summary() -> str:
    """CuPy's memory pool usage (``axyvora.gpu.memory_summary``)."""
    from .. import gpu

    return gpu.memory_summary()


def set_memory_limit(nbytes: Optional[int] = None, fraction: Optional[float] = None) -> None:
    """Cap CuPy's memory pool (``axyvora.gpu.set_memory_limit``)."""
    from .. import gpu

    gpu.set_memory_limit(nbytes=nbytes, fraction=fraction)


def free_memory() -> None:
    """Return CuPy's cached, unused GPU blocks to the driver (``axyvora.gpu.empty_cache``)."""
    from .. import gpu

    gpu.empty_cache()


backend = CupyBackend()
