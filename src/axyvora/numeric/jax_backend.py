"""``jax``: XLA-compiled arrays with automatic differentiation, ``vmap``, and multi-device execution.

JAX arrays run every operation through XLA on whatever JAX found: CPU, CUDA GPU or TPU. The module
adds what crosses library boundaries:

* **Conversion without surprises.** JAX disables 64-bit types by default; converting float64 data
  then silently rounds it to float32. :func:`~axyvora.numeric.to_backend` refuses instead: call
  :func:`enable_x64` first, or pass ``dtype=np.float32`` to round explicitly. On the CPU, NumPy and
  JAX exchange C-contiguous arrays through DLPack without copying when the memory is 64-byte aligned
  (XLA's requirement; NumPy aligns most, not all, allocations that way). JAX copies other arrays on
  import, so ``copy=False`` raises for them.
* **Transforms.** :func:`axyvora.numeric.grad`, ``value_and_grad``, ``jit`` and ``vmap`` use JAX's for
  JAX arrays; :func:`pmap` and :func:`shard` spread work over devices.
* **Random numbers** from ``jax.random.key(seed)`` (a new key per call; reuse a seed for the same numbers).

GPU and TPU execution needs a JAX build for them (``pip install "jax[cuda12]"`` on Linux; TPU VMs
ship one). Without accelerators JAX runs on the CPU; the multi-device functions are tested with
several virtual CPU devices (``XLA_FLAGS=--xla_force_host_platform_device_count=4``).
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Optional

import numpy as np

from ._base import Backend, ConversionError

__all__ = ["JaxBackend", "backend", "enable_x64", "x64_enabled", "pmap", "shard", "mesh", "device_count"]

_WIDE = {np.dtype(t) for t in (np.float64, np.int64, np.uint64, np.complex128)}


class JaxBackend(Backend):
    name = "jax"
    family = "jax"
    kind = "array"
    requires = ("jax", "jax.numpy")
    extra = "ml"
    ops = frozenset({"matmul", "evaluate", "reduce", "fft", "random"})
    summary = "XLA on CPU, GPU or TPU; autodiff, jit, vmap, pmap/sharding"

    def __init__(self) -> None:
        super().__init__()
        self._jitted: dict = {}
        self._jit_lock = threading.Lock()

    def _jax(self) -> Any:
        return self.load()["jax"]

    def _jnp(self) -> Any:
        return self.load()["jax.numpy"]

    def check(self, op: str, args: tuple, kwargs: dict, auto: bool) -> Optional[str]:
        if op not in self.ops:
            return f"jax does not implement {op} here (move_* windows run on NumPy-family arrays)"
        if op == "evaluate" and args[2] is not None:
            return "JAX arrays are immutable: evaluate(out=...) is not available"
        return None

    def matmul(self, a: Any, b: Any) -> Any:
        return self._jnp().matmul(a, b)

    def evaluate(self, expr: Any, env: dict, out: Any, max_memory: Optional[int]) -> Any:
        names = tuple(env)
        key = (expr.text, names)
        fn = self._jitted.get(key)
        if fn is None:
            jnp = self._jnp()
            with self._jit_lock:
                fn = self._jitted.get(key)
                if fn is None:
                    fn = self._jitted[key] = self._jax().jit(
                        lambda *values: expr.interpret(jnp, dict(zip(names, values))))
        return fn(*env.values())

    def reduce(self, x: Any, op: str, axis: Any, ddof: int) -> Any:
        fn = getattr(self._jnp(), op)
        return fn(x, axis=axis, ddof=ddof) if op in ("std", "var", "nanstd", "nanvar") else fn(x, axis=axis)

    def fft(self, x: Any, kind: str, n: Optional[int], axis: int, norm: Optional[str]) -> Any:
        return getattr(self._jnp().fft, kind)(x, n=n, axis=axis, norm=norm)

    def random(self, dist: str, shape: tuple, seed: Any, dtype: Any, a: float, b: float) -> Any:
        jax = self._jax()
        if dtype is not None and np.dtype(dtype) in _WIDE and not x64_enabled():
            raise ConversionError(f"JAX's 64-bit mode is off, so it cannot make {np.dtype(dtype)} numbers; call "
                                  "axyvora.numeric.jax_backend.enable_x64() or use dtype=np.float32")
        if seed is None:
            seed = int(np.random.SeedSequence().generate_state(1)[0])
        key = seed if not isinstance(seed, (int, np.integer)) else _key(jax, int(seed))
        dtype = dtype or self._jnp().zeros(()).dtype
        if dist == "normal":
            out = jax.random.normal(key, shape, dtype=dtype)
            return out * b + a if (a, b) != (0, 1) else out
        return jax.random.uniform(key, shape, dtype=dtype, minval=a, maxval=b)

    # -- arrays ---------------------------------------------------------------------------------------- #
    def namespace(self) -> Any:
        return self._jnp()

    def on_cpu(self, x: Any) -> bool:
        try:
            return all(d.platform == "cpu" for d in x.devices())
        except AttributeError:  # tracers have no devices
            return False

    def _device(self, device: Any) -> Any:
        if device is None or not isinstance(device, str):
            return device
        platform, _, index = device.partition(":")
        platform = {"cuda": "gpu"}.get(platform, platform)
        devices = self._jax().devices(platform)
        return devices[int(index or 0)]

    def from_numpy(self, x: np.ndarray, *, device: Any, dtype: Any, copy: Optional[bool], chunks: Any) -> Any:
        jax = self._jax()
        if dtype is None and x.dtype in _WIDE and not x64_enabled():
            raise ConversionError(
                f"JAX's 64-bit mode is off: converting {x.dtype} would round it to 32 bits. Call "
                "axyvora.numeric.jax_backend.enable_x64() first, or convert explicitly with dtype=np.float32")
        if dtype is not None and np.dtype(dtype) in _WIDE and not x64_enabled():
            raise ConversionError(f"JAX's 64-bit mode is off: it has no {np.dtype(dtype)} arrays")
        if dtype is not None and x.dtype != np.dtype(dtype):
            if copy is False:
                raise ConversionError(f"casting {x.dtype} to {np.dtype(dtype)} needs a copy")
            x, copy = x.astype(dtype), None
        elif copy:
            x = x.copy()
        dev = self._device(device)
        if dev is not None and dev.platform != "cpu":
            if copy is False:
                raise ConversionError(f"host to {dev.platform} always copies")
            return jax.device_put(x, dev)
        if x.flags.c_contiguous:
            try:
                out = _from_dlpack(jax, x)
            except Exception:  # noqa: BLE001 - unsupported dtype or layout: copy below
                out = None
            if out is not None:
                if copy is False and x.size and _pointer(out) != x.ctypes.data:
                    # XLA shares only 64-byte-aligned memory; it copies anything else on import
                    raise ConversionError("JAX copies this array on import: XLA shares host memory only when "
                                          "it is 64-byte aligned")
                return out
        if copy is False:
            raise ConversionError("this array cannot be shared with JAX (not C-contiguous)")
        return self._jnp().asarray(np.ascontiguousarray(x))

    def to_numpy(self, x: Any, copy: Optional[bool]) -> np.ndarray:
        if self.on_cpu(x):
            out = np.asarray(x)
            return out.copy() if copy else out
        if copy is False:
            raise ConversionError("device to host always copies")
        return np.asarray(self._jax().device_get(x))

    def convert(self, x: Any, *, device: Any, dtype: Any, copy: Optional[bool], chunks: Any) -> Any:
        jax, jnp = self._jax(), self._jnp()
        dev = self._device(device)
        if dev is not None and dev not in x.devices():
            if copy is False:
                raise ConversionError("moving between devices copies")
            x, copy = jax.device_put(x, dev), None
        if dtype is not None and x.dtype != np.dtype(dtype):
            if copy is False:
                raise ConversionError(f"casting {x.dtype} to {np.dtype(dtype)} needs a copy")
            return x.astype(dtype)
        return jnp.array(x, copy=True) if copy else x

    def from_dlpack(self, x: Any, *, device: Any, dtype: Any, copy: Optional[bool]) -> Any:  # pragma: no cover
        out = _from_dlpack(self._jax(), x)
        return self.convert(out, device=device, dtype=dtype, copy=copy, chunks=None)

    def devices(self) -> list:
        return [{"backend": "jax", "type": d.platform, "id": int(d.id), "name": str(getattr(d, "device_kind", ""))}
                for d in self._jax().devices()]


def _key(jax: Any, seed: int) -> Any:
    return jax.random.key(seed) if hasattr(jax.random, "key") else jax.random.PRNGKey(seed)


def _pointer(x: Any) -> Optional[int]:
    try:
        return int(x.unsafe_buffer_pointer())
    except Exception:  # noqa: BLE001 - sharded or deleted arrays have no single buffer
        return None


def _from_dlpack(jax: Any, x: Any) -> Any:
    try:
        return jax.dlpack.from_dlpack(x)
    except TypeError:  # JAX versions that take a capsule only
        return jax.dlpack.from_dlpack(x.__dlpack__())


def enable_x64(enabled: bool = True) -> None:
    """Turn JAX's 64-bit types on (float64, int64) or off, for the whole process. Equivalent to setting
    ``JAX_ENABLE_X64=1`` before importing JAX; arrays created before keep their types."""
    backend._jax().config.update("jax_enable_x64", bool(enabled))


def x64_enabled() -> bool:
    """Whether JAX creates 64-bit arrays."""
    return bool(backend._jax().config.read("jax_enable_x64"))


def device_count(platform: Optional[str] = None) -> int:
    """Devices JAX sees (optionally of one platform: ``"cpu"``, ``"gpu"``, ``"tpu"``)."""
    jax = backend._jax()
    try:
        return len(jax.devices(platform)) if platform else jax.device_count()
    except RuntimeError:  # no device of that platform
        return 0


def pmap(fun: Callable, axis_name: Optional[str] = None, **options: Any) -> Callable:
    """``jax.pmap``: run ``fun`` on every device, one slice of the leading axis each (that axis must
    have the device count's length). For new code :func:`shard` with ``jax.jit`` is JAX's
    recommended route; ``pmap`` remains for SPMD code written with collectives (``axis_name``)."""
    return backend._jax().pmap(fun, axis_name=axis_name, **options)


def mesh(devices: Optional[list] = None, axis: str = "data") -> Any:
    """A one-dimensional ``jax.sharding.Mesh`` over ``devices`` (default: all), named ``axis``."""
    jax = backend._jax()
    from jax.sharding import Mesh

    return Mesh(np.array(devices or jax.devices()), (axis,))


def shard(x: Any, axis: int = 0, devices: Optional[list] = None) -> Any:
    """Split ``x`` along ``axis`` over ``devices`` (default: all JAX devices), returning a sharded JAX
    array. ``jax.jit`` functions applied to it then run on every device in parallel (GSPMD), and the
    result is sharded too. ``x.shape[axis]`` must be divisible by the device count."""
    jax = backend._jax()
    from jax.sharding import NamedSharding, PartitionSpec

    m = mesh(devices)
    ndim = len(np.shape(x))
    axis = axis % ndim
    if np.shape(x)[axis] % m.size:
        raise ValueError(f"axis {axis} has length {np.shape(x)[axis]}, not divisible by {m.size} devices")
    spec = PartitionSpec(*([None] * axis + ["data"]))
    return jax.device_put(x, NamedSharding(m, spec))


backend = JaxBackend()
