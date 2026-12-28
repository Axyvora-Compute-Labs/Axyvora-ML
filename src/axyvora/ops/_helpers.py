"""Small helpers shared by primitive implementations."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from .. import backend as _backend
from .. import dtypes as _dt
from .._state import STATE
from .._tensor import Tensor, _make, _to_array


def norm_axis(axis: Any, ndim: int) -> Optional[tuple[int, ...]]:
    """Normalise ``axis`` (None, int or sequence) to ``None`` or a sorted tuple."""
    if axis is None:
        return None
    if isinstance(axis, Tensor):
        axis = axis.tolist()
    if isinstance(axis, (int, np.integer)):
        axis = (int(axis),)
    out = []
    for a in axis:
        a = int(a)
        if not -ndim <= a < max(ndim, 1):
            raise ValueError(f"axis {a} is out of bounds for tensor of dimension {ndim}")
        out.append(a % ndim if ndim else 0)
    return tuple(sorted(set(out)))


def norm_dim(axis: int, ndim: int) -> int:
    axis = int(axis)
    if not -ndim <= axis < max(ndim, 1):
        raise ValueError(f"axis {axis} is out of bounds for tensor of dimension {ndim}")
    return axis % ndim if ndim else 0


def check_rows(ids: Any, rows: int) -> None:
    """Refuse negative ids of a table lookup: NumPy counts them from the end and would return some other row."""
    if ids.size and ids.dtype.kind == "i" and ids.min() < 0:
        raise IndexError(f"id {int(ids.min())} is not a row of the table: ids must be in [0, {rows})")


def keepdims_shape(shape: Sequence[int], axes: Optional[tuple[int, ...]]) -> tuple[int, ...]:
    if axes is None:
        return (1,) * len(shape)
    return tuple(1 if i in axes else s for i, s in enumerate(shape))


def reduced_count(shape: Sequence[int], axes: Optional[tuple[int, ...]]) -> int:
    if axes is None:
        return int(np.prod(shape)) if len(shape) else 1
    n = 1
    for a in axes:
        n *= shape[a]
    return n


def unbroadcast(g: Tensor, shape: tuple[int, ...]) -> Tensor:
    """Sum ``g`` down to ``shape`` (reverse of NumPy broadcasting)."""
    gshape = g.shape
    if gshape == shape:
        return g
    ndiff = len(gshape) - len(shape)
    axes = tuple(range(ndiff)) + tuple(
        i + ndiff for i, s in enumerate(shape) if s == 1 and gshape[i + ndiff] != 1
    )
    if axes:
        g = g.sum(axis=axes, keepdims=True)
    if g.shape != shape:
        g = g.reshape(shape)
    return g


def pick_axis(axis: Any, kwargs: dict, default: Any = None) -> Any:
    """Support both NumPy ``axis=`` and PyTorch ``dim=`` keywords."""
    if "dim" in kwargs:
        dim = kwargs.pop("dim")
        if axis is not None and axis is not default:
            raise TypeError("pass either `axis` or `dim`, not both")
        axis = dim
    return axis


def pick_keepdims(keepdims: bool, kwargs: dict) -> bool:
    if "keepdim" in kwargs:
        keepdims = kwargs.pop("keepdim")
    if kwargs:
        raise TypeError(f"unexpected keyword arguments: {sorted(kwargs)}")
    return bool(keepdims)


def scalar_like(value: Any, ref: Tensor) -> Tensor:
    """Wrap a Python/NumPy scalar or array as a constant tensor next to ``ref``."""
    if isinstance(value, Tensor):
        return value
    if isinstance(value, (np.ndarray, list, tuple)):
        arr = _to_array(value)
        if arr.dtype.kind == "f" and ref.dtype.kind == "f" and isinstance(value, (list, tuple)):
            arr = arr.astype(ref.dtype)
    else:
        arr = np.asarray(value, dtype=_dt.result_dtype_for_scalar(value, ref.dtype))
    if type(ref.data) is not np.ndarray:  # pragma: no cover - GPU only
        arr = _backend.to_device(arr, ref.device)
    return _make(arr)


def to_tensor(value: Any) -> Tensor:
    if isinstance(value, Tensor):
        return value
    return _make(_to_array(value))


def _promote_for_scalar(t: Tensor, s: Tensor) -> Tensor:
    """int/bool tensor combined with a float scalar -> cast the tensor (weak typing)."""
    if t.dtype.kind in "iub" and s.dtype.kind in "fc":
        from .elementwise import CastNoGrad

        return CastNoGrad.apply(t, dtype=s.dtype)
    return t


def binary_args(a: Any, b: Any) -> tuple[Tensor, Tensor]:
    if isinstance(a, Tensor):
        if not isinstance(b, Tensor):
            b = scalar_like(b, a)
            a = _promote_for_scalar(a, b)
    elif isinstance(b, Tensor):
        a = scalar_like(a, b)
        b = _promote_for_scalar(b, a)
    else:
        a = to_tensor(a)
        b = scalar_like(b, a)
    return a, b


def first_order_backward() -> bool:
    """True when a backward rule may compute its gradient in array code from values its forward
    pass saved, instead of recording tensor ops: no higher-order graph is being built
    (``create_graph`` off) and no tracer (``jit``, ``export``, ``vmap``) needs to see the ops."""
    if STATE.grad_enabled:
        return False
    obs = STATE.observer
    return obs is None or not getattr(obs, "records_ops", True)


def xp_of(arr: Any) -> Any:
    return np if type(arr) is np.ndarray else _backend.array_module(arr)


_F16 = np.dtype(np.float16)
_F32 = np.dtype(np.float32)


def wide(x: Any) -> Any:
    """A float16 array or tensor in float32, anything else as it is.

    For statistics whose intermediate values need more than float16 has although the result does not: the square
    of 256 is already infinite there, and 1 + 1e-4 is 1. PyTorch computes these ops in float32 too."""
    return x.astype(_F32) if x.dtype == _F16 else x


def matmul(a: Any, b: Any) -> Any:
    """``a @ b`` that keeps float16 NumPy products on the float32 BLAS.

    NumPy has no float16 GEMM: ``float16 @ float16`` runs a scalar loop that is 15-500x
    slower than the float32 product (measured on an Apple M2 for 32x512x512 and larger).
    Multiplying float32 copies and rounding the product back to float16 returns the same
    dtype at float32 speed: the two casts are O(n^2) against the O(n^3) product, and the
    accumulation happens in float32, as on GPU tensor cores. The price is transient memory:
    float32 copies of both operands and of the product exist for the duration of the call.
    Other dtypes, and arrays of other backends (CuPy runs float16 GEMMs natively), go
    straight to ``@``.
    """
    # identity tests first: they keep the float32 path within ~70 ns of a bare ``@``
    # (a byte-swapped float16 array is not the builtin descriptor and takes the slow path)
    if a.dtype is _F16 or b.dtype is _F16:
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and np.result_type(a, b) == _F16:
            return np.matmul(a.astype(_F32), b.astype(_F32)).astype(_F16)
    return a @ b


def einsum(subscripts: str, *xs: Any) -> Any:
    """``einsum(subscripts, *xs, optimize=True)``; float16 NumPy operands contract in float32 (see :func:`matmul`)."""
    if any(x.dtype is _F16 for x in xs) and all(isinstance(x, np.ndarray) for x in xs) \
            and np.result_type(*xs) == _F16:
        return np.einsum(subscripts, *(x.astype(_F32) for x in xs), optimize=True).astype(_F16)
    return xp_of(xs[0]).einsum(subscripts, *xs, optimize=True)


# ---- index (de)serialisation used by GetItem & friends -------------------- #
def encode_index(index: Any) -> tuple[tuple, list[Tensor]]:
    """Split an indexing expression into a hashable spec and tensor operands."""
    if not isinstance(index, tuple):
        index = (index,)
    spec: list[tuple] = []
    tensors: list[Tensor] = []
    for item in index:
        if isinstance(item, slice):
            spec.append(("s", _slice_int(item.start), _slice_int(item.stop), _slice_int(item.step)))
        elif item is None:
            spec.append(("n",))
        elif item is Ellipsis:
            spec.append(("e",))
        elif isinstance(item, (bool, np.bool_)):
            spec.append(("t", len(tensors)))
            tensors.append(_make(np.asarray(item)))
        elif isinstance(item, (int, np.integer)):
            spec.append(("i", int(item)))
        elif isinstance(item, Tensor):
            if item.dtype.kind not in "iub":
                raise IndexError(f"tensors used as indices must be integer or boolean, got {item.dtype}")
            spec.append(("t", len(tensors)))
            tensors.append(item)
        elif isinstance(item, (list, np.ndarray)):
            arr = np.asarray(item)
            if arr.dtype.kind not in "iub":
                raise IndexError(f"arrays used as indices must be integer or boolean, got {arr.dtype}")
            spec.append(("t", len(tensors)))
            tensors.append(_make(arr))
        else:
            raise IndexError(f"unsupported index type {type(item).__name__}")
    return tuple(spec), tensors


def _slice_int(v: Any) -> Optional[int]:
    if v is None:
        return None
    return int(v)


def decode_index(spec: Sequence[Sequence[Any]], arrays: Sequence[Any], expand_bool: bool = False) -> tuple:
    out: list[Any] = []
    for s in spec:
        kind = s[0]
        if kind == "s":
            out.append(slice(s[1], s[2], s[3]))
        elif kind == "i":
            out.append(s[1])
        elif kind == "n":
            out.append(None)
        elif kind == "e":
            out.append(Ellipsis)
        else:
            arr = arrays[s[1]]
            if expand_bool and arr.dtype == np.bool_:
                out.extend(xp_of(arr).nonzero(arr))
            else:
                out.append(arr)
    return tuple(out)
