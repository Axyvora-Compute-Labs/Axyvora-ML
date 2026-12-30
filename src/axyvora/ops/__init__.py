"""Functional tensor API.

Everything here is re-exported at the package top level, so ``ax.exp``,
``ax.matmul``, ``ax.concatenate`` ... all live in this module.  Names follow
NumPy / JAX; common PyTorch spellings (``cat``, ``clamp``, ``unsqueeze``, ``dim=``,
``keepdim=``) are accepted as aliases.
"""

from __future__ import annotations

import builtins as _b
import math as _math
from typing import Any, Optional, Sequence

import numpy as np

from .. import backend as _backend
from .. import dtypes as _dt
from .._tensor import Tensor, _make, as_tensor, tensor  # noqa: F401 - re-exported via __all__
from . import attention as A  # noqa: F401 - registers the fused Attention op
from . import creation as C
from . import elementwise as E
from . import indexing as I
from . import linalg as L
from . import nn as N
from . import quant as Q  # noqa: F401 - registers the quantized kernels
from . import reduction as R
from . import shape as S
from ._helpers import (
    binary_args,
    encode_index,
    norm_axis,
    norm_dim,
    pick_axis,
    pick_keepdims,
    scalar_like,
    to_tensor,
)
from ._helpers import wide as _wide


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _shape(args: Sequence[Any]) -> tuple[int, ...]:
    if len(args) == 1 and isinstance(args[0], (tuple, list)):
        args = tuple(args[0])
    elif len(args) == 1 and isinstance(args[0], Tensor):
        args = tuple(args[0].tolist())
    return tuple(int(a) for a in args)


def _dev(device: Any) -> Optional[str]:
    return None if device is None else str(_backend.Device(device))


def _float_dtype(dtype: Any) -> np.dtype:
    return _dt.get_default_dtype() if dtype is None else _dt.to_dtype(dtype)


def _maybe_grad(t: Tensor, requires_grad: bool) -> Tensor:
    if requires_grad:
        t.requires_grad_(True)
    return t


def _as_float(x: Any) -> Tensor:
    """Transcendental functions promote integer/bool inputs to the default float."""
    x = to_tensor(x)
    if x.dtype.kind in "iub":
        return E.CastNoGrad.apply(x, dtype=_dt.get_default_dtype())
    return x


# --------------------------------------------------------------------------- #
# creation
# --------------------------------------------------------------------------- #
def zeros(*shape: Any, dtype: Any = None, device: Any = None, requires_grad: bool = False) -> Tensor:
    t = C.Full.apply(shape=_shape(shape), fill_value=0, dtype=_float_dtype(dtype), device=_dev(device))
    return _maybe_grad(t, requires_grad)


def ones(*shape: Any, dtype: Any = None, device: Any = None, requires_grad: bool = False) -> Tensor:
    t = C.Full.apply(shape=_shape(shape), fill_value=1, dtype=_float_dtype(dtype), device=_dev(device))
    return _maybe_grad(t, requires_grad)


empty = zeros


def full(shape: Any, fill_value: Any, dtype: Any = None, device: Any = None,
         requires_grad: bool = False) -> Tensor:
    if dtype is None:
        dtype = _dt.infer_dtype(np.asarray(fill_value))
    shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
    if isinstance(fill_value, Tensor):
        fill_value = fill_value.item()
    t = C.Full.apply(shape=_shape(shape), fill_value=fill_value, dtype=_dt.to_dtype(dtype), device=_dev(device))
    return _maybe_grad(t, requires_grad)


def zeros_like(x: Any, dtype: Any = None, requires_grad: bool = False) -> Tensor:
    return _maybe_grad(C.full_like(to_tensor(x), 0, dtype), requires_grad)


def ones_like(x: Any, dtype: Any = None, requires_grad: bool = False) -> Tensor:
    return _maybe_grad(C.full_like(to_tensor(x), 1, dtype), requires_grad)


empty_like = zeros_like


def full_like(x: Any, fill_value: Any, dtype: Any = None) -> Tensor:
    return C.full_like(to_tensor(x), fill_value, dtype)


def arange(start: Any, stop: Any = None, step: Any = 1, dtype: Any = None, device: Any = None) -> Tensor:
    if stop is None:
        start, stop = 0, start
    if dtype is None:
        ints = _b.all(isinstance(v, (int, np.integer)) for v in (start, stop, step))
        dtype = np.int64 if ints else _dt.get_default_dtype()
    return C.Arange.apply(start=start, stop=stop, step=step, dtype=_dt.to_dtype(dtype), device=_dev(device))


def linspace(start: float, stop: float, num: int = 50, dtype: Any = None, device: Any = None) -> Tensor:
    return C.Linspace.apply(start=float(start), stop=float(stop), num=int(num), dtype=_float_dtype(dtype),
                            device=_dev(device))


def eye(n: int, m: Optional[int] = None, k: int = 0, dtype: Any = None, device: Any = None) -> Tensor:
    return C.Eye.apply(n=int(n), m=None if m is None else int(m), k=int(k), dtype=_float_dtype(dtype),
                       device=_dev(device))


def from_numpy(arr: np.ndarray) -> Tensor:
    """Wrap a NumPy array without copying (dtype preserved)."""
    return _make(np.asarray(arr))


# --------------------------------------------------------------------------- #
# random (global generator; see axyvora.random for explicit keys)
# --------------------------------------------------------------------------- #
def _key_inputs(key: Any) -> tuple:
    if key is None:
        return ()
    return (to_tensor(key),)


def rand(*shape: Any, dtype: Any = None, device: Any = None, key: Any = None,
         requires_grad: bool = False) -> Tensor:
    """Uniform samples in ``[0, 1)``."""
    t = C.RandomUniform.apply(*_key_inputs(key), shape=_shape(shape), low=0.0, high=1.0,
                              dtype=_float_dtype(dtype), device=_dev(device))
    return _maybe_grad(t, requires_grad)


def randn(*shape: Any, dtype: Any = None, device: Any = None, key: Any = None,
          requires_grad: bool = False) -> Tensor:
    """Standard normal samples."""
    t = C.RandomNormal.apply(*_key_inputs(key), shape=_shape(shape), mean=0.0, std=1.0,
                             dtype=_float_dtype(dtype), device=_dev(device))
    return _maybe_grad(t, requires_grad)


def randint(low: int, high: Optional[int] = None, size: Any = (), dtype: Any = np.int64,
            device: Any = None, key: Any = None) -> Tensor:
    if high is None:
        low, high = 0, low
    size = (size,) if isinstance(size, (int, np.integer)) else tuple(size)
    return C.RandomInt.apply(*_key_inputs(key), shape=size, low=int(low), high=int(high),
                             dtype=_dt.to_dtype(dtype), device=_dev(device))


def rand_like(x: Tensor, key: Any = None) -> Tensor:
    return C.RandomUniform.apply(*_key_inputs(key), shape=x.shape, low=0.0, high=1.0, dtype=x.dtype,
                                 device=_dev(x.device))


def randn_like(x: Tensor, key: Any = None) -> Tensor:
    return C.RandomNormalLike.apply(to_tensor(x), *_key_inputs(key), mean=0.0, std=1.0)


def randperm(n: int, key: Any = None, device: Any = None) -> Tensor:
    return C.RandomPermutation.apply(*_key_inputs(key), n=int(n), device=_dev(device))


def bernoulli_like(x: Tensor, p: float, key: Any = None) -> Tensor:
    """0/1 mask shaped like ``x`` with ``P(1) = p``."""
    return C.RandomBernoulliLike.apply(to_tensor(x), *_key_inputs(key), p=float(p))


def _dropout_mask(x: Tensor, p: float, key: Any = None) -> Tensor:
    """Inverted-dropout mask shaped like ``x``: ``1/(1-p)`` with probability ``1-p``, else 0."""
    return C.RandomDropoutMask.apply(to_tensor(x), *_key_inputs(key), p=float(p))


# --------------------------------------------------------------------------- #
# element-wise math
# --------------------------------------------------------------------------- #
def add(a: Any, b: Any) -> Tensor:
    return E.Add.apply(*binary_args(a, b))


def sub(a: Any, b: Any) -> Tensor:
    return E.Sub.apply(*binary_args(a, b))


def mul(a: Any, b: Any) -> Tensor:
    return E.Mul.apply(*binary_args(a, b))


def div(a: Any, b: Any) -> Tensor:
    a, b = binary_args(a, b)
    if a.dtype.kind in "iub" and b.dtype.kind in "iub":
        a = E.CastNoGrad.apply(a, dtype=_dt.get_default_dtype())
        b = E.CastNoGrad.apply(b, dtype=_dt.get_default_dtype())
    return E.Div.apply(a, b)


subtract, multiply, divide, true_divide = sub, mul, div, div


def floor_divide(a: Any, b: Any) -> Tensor:
    return E.FloorDivide.apply(*binary_args(a, b))


def remainder(a: Any, b: Any) -> Tensor:
    return E.Remainder.apply(*binary_args(a, b))


mod = remainder


def pow(a: Any, b: Any) -> Tensor:  # noqa: A001
    if isinstance(a, Tensor) and isinstance(b, (int, float)) and not isinstance(b, bool):
        if a.dtype.kind in "iu" and isinstance(b, float):
            a = E.CastNoGrad.apply(a, dtype=_dt.get_default_dtype())
        return E.PowScalar.apply(a, exponent=b)
    a, b = binary_args(a, b)
    return E.Pow.apply(a, b)


power = pow


def neg(x: Any) -> Tensor:
    return E.Neg.apply(to_tensor(x))


negative = neg


def abs(x: Any) -> Tensor:  # noqa: A001
    return E.Abs.apply(to_tensor(x))


absolute = abs


def sign(x: Any) -> Tensor:
    return E.Sign.apply(to_tensor(x))


def exp(x: Any) -> Tensor:
    return E.Exp.apply(_as_float(x))


def exp2(x: Any) -> Tensor:
    return exp(_as_float(x) * _math.log(2.0))


def log(x: Any) -> Tensor:
    return E.Log.apply(_as_float(x))


def log2(x: Any) -> Tensor:
    return log(x) * (1.0 / _math.log(2.0))


def log10(x: Any) -> Tensor:
    return log(x) * (1.0 / _math.log(10.0))


def log1p(x: Any) -> Tensor:
    return E.Log1p.apply(_as_float(x))


def expm1(x: Any) -> Tensor:
    return E.Expm1.apply(_as_float(x))


def sqrt(x: Any) -> Tensor:
    return E.Sqrt.apply(_as_float(x))


def rsqrt(x: Any) -> Tensor:
    return E.Reciprocal.apply(sqrt(x))


def square(x: Any) -> Tensor:
    return E.PowScalar.apply(to_tensor(x), exponent=2)


def sin(x: Any) -> Tensor:
    return E.Sin.apply(_as_float(x))


def cos(x: Any) -> Tensor:
    return E.Cos.apply(_as_float(x))


def tan(x: Any) -> Tensor:
    return E.Tan.apply(_as_float(x))


def arctan(x: Any) -> Tensor:
    return E.Arctan.apply(_as_float(x))


atan = arctan


def tanh(x: Any) -> Tensor:
    return E.Tanh.apply(_as_float(x))


def sigmoid(x: Any) -> Tensor:
    return E.Sigmoid.apply(_as_float(x))


def relu(x: Any) -> Tensor:
    return E.Relu.apply(to_tensor(x))


def erf(x: Any) -> Tensor:
    return E.Erf.apply(_as_float(x))


def reciprocal(x: Any) -> Tensor:
    return E.Reciprocal.apply(_as_float(x))


def floor(x: Any) -> Tensor:
    return E.Floor.apply(to_tensor(x))


def ceil(x: Any) -> Tensor:
    return E.Ceil.apply(to_tensor(x))


def round(x: Any, decimals: int = 0) -> Tensor:  # noqa: A001
    return E.Round.apply(to_tensor(x), decimals=int(decimals))


def trunc(x: Any) -> Tensor:
    x = to_tensor(x)
    return sign(x) * floor(abs(x))


def clip(x: Any, min: Any = None, max: Any = None) -> Tensor:  # noqa: A002
    x = to_tensor(x)
    if min is None and max is None:
        return x
    if isinstance(min, Tensor) or isinstance(max, Tensor):
        out = x
        if max is not None:
            out = minimum(out, max)
        if min is not None:
            out = maximum(out, min)
        return out
    return E.Clip.apply(x, min=None if min is None else float(min), max=None if max is None else float(max))


clamp = clip


def maximum(a: Any, b: Any) -> Tensor:
    return E.Maximum.apply(*binary_args(a, b))


def minimum(a: Any, b: Any) -> Tensor:
    return E.Minimum.apply(*binary_args(a, b))


def where(condition: Any, x: Any, y: Any) -> Tensor:
    cond = to_tensor(condition)
    if isinstance(x, Tensor):
        y = scalar_like(y, x)
    elif isinstance(y, Tensor):
        x = scalar_like(x, y)
    else:
        x = to_tensor(x)
        y = scalar_like(y, x)
    return E.Where.apply(cond, x, y)


def masked_fill(x: Tensor, mask: Any, value: Any) -> Tensor:
    return where(mask, scalar_like(value, x), x)


def nan_to_num(x: Any, nan: float = 0.0, posinf: Optional[float] = None,
               neginf: Optional[float] = None) -> Tensor:
    return E.NanToNum.apply(to_tensor(x), nan=nan, posinf=posinf, neginf=neginf)


def isnan(x: Any) -> Tensor:
    return E.IsNan.apply(to_tensor(x))


def isinf(x: Any) -> Tensor:
    return E.IsInf.apply(to_tensor(x))


def isfinite(x: Any) -> Tensor:
    return E.IsFinite.apply(to_tensor(x))


def equal(a: Any, b: Any) -> Tensor:
    return E.Equal.apply(*binary_args(a, b))


def not_equal(a: Any, b: Any) -> Tensor:
    return E.NotEqual.apply(*binary_args(a, b))


def less(a: Any, b: Any) -> Tensor:
    return E.Less.apply(*binary_args(a, b))


def less_equal(a: Any, b: Any) -> Tensor:
    return E.LessEqual.apply(*binary_args(a, b))


def greater(a: Any, b: Any) -> Tensor:
    return E.Greater.apply(*binary_args(a, b))


def greater_equal(a: Any, b: Any) -> Tensor:
    return E.GreaterEqual.apply(*binary_args(a, b))


eq, ne, lt, le, gt, ge = equal, not_equal, less, less_equal, greater, greater_equal


def logical_and(a: Any, b: Any) -> Tensor:
    return E.LogicalAnd.apply(*binary_args(a, b))


def logical_or(a: Any, b: Any) -> Tensor:
    return E.LogicalOr.apply(*binary_args(a, b))


def logical_xor(a: Any, b: Any) -> Tensor:
    return E.LogicalXor.apply(*binary_args(a, b))


def logical_not(x: Any) -> Tensor:
    return E.LogicalNot.apply(to_tensor(x))


def allclose(a: Any, b: Any, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
    return bool(np.allclose(np.asarray(a), np.asarray(b), rtol=rtol, atol=atol))


def array_equal(a: Any, b: Any) -> bool:
    return bool(np.array_equal(np.asarray(a), np.asarray(b)))


def cast(x: Any, dtype: Any) -> Tensor:
    x = to_tensor(x)
    dt = _dt.to_dtype(dtype)
    if x.dtype == dt:
        return x
    if x.dtype.kind in "fc" and dt.kind in "fc":
        return E.Cast.apply(x, dtype=dt)
    return E.CastNoGrad.apply(x, dtype=dt)


def to_device(x: Tensor, device: Any) -> Tensor:
    return E.ToDevice.apply(x, device=str(_backend.Device(device)))


def stop_gradient(x: Any) -> Tensor:
    """Identity whose output is cut from the autograd graph (``jax.lax.stop_gradient``)."""
    return E.StopGradient.apply(to_tensor(x))


def identity(x: Any) -> Tensor:
    return E.Identity.apply(to_tensor(x))


def copy(x: Any) -> Tensor:
    return E.Copy.apply(to_tensor(x))


# --------------------------------------------------------------------------- #
# reductions
# --------------------------------------------------------------------------- #
def _red(cls: type, x: Any, axis: Any, keepdims: bool, kw: dict) -> Tensor:
    axis = pick_axis(axis, kw)
    keepdims = pick_keepdims(keepdims, kw)
    x = to_tensor(x)
    return cls.apply(x, axis=norm_axis(axis, x.ndim), keepdims=keepdims)


def sum(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor:  # noqa: A001
    return _red(R.Sum, x, axis, keepdims, kw)


def mean(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor:
    x = to_tensor(x)
    if x.dtype.kind in "iub":
        x = E.CastNoGrad.apply(x, dtype=_dt.get_default_dtype())
    return _red(R.Mean, x, axis, keepdims, kw)


def var(x: Any, axis: Any = None, keepdims: bool = False, ddof: int = 0, **kw: Any) -> Tensor:
    if "unbiased" in kw:
        ddof = 1 if kw.pop("unbiased") else 0
    if "correction" in kw:
        ddof = int(kw.pop("correction"))
    axis = pick_axis(axis, kw)
    keepdims = pick_keepdims(keepdims, kw)
    x = _as_float(x)
    return R.Var.apply(x, axis=norm_axis(axis, x.ndim), keepdims=keepdims, ddof=int(ddof))


def std(x: Any, axis: Any = None, keepdims: bool = False, ddof: int = 0, **kw: Any) -> Tensor:
    x = _as_float(x)
    return _narrow(E.RootOfSquares.apply(var(_wide(x), axis, keepdims, ddof, **kw)), x)


def _narrow(out: Tensor, x: Tensor) -> Tensor:
    """``out``, computed from ``wide(x)``, in the dtype of ``x``."""
    return out if out.dtype == x.dtype else out.astype(x.dtype)


def max(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor:  # noqa: A001
    """Maximum along ``axis`` (values only, NumPy/JAX semantics; see :func:`argmax`)."""
    return _red(R.Max, x, axis, keepdims, kw)


def min(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor:  # noqa: A001
    return _red(R.Min, x, axis, keepdims, kw)


amax, amin = max, min


def prod(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor:
    return _red(R.Prod, x, axis, keepdims, kw)


def logsumexp(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor:
    axis = pick_axis(axis, kw)
    keepdims = pick_keepdims(keepdims, kw)
    x = _as_float(x)
    return R.LogSumExp.apply(x, axis=norm_axis(axis, x.ndim), keepdims=keepdims)


def cumsum(x: Any, axis: Optional[int] = None, **kw: Any) -> Tensor:
    axis = pick_axis(axis, kw)
    x = to_tensor(x)
    if axis is None:
        x = flatten(x)
        axis = 0
    return R.Cumsum.apply(x, axis=norm_dim(axis, x.ndim))


def _argred(cls: type, x: Any, axis: Any, keepdims: bool, kw: dict) -> Tensor:
    axis = pick_axis(axis, kw)
    keepdims = pick_keepdims(keepdims, kw)
    x = to_tensor(x)
    if axis is not None:
        axis = norm_dim(axis, x.ndim)
    return cls.apply(x, axis=axis, keepdims=keepdims)


def argmax(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor:
    return _argred(R.ArgMax, x, axis, keepdims, kw)


def argmin(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor:
    return _argred(R.ArgMin, x, axis, keepdims, kw)


def argsort(x: Any, axis: int = -1, descending: bool = False, **kw: Any) -> Tensor:
    axis = pick_axis(axis, kw, -1)
    x = to_tensor(x)
    return R.ArgSort.apply(x, axis=norm_dim(axis, x.ndim), descending=bool(descending))


def sort(x: Any, axis: int = -1, descending: bool = False, **kw: Any) -> Tensor:
    axis = pick_axis(axis, kw, -1)
    x = to_tensor(x)
    return take_along_axis(x, argsort(x, axis, descending), axis)


def topk(x: Any, k: int, axis: int = -1, largest: bool = True, **kw: Any) -> tuple[Tensor, Tensor]:
    """Return ``(values, indices)`` of the ``k`` largest (or smallest) entries."""
    axis = pick_axis(axis, kw, -1)
    x = to_tensor(x)
    axis = norm_dim(axis, x.ndim)
    idx = argsort(x, axis, descending=largest)
    idx = idx[(slice(None),) * axis + (slice(0, int(k)),)]
    return take_along_axis(x, idx, axis), idx


def any(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor:  # noqa: A001
    return _red(R.Any, x, axis, keepdims, kw)


def all(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor:  # noqa: A001
    return _red(R.All, x, axis, keepdims, kw)


def norm(x: Any, ord: Any = None, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor:  # noqa: A002
    """Vector p-norms / Frobenius norm (differentiable; the gradient of the norm of a zero vector is 0)."""
    axis = pick_axis(axis, kw)
    keepdims = pick_keepdims(keepdims, kw)
    x = _as_float(x)
    if ord is None or ord == 2 or ord == "fro":
        h = _wide(x)
        return _narrow(E.RootOfSquares.apply(sum(h * h, axis, keepdims)), x)
    if ord == 1:
        return sum(abs(x), axis, keepdims)
    if ord in (np.inf, float("inf"), "inf"):
        return max(abs(x), axis, keepdims)
    if ord in (-np.inf, float("-inf")):
        return min(abs(x), axis, keepdims)
    if ord == 0:
        return sum(cast(not_equal(x, 0), x.dtype), axis, keepdims)
    p = float(ord)
    total = sum(pow(abs(_wide(x)), p), axis, keepdims)
    zero = total == 0  # as for p = 2: its root has no gradient
    return _narrow(where(zero, 0.0 if p > 0 else _math.inf, pow(where(zero, 1.0, total), 1.0 / p)), x)


def softmax(x: Any, axis: int = -1, **kw: Any) -> Tensor:
    axis = pick_axis(axis, kw, -1)
    x = _as_float(x)
    return N.Softmax.apply(x, axis=norm_dim(axis, x.ndim))


def log_softmax(x: Any, axis: int = -1, **kw: Any) -> Tensor:
    axis = pick_axis(axis, kw, -1)
    x = _as_float(x)
    return N.LogSoftmax.apply(x, axis=norm_dim(axis, x.ndim))


# --------------------------------------------------------------------------- #
# shape manipulation
# --------------------------------------------------------------------------- #
def reshape(x: Any, shape: Any) -> Tensor:
    x = to_tensor(x)
    if isinstance(shape, (int, np.integer)):
        shape = (int(shape),)
    shape = tuple(int(s) for s in shape)
    if shape == x.shape:
        return x
    return S.Reshape.apply(x, shape=shape)


def permute(x: Any, axes: Sequence[int]) -> Tensor:
    x = to_tensor(x)
    axes = tuple(norm_dim(a, x.ndim) for a in axes)
    if len(axes) != x.ndim or sorted(axes) != list(range(x.ndim)):
        raise ValueError(f"axes {axes} are not a permutation of {x.ndim} dimensions")
    if axes == tuple(range(x.ndim)):
        return x
    return S.Transpose.apply(x, axes=axes)


def transpose(x: Any, axes: Optional[Sequence[int]] = None) -> Tensor:
    """NumPy ``transpose``: reverse the axes, or permute them by ``axes``."""
    x = to_tensor(x)
    if axes is None:
        return permute(x, tuple(range(x.ndim - 1, -1, -1)))
    return permute(x, axes)


def swapaxes(x: Any, a: int, b: int) -> Tensor:
    x = to_tensor(x)
    perm = list(range(x.ndim))
    a, b = norm_dim(a, x.ndim), norm_dim(b, x.ndim)
    perm[a], perm[b] = perm[b], perm[a]
    return permute(x, perm)


def moveaxis(x: Any, source: Any, destination: Any) -> Tensor:
    x = to_tensor(x)
    src = [source] if isinstance(source, (int, np.integer)) else list(source)
    dst = [destination] if isinstance(destination, (int, np.integer)) else list(destination)
    if len(src) != len(dst):
        raise ValueError("source and destination must have the same number of elements")
    src = [norm_dim(s, x.ndim) for s in src]
    dst = [norm_dim(d, x.ndim) for d in dst]
    order = [n for n in range(x.ndim) if n not in src]
    for d, s in sorted(zip(dst, src)):
        order.insert(d, s)
    return permute(x, order)


def expand_dims(x: Any, axis: int) -> Tensor:
    x = to_tensor(x)
    return S.ExpandDims.apply(x, axis=norm_dim(axis, x.ndim + 1))


unsqueeze = expand_dims


def squeeze(x: Any, axis: Any = None, **kw: Any) -> Tensor:
    axis = pick_axis(axis, kw)
    x = to_tensor(x)
    if axis is None:
        axes = tuple(i for i, s in enumerate(x.shape) if s == 1)
    else:
        axes = tuple(a for a in norm_axis(axis, x.ndim) if x.shape[a] == 1)
    if not axes:
        return x
    return S.Squeeze.apply(x, axis=axes)


def flatten(x: Any, start_dim: int = 0, end_dim: int = -1) -> Tensor:
    x = to_tensor(x)
    if x.ndim == 0:
        return reshape(x, (1,))
    s, e = norm_dim(start_dim, x.ndim), norm_dim(end_dim, x.ndim)
    if s >= e:
        return x
    return S.Flatten.apply(x, start_dim=s, end_dim=e)


ravel = flatten


def unflatten(x: Any, dim: int, sizes: Sequence[int]) -> Tensor:
    x = to_tensor(x)
    return S.Unflatten.apply(x, dim=norm_dim(dim, x.ndim), sizes=tuple(int(s) for s in sizes))


def broadcast_to(x: Any, shape: Sequence[int]) -> Tensor:
    x = to_tensor(x)
    shape = tuple(int(s) for s in shape)
    if x.shape == shape:
        return x
    return S.BroadcastTo.apply(x, shape=shape)


def broadcast_tensors(*xs: Any) -> list[Tensor]:
    ts = [to_tensor(x) for x in xs]
    shape = np.broadcast_shapes(*[t.shape for t in ts])
    return [broadcast_to(t, shape) for t in ts]


def concatenate(tensors: Sequence[Any], axis: int = 0, **kw: Any) -> Tensor:
    axis = pick_axis(axis, kw, 0)
    ts = [to_tensor(t) for t in tensors]
    if not ts:
        raise ValueError("concatenate needs at least one tensor")
    if len(ts) == 1:
        return ts[0]
    return S.Concatenate.apply(*ts, axis=norm_dim(axis, ts[0].ndim))


cat = concatenate


def stack(tensors: Sequence[Any], axis: int = 0, **kw: Any) -> Tensor:
    axis = pick_axis(axis, kw, 0)
    ts = [to_tensor(t) for t in tensors]
    if not ts:
        raise ValueError("stack needs at least one tensor")
    axis = norm_dim(axis, ts[0].ndim + 1)
    return concatenate([S.ExpandDims.apply(t, axis=axis) for t in ts], axis=axis)


def hstack(tensors: Sequence[Any]) -> Tensor:
    ts = [to_tensor(t) for t in tensors]
    return concatenate(ts, axis=0 if ts[0].ndim == 1 else 1)


def vstack(tensors: Sequence[Any]) -> Tensor:
    ts = [to_tensor(t) for t in tensors]
    ts = [reshape(t, (1, -1)) if t.ndim == 1 else t for t in ts]
    return concatenate(ts, axis=0)


def _slices_along(x: Tensor, bounds: Sequence[int], axis: int) -> list[Tensor]:
    out = []
    pre = (slice(None),) * axis
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        out.append(getitem(x, pre + (slice(lo, hi),)))
    return out


def split(x: Any, indices_or_sections: Any, axis: int = 0, **kw: Any) -> list[Tensor]:
    """NumPy ``split``: an int (equal sections) or a list of split indices."""
    axis = pick_axis(axis, kw, 0)
    x = to_tensor(x)
    axis = norm_dim(axis, x.ndim)
    n = x.shape[axis]
    if isinstance(indices_or_sections, (int, np.integer)):
        k = int(indices_or_sections)
        if n % k:
            raise ValueError(f"array split does not result in an equal division ({n} into {k})")
        bounds = list(range(0, n + 1, n // k))
    else:
        bounds = [0] + [int(i) for i in indices_or_sections] + [n]
    return _slices_along(x, bounds, axis)


def chunk(x: Any, chunks: int, axis: int = 0, **kw: Any) -> list[Tensor]:
    """PyTorch ``chunk``: split into ``chunks`` pieces of size ``ceil(n / chunks)``."""
    axis = pick_axis(axis, kw, 0)
    x = to_tensor(x)
    axis = norm_dim(axis, x.ndim)
    n = x.shape[axis]
    size = -(-n // int(chunks))
    bounds = list(range(0, n, size)) + [n]
    return _slices_along(x, bounds, axis)


def pad(x: Any, pad_width: Any, value: float = 0.0) -> Tensor:
    """NumPy-style constant padding: ``pad_width`` is int, ``(b, a)`` or per-axis pairs."""
    x = to_tensor(x)
    pw = np.broadcast_to(np.asarray(pad_width, dtype=np.int64), (x.ndim, 2))
    pw_t = tuple((int(a), int(b)) for a, b in pw)
    if _b.all(a == 0 and b == 0 for a, b in pw_t):
        return x
    return S.Pad.apply(x, pad_width=pw_t, value=float(value))


def flip(x: Any, axis: Any = None, **kw: Any) -> Tensor:
    axis = pick_axis(axis, kw)
    x = to_tensor(x)
    axes = norm_axis(axis, x.ndim)
    return S.Flip.apply(x, axis=axes if axes is not None else tuple(range(x.ndim)))


def tile(x: Any, reps: Any) -> Tensor:
    x = to_tensor(x)
    reps = (int(reps),) if isinstance(reps, (int, np.integer)) else tuple(int(r) for r in reps)
    return S.Tile.apply(x, reps=reps)


def repeat(x: Any, repeats: int, axis: Optional[int] = None) -> Tensor:
    """NumPy ``repeat`` (a.k.a. ``repeat_interleave``) with an integer count."""
    x = to_tensor(x)
    if not isinstance(repeats, (int, np.integer)):
        raise NotImplementedError("only integer `repeats` are supported")
    return S.Repeat.apply(x, repeats=int(repeats), axis=None if axis is None else norm_dim(axis, x.ndim))


repeat_interleave = repeat


def tril(x: Any, k: int = 0) -> Tensor:
    return S.Tril.apply(to_tensor(x), k=int(k))


def triu(x: Any, k: int = 0) -> Tensor:
    return S.Triu.apply(to_tensor(x), k=int(k))


def diag(x: Any) -> Tensor:
    x = to_tensor(x)
    if x.ndim == 1:
        return eye(x.shape[0], dtype=x.dtype) * x
    if x.ndim == 2:
        k = _b.min(x.shape)
        idx = arange(k)
        return getitem(x, (idx, idx))
    raise ValueError("diag expects a 1-D or 2-D tensor")


def trace(x: Any) -> Tensor:
    return sum(diag(x))


def outer(a: Any, b: Any) -> Tensor:
    a, b = binary_args(a, b)
    return reshape(a, (-1, 1)) * reshape(b, (1, -1))


# --------------------------------------------------------------------------- #
# indexing
# --------------------------------------------------------------------------- #
def getitem(x: Tensor, index: Any) -> Tensor:
    spec, tensors = encode_index(index)
    return I.GetItem.apply(x, *tensors, spec=spec)


def _lookup(table: Any, ids: Any) -> Tensor:
    """``table[ids]`` for ids that count from 0: negative ones raise ``IndexError``."""
    return I.GetItem.apply(as_tensor(table), ids, spec=(("t", 0),), lookup=True)


def take_along_axis(x: Any, indices: Any, axis: int) -> Tensor:
    x = to_tensor(x)
    idx = to_tensor(indices)
    return I.TakeAlongAxis.apply(x, idx, axis=norm_dim(axis, x.ndim))


def gather(x: Any, axis: int, index: Any) -> Tensor:
    """PyTorch argument order for :func:`take_along_axis`."""
    return take_along_axis(x, index, axis)


def index_select(x: Any, axis: int, index: Any) -> Tensor:
    x = to_tensor(x)
    axis = norm_dim(axis, x.ndim)
    return getitem(x, (slice(None),) * axis + (to_tensor(index),))


def take(x: Any, indices: Any, axis: Optional[int] = None) -> Tensor:
    x = to_tensor(x)
    if axis is None:
        return getitem(flatten(x), to_tensor(indices))
    return index_select(x, axis, indices)


def scatter_add(x: Any, axis: int, index: Any, src: Any) -> Tensor:
    """``out = x.copy(); out[..., index[i], ...] += src[i]`` along ``axis`` (PyTorch semantics)."""
    x = to_tensor(x)
    axis = norm_dim(axis, x.ndim)
    contrib = I.ScatterAddAlongAxis.apply(to_tensor(src), to_tensor(index), shape=x.shape, axis=axis)
    return x + contrib


def index_update(x: Tensor, index: Any, value: Any, mode: str = "set") -> Tensor:
    spec, tensors = encode_index(index)
    return I.IndexUpdate.apply(x, scalar_like(value, x), *tensors, spec=spec, mode=mode)


def one_hot(indices: Any, num_classes: int, dtype: Any = None) -> Tensor:
    idx = to_tensor(indices)
    classes = arange(int(num_classes))
    return cast(equal(expand_dims(idx, -1), classes), _float_dtype(dtype))


def nonzero(x: Any) -> tuple[Tensor, ...]:
    """Eager-only: indices of non-zero entries (data-dependent shape)."""
    arr = to_tensor(x).numpy()
    return tuple(_make(i) for i in np.nonzero(arr))


# --------------------------------------------------------------------------- #
# linear algebra
# --------------------------------------------------------------------------- #
def matmul(a: Any, b: Any) -> Tensor:
    return L.MatMul.apply(to_tensor(a), to_tensor(b))


mm = bmm = matmul


def dot(a: Any, b: Any) -> Tensor:
    a, b = to_tensor(a), to_tensor(b)
    if a.ndim == 0 or b.ndim == 0:
        return mul(a, b)
    if a.ndim > 2 or b.ndim > 2:
        raise NotImplementedError("dot supports up to 2-D operands; use matmul or einsum")
    return matmul(a, b)


def inner(a: Any, b: Any) -> Tensor:
    return sum(mul(a, b), axis=-1)


def linear(x: Any, weight: Tensor, bias: Optional[Tensor] = None) -> Tensor:
    """``x @ weight.T + bias`` as one fused primitive."""
    x = to_tensor(x)
    if bias is None:
        return L.Linear.apply(x, weight)
    return L.Linear.apply(x, weight, bias)


_LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def einsum(subscripts: str, *operands: Any) -> Tensor:
    ops = [to_tensor(o) for o in operands]
    subs = subscripts.replace(" ", "")
    if "->" in subs:
        lhs, out = subs.split("->")
    else:
        lhs, out = subs, None
    in_subs = lhs.split(",")
    if len(in_subs) != len(ops):
        raise ValueError("einsum: number of subscripts does not match number of operands")
    if "..." in subs:
        used = set(c for c in subs if c.isalpha())
        free = [c for c in _LETTERS if c not in used]
        max_ell = 0
        new_in = []
        for s, o in zip(in_subs, ops):
            if "..." in s:
                n_ell = o.ndim - (len(s) - 3)
                max_ell = _b.max(max_ell, n_ell)
                letters = "".join(free[max_ell - n_ell + i] for i in range(n_ell)) if n_ell else ""
                s = s.replace("...", letters)
            new_in.append(s)
        ell = "".join(free[:max_ell])
        in_subs = new_in
        if out is not None:
            out = out.replace("...", ell)
        else:
            out = ell + "".join(sorted(c for c in set("".join(in_subs)) if "".join(in_subs).count(c) == 1
                                       and c not in ell))
    if out is None:
        joined = "".join(in_subs)
        out = "".join(sorted(c for c in set(joined) if joined.count(c) == 1))
    return L.Einsum.apply(*ops, subscripts=",".join(in_subs) + "->" + out)


def tensordot(a: Any, b: Any, axes: Any = 2) -> Tensor:
    a, b = to_tensor(a), to_tensor(b)
    if isinstance(axes, (int, np.integer)):
        ax_a = list(range(a.ndim - int(axes), a.ndim))
        ax_b = list(range(int(axes)))
    else:
        ax_a, ax_b = axes
        ax_a = [ax_a] if isinstance(ax_a, int) else list(ax_a)
        ax_b = [ax_b] if isinstance(ax_b, int) else list(ax_b)
        ax_a = [norm_dim(i, a.ndim) for i in ax_a]
        ax_b = [norm_dim(i, b.ndim) for i in ax_b]
    letters = iter(_LETTERS)
    sa = [next(letters) for _ in range(a.ndim)]
    sb = [next(letters) for _ in range(b.ndim)]
    for i, j in zip(ax_a, ax_b):
        sb[j] = sa[i]
    out = [c for i, c in enumerate(sa) if i not in ax_a] + [c for j, c in enumerate(sb) if j not in ax_b]
    return einsum("".join(sa) + "," + "".join(sb) + "->" + "".join(out), a, b)


import types as _types  # noqa: E402

__all__ = [
    _n for _n, _v in list(globals().items())
    if not _n.startswith("_")
    and not isinstance(_v, _types.ModuleType)
    and _n not in {"annotations", "Any", "Optional", "Sequence"}
]
