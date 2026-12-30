"""Element-wise primitives (unary, binary, comparison, casting)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .. import backend as _backend
from .._tensor import Function, _make
from ._helpers import first_order_backward, unbroadcast, xp_of

_SQRT2 = math.sqrt(2.0)
_INV_SQRT2 = 1.0 / _SQRT2
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)

# SciPy gives an exact, vectorised float64 erf when it is installed. It is imported on first use, not
# with axyvora: ``scipy.special`` takes about 0.2 s to import, more than the rest of ``import axyvora``.
_NOT_LOADED: Any = object()
_scipy_erf: Any = _NOT_LOADED  # the function, None without SciPy (or set to None to force the fallback)


def _get_scipy_erf() -> Any:
    """SciPy's ``erf`` ufunc, or ``None`` when SciPy is not installed (imported once, on first use)."""
    global _scipy_erf
    if _scipy_erf is _NOT_LOADED:
        try:
            from scipy.special import erf  # type: ignore
        except Exception:  # pragma: no cover - depends on the environment
            erf = None
        _scipy_erf = erf
    return _scipy_erf


# Abramowitz & Stegun 7.1.26: erfc(z) ~ t * P(t) * exp(-z^2), t = 1 / (1 + p z), |error| < 1.5e-7.
# PyTorch's vectorised CPU kernels use the same formula for float32.
_AS_P = 0.3275911
_AS_COEFFS = (1.061405429, -1.453152027, 1.421413741, -0.284496736, 0.254829592)


def _as_poly(xp: Any, t: Any) -> Any:
    """``t * P(t)`` of A&S 7.1.26 (Horner, in place; ``t`` is left untouched)."""
    poly = t * _AS_COEFFS[0]
    for c in _AS_COEFFS[1:]:
        poly += c
        poly *= t
    return poly


def erf_array(x: Any) -> Any:
    """Vectorised error function.

    float64 uses SciPy when it is installed (exact to double precision), otherwise the
    Chebyshev-fitted ``erfc`` from *Numerical Recipes* (fractional error < 1.2e-7). Lower
    precisions use Abramowitz & Stegun 7.1.26 (absolute error < 1.5e-7, the formula PyTorch's
    vectorised CPU kernels use) evaluated in float32 with in-place NumPy kernels: SciPy's
    float32 ``erf`` is a scalar loop, several times slower than these SIMD passes.
    """
    xp = xp_of(x)
    if x.dtype.kind != "f":
        x = x.astype(np.float64)
    if x.dtype == np.float64:
        if type(x) is np.ndarray and _get_scipy_erf() is not None:
            return _scipy_erf(x)
        z = xp.abs(x)
        t = 1.0 / (1.0 + 0.5 * z)
        poly = t * 0.17087277
        for c in (-0.82215223, 1.48851587, -1.13520398, 0.27886807, -0.18628806, 0.09678418, 0.37409196,
                  1.00002368):
            poly += c
            poly *= t
        poly += -1.26551223
        z *= z
        poly -= z
        xp.exp(poly, out=poly)
        poly *= t  # erfc(|x|)
        xp.subtract(1.0, poly, out=poly)
        return xp.copysign(poly, x)
    dtype = x.dtype
    if dtype != np.float32:  # float16 and friends: compute in float32, round once at the end
        x = x.astype(np.float32)
    a = xp.abs(x)
    t = a * _AS_P
    t += 1.0
    xp.reciprocal(t, out=t)
    poly = _as_poly(xp, t)
    a *= a
    xp.negative(a, out=a)
    xp.exp(a, out=a)
    poly *= a  # erfc(|x|)
    xp.subtract(1.0, poly, out=poly)
    xp.copysign(poly, x, out=poly)
    return poly if dtype == np.float32 else poly.astype(dtype)


def stable_sigmoid(x: Any) -> Any:
    """Overflow-free logistic function via ``0.5 * (1 + tanh(x / 2))``."""
    xp = xp_of(x)
    out = x * 0.5
    xp.tanh(out, out=out)
    out += 1.0
    out *= 0.5
    return out


def _zeros_like(g: Any) -> Any:
    from . import creation

    return creation.full_like(g, 0)


# --------------------------------------------------------------------------- #
# arithmetic
# --------------------------------------------------------------------------- #
class Neg(Function):
    @staticmethod
    def forward(ctx, x):
        return -x

    @staticmethod
    def backward(ctx, g):
        return (-g,)


class Add(Function):
    @staticmethod
    def forward(ctx, a, b):
        return a + b

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.parents
        return unbroadcast(g, a.shape), unbroadcast(g, b.shape)


class Sub(Function):
    @staticmethod
    def forward(ctx, a, b):
        return a - b

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.parents
        return unbroadcast(g, a.shape), unbroadcast(-g, b.shape)


class Mul(Function):
    @staticmethod
    def forward(ctx, a, b):
        return a * b

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.inputs
        ga = unbroadcast(g * b, a.shape) if a.requires_grad else None
        gb = unbroadcast(g * a, b.shape) if b.requires_grad else None
        return ga, gb


class Div(Function):
    @staticmethod
    def forward(ctx, a, b):
        return a / b

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.inputs
        ga = unbroadcast(g / b, a.shape) if a.requires_grad else None
        gb = unbroadcast(-g * ctx.output / b, b.shape) if b.requires_grad else None
        return ga, gb


class Pow(Function):
    """``a ** b`` with a tensor exponent."""

    @staticmethod
    def forward(ctx, a, b):
        return a ** b

    @staticmethod
    def backward(ctx, g):
        from . import where

        a, b = ctx.inputs
        ga = gb = None
        if a.requires_grad:
            ga = unbroadcast(g * b * a ** (b - 1), a.shape)
        if b.requires_grad:
            pos = a > 0
            log_a = where(pos, where(pos, a, 1.0).log(), 0.0)
            gb = unbroadcast(g * ctx.output * log_a, b.shape)
        return ga, gb


class PowScalar(Function):
    """``x ** exponent`` with a constant (Python number) exponent."""

    @staticmethod
    def forward(ctx, x, exponent):
        return x ** exponent

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.inputs
        e = ctx.attrs["exponent"]
        if e == 0:
            return (_zeros_like(g),)
        if e == 1:
            return (g,)
        if e == 2:
            return (g * x * 2.0,)
        return (g * e * PowScalar.apply(x, exponent=e - 1),)


class FloorDivide(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, a, b):
        return a // b


class Remainder(Function):
    @staticmethod
    def forward(ctx, a, b):
        return xp_of(a).mod(a, b)

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.inputs
        ga = unbroadcast(g, a.shape) if a.requires_grad else None
        gb = unbroadcast(-(g * (a / b).floor()), b.shape) if b.requires_grad else None
        return ga, gb


class Maximum(Function):
    @staticmethod
    def forward(ctx, a, b):
        return xp_of(a).maximum(a, b)

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.inputs
        mask = (a > b).astype(g.dtype) + (a == b).astype(g.dtype) * 0.5
        return unbroadcast(g * mask, a.shape), unbroadcast(g * (1.0 - mask), b.shape)


class Minimum(Function):
    @staticmethod
    def forward(ctx, a, b):
        return xp_of(a).minimum(a, b)

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.inputs
        mask = (a < b).astype(g.dtype) + (a == b).astype(g.dtype) * 0.5
        return unbroadcast(g * mask, a.shape), unbroadcast(g * (1.0 - mask), b.shape)


class Where(Function):
    """``where(cond, a, b)``; ``cond`` is a non-differentiable input."""

    @staticmethod
    def forward(ctx, cond, a, b):
        return xp_of(a).where(cond, a, b)

    @staticmethod
    def backward(ctx, g):
        from . import where

        cond, a, b = ctx.parents
        ga = unbroadcast(where(cond, g, 0.0), a.shape) if a.requires_grad else None
        gb = unbroadcast(where(cond, 0.0, g), b.shape) if b.requires_grad else None
        return None, ga, gb


# --------------------------------------------------------------------------- #
# unary math
# --------------------------------------------------------------------------- #
class Exp(Function):
    @staticmethod
    def forward(ctx, x):
        return xp_of(x).exp(x)

    @staticmethod
    def backward(ctx, g):
        return (g * ctx.output,)


class Log(Function):
    @staticmethod
    def forward(ctx, x):
        return xp_of(x).log(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.inputs
        return (g / x,)


class Log1p(Function):
    @staticmethod
    def forward(ctx, x):
        return xp_of(x).log1p(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.inputs
        return (g / (x + 1.0),)


class Expm1(Function):
    @staticmethod
    def forward(ctx, x):
        return xp_of(x).expm1(x)

    @staticmethod
    def backward(ctx, g):
        return (g * (ctx.output + 1.0),)


class Sqrt(Function):
    @staticmethod
    def forward(ctx, x):
        return xp_of(x).sqrt(x)

    @staticmethod
    def backward(ctx, g):
        return (g * 0.5 / ctx.output,)


class RootOfSquares(Sqrt, register=False):
    """``sqrt`` as the last step of a norm or standard deviation, whose gradient is 0 where the result is 0.

    The chain rule alone gives inf * 0 = NaN there, for one all-zero row of a batch. PyTorch does the same."""

    @staticmethod
    def backward(ctx, g):
        from . import where

        out = ctx.output
        return (g * 0.5 / where(out == 0, math.inf, out),)


class Sin(Function):
    @staticmethod
    def forward(ctx, x):
        return xp_of(x).sin(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.inputs
        return (g * x.cos(),)


class Cos(Function):
    @staticmethod
    def forward(ctx, x):
        return xp_of(x).cos(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.inputs
        return (-(g * x.sin()),)


class Tan(Function):
    @staticmethod
    def forward(ctx, x):
        return xp_of(x).tan(x)

    @staticmethod
    def backward(ctx, g):
        out = ctx.output
        return (g * (1.0 + out * out),)


class Arctan(Function):
    @staticmethod
    def forward(ctx, x):
        return xp_of(x).arctan(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.inputs
        return (g / (1.0 + x * x),)


class Tanh(Function):
    @staticmethod
    def forward(ctx, x):
        return xp_of(x).tanh(x)

    @staticmethod
    def backward(ctx, g):
        out = ctx.output
        return (g * (1.0 - out * out),)


class Sigmoid(Function):
    @staticmethod
    def forward(ctx, x):
        return stable_sigmoid(x)

    @staticmethod
    def backward(ctx, g):
        out = ctx.output
        return (g * out * (1.0 - out),)


class LogSigmoid(Function):
    @staticmethod
    def forward(ctx, x):
        xp = xp_of(x)
        return xp.minimum(x, 0) - xp.log1p(xp.exp(-xp.abs(x)))

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.inputs
        return (g * (-x).sigmoid(),)


class Relu(Function):
    @staticmethod
    def forward(ctx, x):
        return xp_of(x).maximum(x, 0)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.parents
        return (ReluBackward.apply(g, x),)


class ReluBackward(Function):
    @staticmethod
    def forward(ctx, g, x):
        return g * (x > 0)

    @staticmethod
    def backward(ctx, gg):
        _, x = ctx.parents
        return ReluBackward.apply(gg, x), None


class LeakyRelu(Function):
    @staticmethod
    def forward(ctx, x, negative_slope):
        return xp_of(x).where(x > 0, x, x * negative_slope)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.parents
        return (LeakyReluBackward.apply(g, x, negative_slope=ctx.attrs["negative_slope"]),)


class LeakyReluBackward(Function):
    @staticmethod
    def forward(ctx, g, x, negative_slope):
        return xp_of(g).where(x > 0, g, g * negative_slope)

    @staticmethod
    def backward(ctx, gg):
        _, x = ctx.parents
        return LeakyReluBackward.apply(gg, x, negative_slope=ctx.attrs["negative_slope"]), None


class Elu(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        xp = xp_of(x)
        return xp.where(x > 0, x, alpha * xp.expm1(xp.minimum(x, 0)))

    @staticmethod
    def backward(ctx, g):
        from . import where

        (x,) = ctx.inputs
        return (where(x > 0, g, g * (ctx.output + ctx.attrs["alpha"])),)


def _gelu_exact(x: Any, want_grad: bool) -> tuple[Any, Any]:
    """``(GELU(x), GELU'(x) or None)`` for the exact (erf) GELU.

    For float32 (and lower precisions, computed in float32) the CDF uses A&S 7.1.26 on
    ``|x| / sqrt(2)``, whose ``exp(-x^2 / 2)`` is also the Gaussian density: value and derivative
    cost one transcendental pass between them (the previous kernels needed three).
    """
    xp = xp_of(x)
    if x.dtype.kind != "f" or x.dtype == np.float64:
        cdf = erf_array(x * _INV_SQRT2)
        cdf += 1.0
        cdf *= 0.5
        out = x * cdf
        if not want_grad:
            return out, None
        pdf = x * x
        pdf *= -0.5
        xp.exp(pdf, out=pdf)
        pdf *= _INV_SQRT_2PI * x
        cdf += pdf
        return out, cdf
    dtype = x.dtype
    xf = x if dtype == np.float32 else x.astype(np.float32)
    e = xp.abs(xf)
    t = e * (_AS_P * _INV_SQRT2)
    t += 1.0
    xp.reciprocal(t, out=t)
    cdf = _as_poly(xp, t)  # erfc(|x| / sqrt2) = cdf * exp(-x^2 / 2)
    xp.multiply(xf, xf, out=e)
    e *= -0.5
    xp.exp(e, out=e)
    cdf *= e
    cdf *= 0.5  # Phi(-|x|)
    xp.subtract(0.5, cdf, out=cdf)
    xp.copysign(cdf, xf, out=cdf)
    cdf += 0.5  # Phi(x)
    out = xf * cdf
    if dtype != np.float32:
        out = out.astype(dtype)
    if not want_grad:
        return out, None
    e *= _INV_SQRT_2PI
    e *= xf
    e += cdf  # Phi(x) + x phi(x)
    return out, (e if dtype == np.float32 else e.astype(dtype))


def _gelu_grad_array(x: Any, approximate: str) -> Any:
    """d/dx GELU(x) as one fused array expression."""
    xp = xp_of(x)
    if approximate == "tanh":
        x2 = x * x
        t = xp.tanh(_SQRT_2_OVER_PI * (x + 0.044715 * x2 * x))
        return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * (_SQRT_2_OVER_PI * (1.0 + 0.134145 * x2))
    return _gelu_exact(x, True)[1]


class Gelu(Function):
    """GELU; ``approximate`` is ``"none"`` (exact, erf based) or ``"tanh"``.

    When the output is part of an autograd graph, the forward pass also keeps ``GELU'(x)`` (it
    shares the forward's transcendental work), so a first-order backward is one multiply.
    """

    @staticmethod
    def forward(ctx, x, approximate):
        xp = xp_of(x)
        if approximate == "tanh":
            inner = _SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)
            return 0.5 * x * (1.0 + xp.tanh(inner))
        if getattr(ctx, "requires_grad", False):
            out, d = _gelu_exact(x, True)
            ctx.save_for_backward(d)
            return out
        return _gelu_exact(x, False)[0]

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.parents
        saved = ctx.__dict__.get("saved")
        if saved and first_order_backward():
            return (_make(g.data * saved[0]),)
        return (GeluBackward.apply(g, x, approximate=ctx.attrs["approximate"]),)


class GeluBackward(Function):
    """``g * gelu'(x)`` fused; differentiable again (second derivative in tensor ops)."""

    @staticmethod
    def forward(ctx, g, x, approximate):
        return g * _gelu_grad_array(x, approximate)

    @staticmethod
    def backward(ctx, gg):
        g, x = ctx.inputs
        approx = ctx.attrs["approximate"]
        d_g = GeluBackward.apply(gg, x, approximate=approx) if g.requires_grad else None
        d_x = None
        if x.requires_grad:
            if approx == "tanh":
                x2 = x * x
                t = (_SQRT_2_OVER_PI * (x + 0.044715 * x2 * x)).tanh()
                u1 = _SQRT_2_OVER_PI * (1.0 + 0.134145 * x2)
                u2 = _SQRT_2_OVER_PI * 0.26829 * x
                sech2 = 1.0 - t * t
                second = sech2 * u1 + 0.5 * x * sech2 * (u2 - 2.0 * t * u1 * u1)
            else:
                pdf = (x * x * -0.5).exp() * _INV_SQRT_2PI
                second = pdf * (2.0 - x * x)
            d_x = gg * g * second
        return d_g, d_x


class Silu(Function):
    @staticmethod
    def forward(ctx, x):
        return x * stable_sigmoid(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.inputs
        s = x.sigmoid()
        return (g * s * (1.0 + x * (1.0 - s)),)


class Softplus(Function):
    @staticmethod
    def forward(ctx, x, beta, threshold):
        xp = xp_of(x)
        bx = x * beta
        return xp.where(bx > threshold, x, xp.logaddexp(0, bx) / beta).astype(x.dtype, copy=False)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.inputs
        return (g * (x * ctx.attrs["beta"]).sigmoid(),)


class Abs(Function):
    @staticmethod
    def forward(ctx, x):
        return xp_of(x).abs(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.inputs
        return (g * x.sign(),)


class Sign(Function):
    @staticmethod
    def forward(ctx, x):
        return xp_of(x).sign(x)

    @staticmethod
    def backward(ctx, g):
        return (_zeros_like(g),)


class Floor(Function):
    @staticmethod
    def forward(ctx, x):
        return xp_of(x).floor(x)

    @staticmethod
    def backward(ctx, g):
        return (_zeros_like(g),)


class Ceil(Function):
    @staticmethod
    def forward(ctx, x):
        return xp_of(x).ceil(x)

    @staticmethod
    def backward(ctx, g):
        return (_zeros_like(g),)


class Round(Function):
    @staticmethod
    def forward(ctx, x, decimals):
        return xp_of(x).round(x, decimals)

    @staticmethod
    def backward(ctx, g):
        return (_zeros_like(g),)


class Clip(Function):
    @staticmethod
    def forward(ctx, x, min, max):  # noqa: A002
        return xp_of(x).clip(x, min, max)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.parents
        return (ClipBackward.apply(g, x, min=ctx.attrs["min"], max=ctx.attrs["max"]),)


class ClipBackward(Function):
    @staticmethod
    def forward(ctx, g, x, min, max):  # noqa: A002
        mask = None
        if min is not None:
            mask = x >= min
        if max is not None:
            mask = (x <= max) if mask is None else (mask & (x <= max))
        return g if mask is None else g * mask

    @staticmethod
    def backward(ctx, gg):
        _, x = ctx.parents
        return ClipBackward.apply(gg, x, min=ctx.attrs["min"], max=ctx.attrs["max"]), None


class Erf(Function):
    @staticmethod
    def forward(ctx, x):
        return erf_array(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.inputs
        return (g * (x * x * -1.0).exp() * _TWO_OVER_SQRT_PI,)


class Reciprocal(Function):
    @staticmethod
    def forward(ctx, x):
        return 1.0 / x

    @staticmethod
    def backward(ctx, g):
        out = ctx.output
        return (-(g * out * out),)


# --------------------------------------------------------------------------- #
# identity-like ops
# --------------------------------------------------------------------------- #
class Identity(Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, g):
        return (g,)


class StopGradient(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, x):
        return x


class Copy(Function):
    @staticmethod
    def forward(ctx, x):
        return x.copy()

    @staticmethod
    def backward(ctx, g):
        return (g,)


class Cast(Function):
    """Differentiable cast between floating dtypes."""

    @staticmethod
    def forward(ctx, x, dtype):
        return x.astype(dtype)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.parents
        return (Cast.apply(g, dtype=x.dtype),)


class CastNoGrad(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, x, dtype):
        return x.astype(dtype)


class ToDevice(Function):
    @staticmethod
    def forward(ctx, x, device):
        return _backend.to_device(x, device)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.parents
        return (ToDevice.apply(g, device=str(x.device)),)


# --------------------------------------------------------------------------- #
# comparisons and logic (non differentiable)
# --------------------------------------------------------------------------- #
def _cmp(name: str, fn: Any) -> type:
    def forward(ctx, a, b):
        return fn(a, b)

    cls = type(name, (Function,), {
        "differentiable": False,
        "forward": staticmethod(forward),
        "__module__": __name__,
    })
    return cls


Equal = _cmp("Equal", lambda a, b: a == b)
NotEqual = _cmp("NotEqual", lambda a, b: a != b)
Less = _cmp("Less", lambda a, b: a < b)
LessEqual = _cmp("LessEqual", lambda a, b: a <= b)
Greater = _cmp("Greater", lambda a, b: a > b)
GreaterEqual = _cmp("GreaterEqual", lambda a, b: a >= b)
LogicalAnd = _cmp("LogicalAnd", lambda a, b: xp_of(a).logical_and(a, b))
LogicalOr = _cmp("LogicalOr", lambda a, b: xp_of(a).logical_or(a, b))
LogicalXor = _cmp("LogicalXor", lambda a, b: xp_of(a).logical_xor(a, b))


class LogicalNot(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, x):
        return xp_of(x).logical_not(x)


class IsNan(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, x):
        return xp_of(x).isnan(x)


class IsInf(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, x):
        return xp_of(x).isinf(x)


class IsFinite(Function):
    differentiable = False

    @staticmethod
    def forward(ctx, x):
        return xp_of(x).isfinite(x)


class NanToNum(Function):
    @staticmethod
    def forward(ctx, x, nan, posinf, neginf):
        return xp_of(x).nan_to_num(x, nan=nan, posinf=posinf, neginf=neginf)

    @staticmethod
    def backward(ctx, g):
        from . import where

        (x,) = ctx.inputs
        return (where(x.isfinite(), g, 0.0),)
