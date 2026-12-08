"""Training utilities: gradient clipping, parameter <-> vector conversion, weight and spectral norm."""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Union

import numpy as np

from .._state import no_grad
from .._tensor import Parameter, Tensor, _make

__all__ = ["clip_grad_norm_", "clip_grad_value_", "parameters_to_vector", "vector_to_parameters",
           "grad_norm", "weight_norm", "remove_weight_norm", "spectral_norm", "remove_spectral_norm"]

Params = Union[Tensor, Iterable[Tensor]]


def _params(parameters: Params) -> list[Tensor]:
    if isinstance(parameters, Tensor):
        return [parameters]
    return [p for p in parameters if p.grad is not None]


def grad_norm(parameters: Params, norm_type: float = 2.0) -> float:
    """Global norm of all gradients (without modifying them)."""
    ps = _params(parameters)
    if not ps:
        return 0.0
    if norm_type == math.inf:
        return float(max(np.abs(p.grad.data).max() for p in ps))
    total = sum(float((np.abs(p.grad.data.astype(np.float64)) ** norm_type).sum()) for p in ps)
    return total ** (1.0 / norm_type)


def clip_grad_norm_(parameters: Params, max_norm: float, norm_type: float = 2.0,
                    error_if_nonfinite: bool = False) -> Tensor:
    """Rescale gradients so their global norm is at most ``max_norm``. Returns the original norm."""
    ps = _params(parameters)
    total = grad_norm(ps, norm_type)
    if error_if_nonfinite and not math.isfinite(total):
        raise RuntimeError(f"the total norm of order {norm_type} for gradients is non-finite")
    coef = max_norm / (total + 1e-6)
    if coef < 1.0:
        with no_grad():
            for p in ps:
                p.grad.data = p.grad.data * coef
    return _make(np.asarray(total, dtype=np.float32))


def clip_grad_value_(parameters: Params, clip_value: float) -> None:
    for p in _params(parameters):
        p.grad.data = np.clip(p.grad.data, -clip_value, clip_value)


def parameters_to_vector(parameters: Iterable[Tensor]) -> Tensor:
    return _make(np.concatenate([p.data.reshape(-1) for p in parameters]))


def vector_to_parameters(vec: Tensor, parameters: Iterable[Tensor]) -> None:
    arr = vec.data
    pos = 0
    with no_grad():
        for p in parameters:
            n = p.numel()
            p.copy_(arr[pos:pos + n].reshape(p.shape))
            pos += n


# --------------------------------------------------------------------------- #
# weight reparametrisations
# --------------------------------------------------------------------------- #
def _other_axes(ndim: int, dim: Optional[int]) -> tuple:
    if dim is None:
        return tuple(range(ndim))
    d = dim % ndim if ndim else 0
    return tuple(i for i in range(ndim) if i != d)


class _WeightNorm:
    """Forward pre-hook: ``weight = g * v / ||v||`` (a class, so modules stay picklable)."""

    def __init__(self, name: str, dim: Optional[int]) -> None:
        self.name, self.dim = name, dim

    def compute(self, module: Any) -> Tensor:
        g = getattr(module, self.name + "_g")
        v = getattr(module, self.name + "_v")
        norm = (v * v).sum(axis=_other_axes(v.ndim, self.dim), keepdims=True).sqrt()
        return v * (g / norm)

    def __call__(self, module: Any, inputs: Any) -> None:
        module.__dict__[self.name] = self.compute(module)


class _Detach:
    """Forward hook: after the pass, keep a detached copy of the computed weight on the module.

    The pass itself used the attached one, so gradients are unaffected; keeping only a detached
    tensor lets the module be deep-copied and pickled after a forward pass.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    def __call__(self, module: Any, inputs: Any, output: Any) -> None:
        w = module.__dict__.get(self.name)
        if isinstance(w, Tensor) and w._ctx is not None:
            module.__dict__[self.name] = w.detach()


def _install(module: Any, name: str, fn: Any) -> None:
    module.__dict__["_reparam_hooks"][name] = (fn, module.register_forward_pre_hook(fn),
                                              module.register_forward_hook(_Detach(name)))
    with no_grad():
        module.__dict__[name] = fn.compute(module)


def weight_norm(module: Any, name: str = "weight", dim: Optional[int] = 0) -> Any:
    """Reparametrise ``module.<name>`` as magnitude ``<name>_g`` times direction ``<name>_v`` (Salimans & Kingma, 2016).

    ``dim`` is the axis that keeps one magnitude per slice (0: one per output unit; ``None``: one
    for the whole tensor). The weight is recomputed before every forward pass, so gradients reach
    ``g`` and ``v``. :func:`remove_weight_norm` folds it back into a plain parameter.
    """
    hooks = module.__dict__.setdefault("_reparam_hooks", {})
    if name in hooks:
        raise RuntimeError(f"{name!r} of this module is already reparametrised")
    w = module._parameters.get(name)
    if w is None:
        raise ValueError(f"module has no parameter {name!r}")
    data = w.data
    axes = _other_axes(data.ndim, dim)
    g = np.sqrt((data.astype(np.float64) ** 2).sum(axis=axes, keepdims=True)).astype(data.dtype)
    del module._parameters[name]
    module.register_parameter(name + "_g", Parameter(g))
    module.register_parameter(name + "_v", Parameter(data.copy()))
    _install(module, name, _WeightNorm(name, dim))
    return module


def remove_weight_norm(module: Any, name: str = "weight") -> Any:
    """Fold ``g * v / ||v||`` back into a single parameter ``name``."""
    return _remove(module, name, _WeightNorm, (name + "_g", name + "_v"), ())


class _SpectralNorm:
    """Forward pre-hook: ``weight = weight_orig / sigma`` with ``sigma`` from power iteration."""

    def __init__(self, name: str, n_power_iterations: int, eps: float, dim: int) -> None:
        self.name, self.n, self.eps, self.dim = name, int(n_power_iterations), float(eps), int(dim)

    def matrix(self, w: Any) -> Any:
        x = w if self.dim == 0 else (w.moveaxis(self.dim, 0) if isinstance(w, Tensor) else np.moveaxis(w, self.dim, 0))
        return x.reshape(x.shape[0], -1)

    def power_iteration(self, module: Any, steps: int) -> None:
        mat = self.matrix(getattr(module, self.name + "_orig").data).astype(np.float64)
        u = getattr(module, self.name + "_u")
        v = getattr(module, self.name + "_v")
        uu, vv = u.data.astype(np.float64), v.data.astype(np.float64)
        for _ in range(steps):
            vv = mat.T @ uu
            vv /= max(np.linalg.norm(vv), self.eps)
            uu = mat @ vv
            uu /= max(np.linalg.norm(uu), self.eps)
        u.data[...] = uu
        v.data[...] = vv

    def compute(self, module: Any) -> Tensor:
        w = getattr(module, self.name + "_orig")
        u = getattr(module, self.name + "_u").detach()
        v = getattr(module, self.name + "_v").detach()
        sigma = (u * (self.matrix(w) @ v)).sum()  # differentiable in w; u and v are constants
        return w / sigma

    def __call__(self, module: Any, inputs: Any) -> None:
        if module.training and self.n > 0:
            self.power_iteration(module, self.n)
        module.__dict__[self.name] = self.compute(module)


def spectral_norm(module: Any, name: str = "weight", n_power_iterations: int = 1, eps: float = 1e-12,
                  dim: Optional[int] = None) -> Any:
    """Divide ``module.<name>`` by its largest singular value (Miyato et al., 2018).

    The singular value is estimated by power iteration. Each training-mode forward pass runs
    ``n_power_iterations`` steps (15 run at registration), and eval mode reuses the stored
    vectors ``<name>_u`` and ``<name>_v``. ``dim`` is the output axis (default 0; 1 for transposed
    convolutions). The trainable weight is ``<name>_orig``.
    """
    hooks = module.__dict__.setdefault("_reparam_hooks", {})
    if name in hooks:
        raise RuntimeError(f"{name!r} of this module is already reparametrised")
    w = module._parameters.get(name)
    if w is None:
        raise ValueError(f"module has no parameter {name!r}")
    if dim is None:
        dim = 1 if type(module).__name__.startswith("ConvTranspose") else 0
    fn = _SpectralNorm(name, n_power_iterations, eps, dim)
    mat = fn.matrix(w.data)
    rng = np.random.default_rng(0)
    u0 = rng.standard_normal(mat.shape[0])
    v0 = rng.standard_normal(mat.shape[1])
    del module._parameters[name]
    module.register_parameter(name + "_orig", Parameter(w.data.copy()))
    module.register_buffer(name + "_u", _make((u0 / np.linalg.norm(u0)).astype(w.dtype)))
    module.register_buffer(name + "_v", _make((v0 / np.linalg.norm(v0)).astype(w.dtype)))
    fn.power_iteration(module, 15)
    _install(module, name, fn)
    return module


def remove_spectral_norm(module: Any, name: str = "weight") -> Any:
    """Replace the reparametrisation with a plain parameter holding the current normalised weight."""
    return _remove(module, name, _SpectralNorm, (name + "_orig",), (name + "_u", name + "_v"))


def _remove(module: Any, name: str, kind: type, params: tuple, buffers: tuple) -> Any:
    hooks = module.__dict__.get("_reparam_hooks", {})
    entry = hooks.get(name)
    if entry is None or not isinstance(entry[0], kind):
        raise ValueError(f"{kind.__name__[1:]} is not applied to {name!r} of this module")
    fn, pre, post = entry
    with no_grad():
        w = fn.compute(module).data.copy()
    pre.remove()
    post.remove()
    del hooks[name]
    for p in params:
        del module._parameters[p]
    for b in buffers:
        del module._buffers[b]
    module.__dict__.pop(name, None)
    module.register_parameter(name, Parameter(w))
    return module
