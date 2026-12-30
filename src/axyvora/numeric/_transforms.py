"""Function transforms over backends: ``grad``, ``value_and_grad``, ``jit`` and ``vmap``.

The engine follows the arrays a function is called with:

========================  ==========================================  =================================
inputs                    grad / value_and_grad                       jit
========================  ==========================================  =================================
JAX arrays                ``jax.grad`` / ``jax.value_and_grad``         ``jax.jit``
NumPy arrays, numbers     Axyvora autograd (inputs wrapped without a    ``numba.njit`` when Numba is
                          copy, gradients returned as NumPy arrays)     installed, else the plain function
Axyvora tensors           ``axyvora.func.grad``                         ``axyvora.jit``
========================  ==========================================  =================================

A differentiated function must compute with the namespace of its inputs, which is what
:func:`axyvora.numeric.array_namespace` returns (``jax.numpy`` for JAX arrays, ``axyvora`` for the
tensors Axyvora autograd passes in). NumPy functions refuse tensors (``np.sin(tensor)`` raises a
``TypeError``), so a missing namespace fails loudly instead of silently dropping gradients.
"""

from __future__ import annotations

import functools
import threading
import warnings
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

from ._base import UnsupportedOperation
from ._detect import family_of
from ._registry import NumericFallbackWarning, get_backend

__all__ = ["grad", "value_and_grad", "jit", "vmap"]

ArgNums = Union[int, Sequence[int]]


def _nums(argnums: ArgNums) -> tuple:
    return (argnums,) if isinstance(argnums, int) else tuple(argnums)


def _engine(backend: Optional[str], values: Sequence[Any]) -> str:
    if backend is not None:
        if backend == "axyvora":
            return backend
        return get_backend(backend).family if backend != "jax" else "jax"
    return family_of(*values) or "numpy"


def _to_numpy_tree(value: Any) -> Any:
    import axyvora as ax

    if isinstance(value, ax.Tensor):
        arr = value.detach().numpy()
        return arr[()] if arr.ndim == 0 else arr
    if isinstance(value, tuple):
        return tuple(_to_numpy_tree(v) for v in value)
    if isinstance(value, list):
        return [_to_numpy_tree(v) for v in value]
    if isinstance(value, dict):
        return {k: _to_numpy_tree(v) for k, v in value.items()}
    return value


def _autodiff(fun: Callable, argnums: ArgNums, has_aux: bool, backend: Optional[str], with_value: bool) -> Callable:
    nums = _nums(argnums)

    @functools.wraps(fun)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if any(i >= len(args) or i < -len(args) for i in nums):
            raise ValueError(f"argnums {argnums} does not fit {len(args)} positional arguments")
        engine = _engine(backend, [args[i] for i in nums])
        if engine == "jax":
            jax = get_backend("jax").load()["jax"]
            transform = jax.value_and_grad if with_value else jax.grad
            return transform(fun, argnums=argnums, has_aux=has_aux)(*args, **kwargs)
        if engine in ("numpy", "axyvora", "cupy"):
            import axyvora as ax

            targs = list(args)
            if engine != "axyvora":
                for i in nums:
                    a = args[i]
                    if engine == "numpy":
                        a = np.asarray(a)
                        if not np.issubdtype(a.dtype, np.floating):
                            raise TypeError(f"argument {i} is {a.dtype}: gradients need floating-point inputs")
                    targs[i] = ax.as_tensor(a)
            transform = ax.func.value_and_grad if with_value else ax.func.grad
            result = transform(fun, argnums=argnums, has_aux=has_aux)(*targs, **kwargs)
            return result if engine == "axyvora" else _to_numpy_tree(result)
        raise UnsupportedOperation(f"no automatic differentiation for {engine} arrays: compute them first "
                                   "(axyvora.numeric.to_numpy) or convert them to JAX (to_backend(x, 'jax'))")

    return wrapper


def grad(fun: Callable, argnums: ArgNums = 0, *, has_aux: bool = False, backend: Optional[str] = None) -> Callable:
    """Gradient of a scalar function with respect to the arguments ``argnums``.

    NumPy inputs are differentiated by Axyvora's autograd and the gradient comes back as NumPy;
    JAX inputs by ``jax.grad``; Axyvora tensors by ``axyvora.func.grad``. ``backend="jax"`` or
    ``"axyvora"`` forces an engine (the arguments must already be of its type).

    >>> import axyvora as ax
    >>> def f(x):
    ...     xp = ax.numeric.array_namespace(x)
    ...     return xp.sum(x ** 3)
    >>> grad(f)(np.array([1.0, 2.0]))
    array([ 3., 12.])
    """
    return _autodiff(fun, argnums, has_aux, backend, with_value=False)


def value_and_grad(fun: Callable, argnums: ArgNums = 0, *, has_aux: bool = False,
                   backend: Optional[str] = None) -> Callable:
    """Like :func:`grad`, returning ``(value, gradient)``; with ``has_aux``, ``((value, aux), gradient)``."""
    return _autodiff(fun, argnums, has_aux, backend, with_value=True)


class _LazyJit:
    """Compiles on first call with the compiler that matches the arguments (one per family)."""

    def __init__(self, fun: Callable, options: dict) -> None:
        self.fun = fun
        self.options = options
        self._compiled: dict = {}
        self._lock = threading.Lock()
        functools.update_wrapper(self, fun)

    def _compile(self, family: str) -> Callable:
        if family == "jax":
            return get_backend("jax").load()["jax"].jit(self.fun, **self.options)
        if family == "axyvora":
            import axyvora as ax

            return ax.jit(self.fun, **self.options)
        if family == "numpy":
            numba = get_backend("numba")
            if numba.available():
                return numba.load()["numba"].njit(**self.options)(self.fun)
            warnings.warn(f"{numba.unavailable_reason()}; {self.fun.__name__} runs uncompiled",
                          NumericFallbackWarning, stacklevel=3)
        return self.fun  # CuPy and Dask code already runs as GPU kernels / a lazy graph

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        family = family_of(*args, *kwargs.values()) or "numpy"
        fn = self._compiled.get(family)
        if fn is None:
            with self._lock:
                fn = self._compiled.get(family)
                if fn is None:
                    fn = self._compiled[family] = self._compile(family)
        if family == "numpy" and fn is not self.fun:
            try:
                return fn(*args, **kwargs)
            except Exception as e:  # noqa: BLE001 - Numba compiles on the first call and may refuse the code
                if type(e).__module__.partition(".")[0] != "numba":
                    raise
                warnings.warn(f"Numba could not compile {self.fun.__name__} ({type(e).__name__}); it runs "
                              "uncompiled. Pass backend='numba' to see the error instead.", NumericFallbackWarning,
                              stacklevel=2)
                self._compiled[family] = self.fun
                return self.fun(*args, **kwargs)
        return fn(*args, **kwargs)


def jit(fun: Optional[Callable] = None, *, backend: Optional[str] = None, **options: Any) -> Any:
    """Compile ``fun``: ``jax.jit``, ``numba.njit`` or ``axyvora.jit``.

    With ``backend`` set, that compiler is used directly and ``options`` go to it (for example
    ``static_argnums`` for JAX, ``parallel=True`` or ``cache=True`` for Numba). Without it, the
    compiler is chosen on the first call from the arguments' arrays, one compilation per family;
    NumPy code that Numba cannot compile then runs uncompiled with a warning.
    Usable as ``@jit`` or ``@jit(backend="numba", parallel=True)``.
    """
    if fun is None:
        return functools.partial(jit, backend=backend, **options)
    if backend is None:
        return _LazyJit(fun, options)
    if backend == "jax":
        return get_backend("jax").load()["jax"].jit(fun, **options)
    if backend == "numba":
        return get_backend("numba").load()["numba"].njit(**options)(fun)
    if backend == "axyvora":
        import axyvora as ax

        return ax.jit(fun, **options)
    raise ValueError(f"jit backends are 'jax', 'numba' and 'axyvora', not {backend!r}")


def _take(a: Any, i: int, axis: int) -> Any:
    return a[(slice(None),) * axis + (i,)]


def vmap(fun: Callable, in_axes: Any = 0, out_axes: int = 0, *, backend: Optional[str] = None) -> Callable:
    """Vectorize ``fun`` over an axis of its arguments.

    JAX arrays use ``jax.vmap`` and Axyvora tensors ``axyvora.vmap`` (both batch the computation);
    other arrays (NumPy, CuPy, Dask) call ``fun`` once per slice and stack the results, which is
    correct for any function but not faster than a loop. ``in_axes`` is an int, ``None`` (not
    mapped) or one entry per positional argument.
    """

    @functools.wraps(fun)
    def wrapper(*args: Any) -> Any:
        axes = in_axes if isinstance(in_axes, (tuple, list)) else (in_axes,) * len(args)
        if len(axes) != len(args):
            raise ValueError(f"in_axes has {len(axes)} entries for {len(args)} arguments")
        mapped = [a for a, ax_ in zip(args, axes) if ax_ is not None]
        if not mapped:
            raise ValueError("vmap needs at least one mapped argument (in_axes not all None)")
        engine = _engine(backend, mapped)
        if engine == "jax":
            jax = get_backend("jax").load()["jax"]
            return jax.vmap(fun, in_axes=tuple(axes), out_axes=out_axes)(*args)
        if engine == "axyvora":
            import axyvora as ax

            return ax.vmap(fun, in_axes=tuple(axes), out_axes=out_axes)(*args)
        from ._convert import array_namespace

        xp = array_namespace(*mapped)
        sizes = {int(a.shape[ax_]) for a, ax_ in zip(args, axes) if ax_ is not None}
        if len(sizes) != 1:
            raise ValueError(f"mapped axes have different sizes: {sorted(sizes)}")
        size = sizes.pop()
        results = [fun(*(a if ax_ is None else _take(a, i, ax_ % a.ndim) for a, ax_ in zip(args, axes)))
                   for i in range(size)]
        if size == 0:
            raise ValueError("vmap over an axis of size 0")
        if isinstance(results[0], tuple):
            return tuple(xp.stack([r[k] for r in results], axis=out_axes) for k in range(len(results[0])))
        return xp.stack(results, axis=out_axes)

    return wrapper
