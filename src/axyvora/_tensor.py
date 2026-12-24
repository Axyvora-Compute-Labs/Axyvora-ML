"""Core ``Tensor`` type and the autograd ``Function`` machinery.

Design overview
---------------
* A :class:`Tensor` wraps an n-dimensional array (NumPy on CPU, CuPy on GPU).
* Every differentiable primitive is a :class:`Function` subclass with

  - ``forward(ctx, *arrays, **attrs) -> array``: pure array computation, and
  - ``backward(ctx, grad: Tensor) -> tuple[Tensor | None, ...]``: written with
    **Tensor operations**, so the backward pass is itself differentiable.  This
    gives higher-order derivatives (``grad(grad(f))``, Hessians, PINNs) for free.

* ``Function.apply`` runs ``forward``, wraps the result and, when gradients are
  required, links the output to its inputs through a :class:`Context` node.
* An optional thread-local *observer* (JIT tracer / profiler) sees every op,
  which is how :func:`axyvora.jit` and :mod:`axyvora.export` capture graphs.
* Every primitive is registered by name in :data:`OP_REGISTRY` so that exported
  graphs can be executed later without the Python model code.
"""

from __future__ import annotations

import copy as _copy
import weakref
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

from . import backend as _backend
from . import dtypes as _dt
from ._state import STATE

__all__ = ["Tensor", "Parameter", "Function", "Context", "OP_REGISTRY", "as_tensor", "tensor"]

_ndarray = np.ndarray
_new = object.__new__

#: name -> Function subclass, used by the graph runtime to re-execute ops.
OP_REGISTRY: dict[str, type["Function"]] = {}


def _ensure_array(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return x
    cp = _backend._cupy
    if cp is not None and isinstance(x, cp.ndarray):  # pragma: no cover - GPU only
        return x
    return np.asarray(x)


# --------------------------------------------------------------------------- #
# Autograd graph nodes
# --------------------------------------------------------------------------- #
class Context:
    """Storage shared between ``forward`` and ``backward`` of one op call.

    Attributes set by :meth:`Function.apply` when the op is recorded:
    ``fn`` (the Function class), ``parents`` (input tensors), ``attrs`` (keyword
    attributes), ``versions`` (input versions at record time).
    """

    released = False
    #: True while ``forward`` runs for an op whose output will be part of an autograd graph, so a
    #: primitive can keep extra arrays for a fast first-order backward only when one can happen.
    #: (Replay contexts in compiled graphs never set it; read it with ``getattr(ctx, "requires_grad", False)``.)
    requires_grad = False

    def save_for_backward(self, *values: Any) -> None:
        self.saved = values

    @property
    def saved_tensors(self) -> tuple:
        return self.saved

    @property
    def inputs(self) -> tuple["Tensor", ...]:
        """Input tensors, verified not to have been modified in-place since forward."""
        parents = self.parents
        for p, v in zip(parents, self.versions):
            if p._version != v:
                raise RuntimeError(
                    f"one of the inputs needed for the gradient of {self.fn.op_name} has been "
                    f"modified by an in-place operation (version {v} -> {p._version}). "
                    "Use an out-of-place operation instead."
                )
        return parents

    @property
    def output(self) -> "Tensor":
        ref = self.__dict__.get("_out")
        out = ref() if ref is not None else None
        if out is None:  # pragma: no cover - defensive
            raise RuntimeError(f"output of {self.fn.op_name} is no longer alive")
        return out

    @property
    def needs_input_grad(self) -> tuple[bool, ...]:
        return tuple(p.requires_grad for p in self.parents)

    def release(self) -> None:
        """Free references held for backward (called after a non-retained backward)."""
        self.released = True
        self.parents = ()
        self.__dict__.pop("saved", None)
        self.__dict__.pop("_out", None)

    def __repr__(self) -> str:
        fn = getattr(self, "fn", None)
        return f"<{fn.op_name if fn else 'Context'}Backward>"


class Function:
    """Base class for differentiable primitives (and user-defined custom ops).

    Subclasses implement two static methods::

        class Cube(ax.autograd.Function):
            @staticmethod
            def forward(ctx, x):            # x is a NumPy array
                return x ** 3

            @staticmethod
            def backward(ctx, g):           # g and ctx.inputs are Tensors
                (x,) = ctx.inputs
                return (g * 3 * x * x,)

        y = Cube.apply(t)

    ``backward`` must return one gradient (or ``None``) per tensor input.
    Keyword arguments passed to ``apply`` are *attributes*: they are forwarded to
    ``forward`` and stored in ``ctx.attrs``; they must be JSON-serialisable
    (ints, floats, strings, tuples, None, dtypes) for the op to be exportable.
    """

    differentiable: bool = True
    op_name: str = "Function"

    def __init_subclass__(cls, register: bool = True, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not register:  # a variant with another backward: graphs name (and re-execute) the op it derives from
            return
        name = cls.__dict__.get("op_name")
        if name is None:
            if cls.__module__.startswith("axyvora."):
                name = cls.__name__
            else:
                name = f"{cls.__module__}.{cls.__qualname__}"
            cls.op_name = name
        OP_REGISTRY[name] = cls

    @staticmethod
    def forward(ctx: Context, *args: Any, **attrs: Any) -> Any:  # pragma: no cover
        raise NotImplementedError

    @staticmethod
    def backward(ctx: Context, grad: "Tensor") -> Any:  # pragma: no cover
        raise NotImplementedError

    @classmethod
    def apply(cls, *inputs: "Tensor", **attrs: Any) -> "Tensor":
        st = STATE
        if st.autocast is not None:
            inputs = st.autocast.cast_inputs(cls.op_name, inputs)
        obs = st.observer
        token = obs.begin(cls) if obs is not None else None
        needs_grad = False
        if st.grad_enabled and cls.differentiable:
            for t in inputs:
                if t.requires_grad:
                    needs_grad = True
                    break
        ctx = Context()
        if needs_grad:
            ctx.requires_grad = True
        out = cls.forward(ctx, *[t.data for t in inputs], **attrs)
        if type(out) is not _ndarray:
            out = _ensure_array(out)
        res = _new(Tensor)
        res.data = out
        res.requires_grad = needs_grad
        res.grad = None
        res._version = 0
        res._extra = None
        if needs_grad:
            ctx.fn = cls
            ctx.parents = inputs
            ctx.attrs = attrs
            ctx.versions = tuple([p._version for p in inputs])
            ctx._out = weakref.ref(res)
            res._ctx = ctx
        else:
            res._ctx = None
        if obs is not None:
            obs.end(cls, inputs, attrs, res, token)
        return res


# --------------------------------------------------------------------------- #
# Conversion helpers
# --------------------------------------------------------------------------- #
def _to_array(data: Any, dtype: Any = None, device: Any = None, copy: bool = False) -> Any:
    if isinstance(data, Tensor):
        arr = data.data
    elif isinstance(data, np.ndarray) or (
        _backend._cupy is not None and isinstance(data, _backend._cupy.ndarray)
    ):
        arr = data
    elif isinstance(data, np.generic):
        arr = np.asarray(data)
    else:
        arr = np.asarray(data)
        if dtype is None:
            arr = arr.astype(_dt.infer_dtype(arr), copy=False)
    if dtype is not None:
        dt = _dt.to_dtype(dtype)
        if arr.dtype != dt:
            arr = arr.astype(dt)
            copy = False
    if device is not None and _backend.Device(device) != _backend.device_of(arr):
        arr = _backend.to_device(arr, device)
        copy = False
    if copy:
        arr = arr.copy()
    return arr


def _make(data: Any, requires_grad: bool = False) -> "Tensor":
    t = _new(Tensor)
    t.data = data
    t.requires_grad = requires_grad
    t.grad = None
    t._ctx = None
    t._version = 0
    t._extra = None
    return t


def as_tensor(data: Any, dtype: Any = None, device: Any = None) -> "Tensor":
    """Convert ``data`` to a Tensor, sharing memory whenever possible."""
    if isinstance(data, Tensor) and dtype is None and device is None:
        return data
    if isinstance(data, Tensor):
        out = data
        if dtype is not None and out.dtype != _dt.to_dtype(dtype):
            out = out.astype(dtype)
        if device is not None and out.device != _backend.Device(device):
            out = out.to(device)
        return out
    return _make(_to_array(data, dtype, device))


def tensor(data: Any, dtype: Any = None, device: Any = None, requires_grad: bool = False) -> "Tensor":
    """Create a new tensor (always copies ``data``).

    Python floats become ``float32`` (the default dtype), Python ints become
    ``int64``; NumPy arrays keep their dtype unless ``dtype`` is given.
    """
    t = _make(_to_array(data, dtype, device, copy=True))
    if requires_grad:
        t.requires_grad_(True)
    return t


def _check_concrete(t: "Tensor") -> None:
    obs = STATE.observer
    if obs is not None:
        obs.concretize(t)


def _check_inplace(t: "Tensor") -> None:
    if STATE.grad_enabled and t.requires_grad:
        if t._ctx is None:
            raise RuntimeError(
                "a leaf tensor that requires grad is being used in an in-place operation; "
                "wrap the update in `with ax.no_grad():`"
            )
        raise RuntimeError(
            "in-place operations on tensors that are part of an autograd graph are not "
            "supported; use the out-of-place version or `x.at[idx].set(v)`"
        )
    obs = STATE.observer
    if obs is not None:
        obs.inplace(t)


# --------------------------------------------------------------------------- #
# Tensor
# --------------------------------------------------------------------------- #
class Tensor:
    """An n-dimensional array with automatic differentiation support.

    Create tensors with :func:`axyvora.tensor`, :func:`axyvora.zeros`, ... or the
    constructor ``Tensor(data, dtype=None, requires_grad=False, device=None)``
    (which, unlike :func:`axyvora.tensor`, shares memory with NumPy inputs).
    """

    __slots__ = ("data", "requires_grad", "grad", "_ctx", "_version", "_extra", "__weakref__")

    # Make NumPy defer to Tensor's reflected operators (ndarray + Tensor -> Tensor).
    __array_ufunc__ = None
    __array_priority__ = 1000

    def __init__(
        self,
        data: Any,
        dtype: Any = None,
        requires_grad: bool = False,
        device: Any = None,
    ) -> None:
        self.data = _to_array(data, dtype, device)
        self.requires_grad = False
        self.grad = None
        self._ctx = None
        self._version = 0
        self._extra = None
        if requires_grad:
            self.requires_grad_(True)

    # ------------------------------------------------------------------ #
    # basic properties
    # ------------------------------------------------------------------ #
    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def device(self) -> _backend.Device:
        return _backend.device_of(self.data)

    @property
    def nbytes(self) -> int:
        return int(self.data.nbytes)

    @property
    def itemsize(self) -> int:
        return int(self.data.itemsize)

    @property
    def is_leaf(self) -> bool:
        return self._ctx is None

    @property
    def grad_fn(self) -> Optional[Context]:
        return self._ctx

    @property
    def T(self) -> "Tensor":
        return _ops.permute(self, tuple(range(self.ndim - 1, -1, -1)))

    @property
    def mT(self) -> "Tensor":
        return _ops.swapaxes(self, -1, -2)

    @property
    def name(self) -> Optional[str]:
        return (self._extra or {}).get("name")

    @name.setter
    def name(self, value: Optional[str]) -> None:
        self._get_extra()["name"] = value

    def _get_extra(self) -> dict:
        if self._extra is None:
            self._extra = {}
        return self._extra

    def size(self, dim: Optional[int] = None) -> Any:
        """Shape tuple, or the size of dimension ``dim`` (PyTorch style)."""
        return self.data.shape if dim is None else self.data.shape[dim]

    def numel(self) -> int:
        return int(self.data.size)

    def dim(self) -> int:
        return self.data.ndim

    def element_size(self) -> int:
        return int(self.data.itemsize)

    def is_floating_point(self) -> bool:
        return self.data.dtype.kind == "f"

    # ------------------------------------------------------------------ #
    # conversion / concretisation
    # ------------------------------------------------------------------ #
    def numpy(self) -> np.ndarray:
        """Return the underlying data as a NumPy array (shares memory on CPU)."""
        _check_concrete(self)
        if type(self.data) is np.ndarray:
            return self.data
        return _backend.to_device(self.data, "cpu")

    def item(self) -> Any:
        _check_concrete(self)
        if self.data.size != 1:
            raise ValueError(f"only one-element tensors can be converted to Python scalars, got shape {self.shape}")
        return self.data.reshape(-1)[0].item()

    def tolist(self) -> Any:
        _check_concrete(self)
        return self.numpy().tolist()

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        arr = self.numpy()
        if dtype is not None and arr.dtype != dtype:
            return arr.astype(dtype)
        if copy:
            return arr.copy()
        return arr

    def __bool__(self) -> bool:
        _check_concrete(self)
        return bool(self.data)

    def __float__(self) -> float:
        return float(self.item())

    def __int__(self) -> int:
        return int(self.item())

    def __index__(self) -> int:
        if self.data.dtype.kind not in "iub":
            raise TypeError("only integer tensors can be used as an index")
        return int(self.item())

    def __len__(self) -> int:
        if self.data.ndim == 0:
            raise TypeError("len() of a 0-d tensor")
        return self.data.shape[0]

    def __iter__(self) -> Iterator["Tensor"]:
        if self.data.ndim == 0:
            raise TypeError("iteration over a 0-d tensor")
        for i in range(self.data.shape[0]):
            yield self[i]

    def __hash__(self) -> int:
        return id(self)

    def __repr__(self) -> str:
        prefix = "tensor("
        try:
            arr = _backend.to_device(self.data, "cpu")
            body = np.array2string(arr, separator=", ", prefix=prefix, threshold=1000, precision=4)
        except Exception:  # pragma: no cover - defensive
            body = "<unprintable>"
        extras = []
        default_dtypes = (_dt.get_default_dtype(), np.dtype(np.int64), np.dtype(np.bool_))
        if self.data.dtype not in default_dtypes:
            extras.append(f"dtype={self.data.dtype}")
        if self.device.type != "cpu":
            extras.append(f"device='{self.device}'")
        if self._ctx is not None:
            extras.append(f"grad_fn=<{self._ctx.fn.op_name}Backward>")
        elif self.requires_grad:
            extras.append("requires_grad=True")
        return prefix + body + "".join(", " + e for e in extras) + ")"

    __str__ = __repr__

    def __format__(self, spec: str) -> str:
        if self.data.ndim == 0 and spec:
            return format(self.item(), spec)
        return repr(self)

    # pickling / copying (Tensor uses __slots__)
    def __getstate__(self) -> dict:
        return {
            "data": _backend.to_device(self.data, "cpu"),
            "requires_grad": self.requires_grad,
            "grad": self.grad,
            "extra": self._extra,
        }

    def __setstate__(self, state: dict) -> None:
        self.data = state["data"]
        self.requires_grad = state["requires_grad"]
        self.grad = state.get("grad")
        self._ctx = None
        self._version = 0
        self._extra = state.get("extra")

    def __reduce_ex__(self, protocol: Any) -> Any:
        return (_rebuild_tensor, (type(self),), self.__getstate__())

    def __deepcopy__(self, memo: dict) -> "Tensor":
        if not self.is_leaf:
            raise RuntimeError("only leaf tensors support deepcopy; call .detach() first")
        new = _new(type(self))
        memo[id(self)] = new
        new.data = self.data.copy()
        new.requires_grad = self.requires_grad
        new.grad = _copy.deepcopy(self.grad, memo) if self.grad is not None else None
        new._ctx = None
        new._version = 0
        new._extra = _copy.deepcopy(self._extra, memo)
        return new

    def __copy__(self) -> "Tensor":
        new = _new(type(self))
        new.data = self.data
        new.requires_grad = self.requires_grad
        new.grad = self.grad
        new._ctx = self._ctx
        new._version = 0
        new._extra = self._extra
        return new

    # ------------------------------------------------------------------ #
    # autograd API
    # ------------------------------------------------------------------ #
    def backward(
        self,
        gradient: Any = None,
        retain_graph: Optional[bool] = None,
        create_graph: bool = False,
        inputs: Optional[Sequence["Tensor"]] = None,
    ) -> None:
        """Accumulate d(self)/d(leaf) into ``leaf.grad`` for every leaf in the graph."""
        from .autograd.engine import backward as _backward

        _backward(self, gradient, retain_graph=retain_graph, create_graph=create_graph, inputs=inputs)

    def requires_grad_(self, requires_grad: bool = True) -> "Tensor":
        if requires_grad and self.data.dtype.kind not in "fc":
            raise TypeError(f"only floating point tensors can require gradients (got {self.dtype})")
        if not requires_grad and self._ctx is not None:
            raise RuntimeError("you can only change requires_grad of leaf tensors; use detach()")
        self.requires_grad = bool(requires_grad)
        return self

    def retain_grad(self) -> "Tensor":
        """Keep ``.grad`` for a non-leaf tensor after ``backward()``."""
        if self._ctx is not None:
            self._get_extra()["retain_grad"] = True
        return self

    @property
    def retains_grad(self) -> bool:
        return bool(self._extra and self._extra.get("retain_grad"))

    def register_hook(self, hook: Callable[["Tensor"], Optional["Tensor"]]) -> Callable[[], None]:
        """Register ``hook(grad) -> grad | None`` run when this tensor's gradient is computed.

        Returns a callable that removes the hook.
        """
        if not self.requires_grad:
            raise RuntimeError("cannot register a hook on a tensor that doesn't require gradient")
        hooks = self._get_extra().setdefault("hooks", [])
        hooks.append(hook)

        def remove() -> None:
            if hook in hooks:
                hooks.remove(hook)

        return remove

    def detach(self) -> "Tensor":
        """Return a tensor sharing data but cut from the autograd graph."""
        return _ops.stop_gradient(self)

    def zero_grad(self) -> None:
        self.grad = None

    # ------------------------------------------------------------------ #
    # in-place helpers (used by optimizers / initialisers)
    # ------------------------------------------------------------------ #
    def _bump(self) -> "Tensor":
        self._version += 1
        return self

    def zero_(self) -> "Tensor":
        _check_inplace(self)
        self.data[...] = 0
        return self._bump()

    def fill_(self, value: Any) -> "Tensor":
        _check_inplace(self)
        self.data[...] = value.data if isinstance(value, Tensor) else value
        return self._bump()

    def copy_(self, src: Any) -> "Tensor":
        _check_inplace(self)
        src_arr = src.data if isinstance(src, Tensor) else src
        if _backend.device_of(src_arr) != self.device:
            src_arr = _backend.to_device(src_arr, self.device)
        self.data[...] = src_arr
        return self._bump()

    def add_(self, other: Any, alpha: float = 1.0) -> "Tensor":
        _check_inplace(self)
        o = other.data if isinstance(other, Tensor) else other
        if alpha != 1.0:
            o = o * alpha
        self.data += o
        return self._bump()

    def sub_(self, other: Any, alpha: float = 1.0) -> "Tensor":
        return self.add_(other, -alpha)

    def mul_(self, other: Any) -> "Tensor":
        _check_inplace(self)
        self.data *= other.data if isinstance(other, Tensor) else other
        return self._bump()

    def div_(self, other: Any) -> "Tensor":
        _check_inplace(self)
        self.data /= other.data if isinstance(other, Tensor) else other
        return self._bump()

    def clamp_(self, min: Any = None, max: Any = None) -> "Tensor":  # noqa: A002
        _check_inplace(self)
        xp = _backend.array_module(self.data)
        xp.clip(self.data, min, max, out=self.data)
        return self._bump()

    def uniform_(self, low: float = 0.0, high: float = 1.0) -> "Tensor":
        _check_inplace(self)
        from ._state import RNG

        vals = RNG.generator.uniform(low, high, size=self.shape)
        self.data[...] = _backend.to_device(vals.astype(self.dtype), self.device)
        return self._bump()

    def normal_(self, mean: float = 0.0, std: float = 1.0) -> "Tensor":
        _check_inplace(self)
        from ._state import RNG

        vals = RNG.generator.normal(mean, std, size=self.shape)
        self.data[...] = _backend.to_device(vals.astype(self.dtype), self.device)
        return self._bump()

    def __setitem__(self, index: Any, value: Any) -> None:
        if isinstance(value, Tensor) and value.requires_grad and STATE.grad_enabled:
            raise RuntimeError(
                "assigning a tensor that requires grad with `x[idx] = v` would drop its gradient; "
                "use the functional form `x = x.at[idx].set(v)`"
            )
        _check_inplace(self)
        if isinstance(index, Tensor):
            index = index.data
        elif isinstance(index, tuple):
            index = tuple(i.data if isinstance(i, Tensor) else i for i in index)
        self.data[index] = value.data if isinstance(value, Tensor) else value
        self._bump()

    @property
    def at(self) -> "_IndexUpdateHelper":
        """JAX-style functional index updates: ``y = x.at[0, 1:].set(v)``."""
        return _IndexUpdateHelper(self)

    # ------------------------------------------------------------------ #
    # dtype / device conversion
    # ------------------------------------------------------------------ #
    def astype(self, dtype: Any) -> "Tensor":
        return _ops.cast(self, dtype)

    def to(self, *args: Any, **kwargs: Any) -> "Tensor":
        """``to(dtype)``, ``to(device)``, ``to(device, dtype)`` or keyword forms."""
        dtype = kwargs.pop("dtype", None)
        device = kwargs.pop("device", None)
        for a in args:
            if isinstance(a, (str, _backend.Device)) and not _is_dtype_string(a):
                device = a
            else:
                dtype = a
        out = self
        if dtype is not None and out.dtype != _dt.to_dtype(dtype):
            out = _ops.cast(out, dtype)
        if device is not None and _backend.Device(device) != out.device:
            out = _ops.to_device(out, device)
        return out

    def cpu(self) -> "Tensor":
        return self.to("cpu")

    def cuda(self, index: int = 0) -> "Tensor":  # pragma: no cover - GPU only
        return self.to(f"cuda:{index}")

    def float(self) -> "Tensor":
        return self.astype(np.float32)

    def double(self) -> "Tensor":
        return self.astype(np.float64)

    def half(self) -> "Tensor":
        return self.astype(np.float16)

    def long(self) -> "Tensor":
        return self.astype(np.int64)

    def int(self) -> "Tensor":
        return self.astype(np.int32)

    def bool(self) -> "Tensor":
        return self.astype(np.bool_)

    def type_as(self, other: "Tensor") -> "Tensor":
        return self.astype(other.dtype)

    def contiguous(self) -> "Tensor":
        return self

    def clone(self) -> "Tensor":
        return _ops.copy(self)

    # ------------------------------------------------------------------ #
    # operators
    # ------------------------------------------------------------------ #
    def __add__(self, other: Any) -> "Tensor":
        return _ops.add(self, other)

    def __radd__(self, other: Any) -> "Tensor":
        return _ops.add(other, self)

    def __sub__(self, other: Any) -> "Tensor":
        return _ops.sub(self, other)

    def __rsub__(self, other: Any) -> "Tensor":
        return _ops.sub(other, self)

    def __mul__(self, other: Any) -> "Tensor":
        return _ops.mul(self, other)

    def __rmul__(self, other: Any) -> "Tensor":
        return _ops.mul(other, self)

    def __truediv__(self, other: Any) -> "Tensor":
        return _ops.div(self, other)

    def __rtruediv__(self, other: Any) -> "Tensor":
        return _ops.div(other, self)

    def __floordiv__(self, other: Any) -> "Tensor":
        return _ops.floor_divide(self, other)

    def __rfloordiv__(self, other: Any) -> "Tensor":
        return _ops.floor_divide(other, self)

    def __mod__(self, other: Any) -> "Tensor":
        return _ops.remainder(self, other)

    def __rmod__(self, other: Any) -> "Tensor":
        return _ops.remainder(other, self)

    def __pow__(self, other: Any) -> "Tensor":
        return _ops.pow(self, other)

    def __rpow__(self, other: Any) -> "Tensor":
        return _ops.pow(other, self)

    def __matmul__(self, other: Any) -> "Tensor":
        if getattr(other, "is_sparse_tensor", False):  # dense @ sparse: SparseTensor.__rmatmul__
            return NotImplemented
        return _ops.matmul(self, other)

    def __rmatmul__(self, other: Any) -> "Tensor":
        return _ops.matmul(other, self)

    def __neg__(self) -> "Tensor":
        return _ops.neg(self)

    def __pos__(self) -> "Tensor":
        return self

    def __abs__(self) -> "Tensor":
        return _ops.abs(self)

    def __invert__(self) -> "Tensor":
        return _ops.logical_not(self)

    def __and__(self, other: Any) -> "Tensor":
        return _ops.logical_and(self, other)

    def __rand__(self, other: Any) -> "Tensor":
        return _ops.logical_and(other, self)

    def __or__(self, other: Any) -> "Tensor":
        return _ops.logical_or(self, other)

    def __ror__(self, other: Any) -> "Tensor":
        return _ops.logical_or(other, self)

    def __xor__(self, other: Any) -> "Tensor":
        return _ops.logical_xor(self, other)

    def __eq__(self, other: Any) -> "Tensor":  # type: ignore[override]
        return _ops.equal(self, other)

    def __ne__(self, other: Any) -> "Tensor":  # type: ignore[override]
        return _ops.not_equal(self, other)

    def __lt__(self, other: Any) -> "Tensor":
        return _ops.less(self, other)

    def __le__(self, other: Any) -> "Tensor":
        return _ops.less_equal(self, other)

    def __gt__(self, other: Any) -> "Tensor":
        return _ops.greater(self, other)

    def __ge__(self, other: Any) -> "Tensor":
        return _ops.greater_equal(self, other)

    def __getitem__(self, index: Any) -> "Tensor":
        return _ops.getitem(self, index)

    # ------------------------------------------------------------------ #
    # math methods (thin wrappers around axyvora.ops)
    # ------------------------------------------------------------------ #
    def add(self, other: Any) -> "Tensor":
        return _ops.add(self, other)

    def sub(self, other: Any) -> "Tensor":
        return _ops.sub(self, other)

    def mul(self, other: Any) -> "Tensor":
        return _ops.mul(self, other)

    def div(self, other: Any) -> "Tensor":
        return _ops.div(self, other)

    def pow(self, other: Any) -> "Tensor":
        return _ops.pow(self, other)

    def matmul(self, other: Any) -> "Tensor":
        return _ops.matmul(self, other)

    def dot(self, other: Any) -> "Tensor":
        return _ops.dot(self, other)

    def neg(self) -> "Tensor":
        return _ops.neg(self)

    def abs(self) -> "Tensor":
        return _ops.abs(self)

    def sign(self) -> "Tensor":
        return _ops.sign(self)

    def exp(self) -> "Tensor":
        return _ops.exp(self)

    def log(self) -> "Tensor":
        return _ops.log(self)

    def log1p(self) -> "Tensor":
        return _ops.log1p(self)

    def expm1(self) -> "Tensor":
        return _ops.expm1(self)

    def log2(self) -> "Tensor":
        return _ops.log2(self)

    def log10(self) -> "Tensor":
        return _ops.log10(self)

    def sqrt(self) -> "Tensor":
        return _ops.sqrt(self)

    def rsqrt(self) -> "Tensor":
        return _ops.rsqrt(self)

    def square(self) -> "Tensor":
        return _ops.square(self)

    def sin(self) -> "Tensor":
        return _ops.sin(self)

    def cos(self) -> "Tensor":
        return _ops.cos(self)

    def tan(self) -> "Tensor":
        return _ops.tan(self)

    def tanh(self) -> "Tensor":
        return _ops.tanh(self)

    def sigmoid(self) -> "Tensor":
        return _ops.sigmoid(self)

    def relu(self) -> "Tensor":
        return _ops.relu(self)

    def erf(self) -> "Tensor":
        return _ops.erf(self)

    def reciprocal(self) -> "Tensor":
        return _ops.reciprocal(self)

    def floor(self) -> "Tensor":
        return _ops.floor(self)

    def ceil(self) -> "Tensor":
        return _ops.ceil(self)

    def round(self, decimals: int = 0) -> "Tensor":
        return _ops.round(self, decimals)

    def clip(self, min: Any = None, max: Any = None) -> "Tensor":  # noqa: A002
        return _ops.clip(self, min, max)

    clamp = clip

    def maximum(self, other: Any) -> "Tensor":
        return _ops.maximum(self, other)

    def minimum(self, other: Any) -> "Tensor":
        return _ops.minimum(self, other)

    def isnan(self) -> "Tensor":
        return _ops.isnan(self)

    def isinf(self) -> "Tensor":
        return _ops.isinf(self)

    def isfinite(self) -> "Tensor":
        return _ops.isfinite(self)

    def logical_not(self) -> "Tensor":
        return _ops.logical_not(self)

    def masked_fill(self, mask: Any, value: Any) -> "Tensor":
        return _ops.masked_fill(self, mask, value)

    def where(self, condition: Any, other: Any) -> "Tensor":
        """PyTorch-style ``x.where(cond, y)`` == ``where(cond, x, y)``."""
        return _ops.where(condition, self, other)

    def lerp(self, end: Any, weight: Any) -> "Tensor":
        return self + (end - self) * weight

    # reductions
    def sum(self, axis: Any = None, keepdims: bool = False, **kw: Any) -> "Tensor":
        return _ops.sum(self, axis, keepdims, **kw)

    def mean(self, axis: Any = None, keepdims: bool = False, **kw: Any) -> "Tensor":
        return _ops.mean(self, axis, keepdims, **kw)

    def var(self, axis: Any = None, keepdims: bool = False, ddof: int = 0, **kw: Any) -> "Tensor":
        return _ops.var(self, axis, keepdims, ddof=ddof, **kw)

    def std(self, axis: Any = None, keepdims: bool = False, ddof: int = 0, **kw: Any) -> "Tensor":
        return _ops.std(self, axis, keepdims, ddof=ddof, **kw)

    def max(self, axis: Any = None, keepdims: bool = False, **kw: Any) -> "Tensor":
        return _ops.max(self, axis, keepdims, **kw)

    def min(self, axis: Any = None, keepdims: bool = False, **kw: Any) -> "Tensor":
        return _ops.min(self, axis, keepdims, **kw)

    amax = max
    amin = min

    def prod(self, axis: Any = None, keepdims: bool = False, **kw: Any) -> "Tensor":
        return _ops.prod(self, axis, keepdims, **kw)

    def logsumexp(self, axis: Any = None, keepdims: bool = False, **kw: Any) -> "Tensor":
        return _ops.logsumexp(self, axis, keepdims, **kw)

    def norm(self, ord: Any = None, axis: Any = None, keepdims: bool = False, **kw: Any) -> "Tensor":  # noqa: A002
        return _ops.norm(self, ord, axis, keepdims, **kw)

    def cumsum(self, axis: int = 0, **kw: Any) -> "Tensor":
        return _ops.cumsum(self, axis, **kw)

    def argmax(self, axis: Any = None, keepdims: bool = False, **kw: Any) -> "Tensor":
        return _ops.argmax(self, axis, keepdims, **kw)

    def argmin(self, axis: Any = None, keepdims: bool = False, **kw: Any) -> "Tensor":
        return _ops.argmin(self, axis, keepdims, **kw)

    def argsort(self, axis: int = -1, descending: bool = False, **kw: Any) -> "Tensor":
        return _ops.argsort(self, axis, descending, **kw)

    def sort(self, axis: int = -1, descending: bool = False, **kw: Any) -> "Tensor":
        return _ops.sort(self, axis, descending, **kw)

    def topk(self, k: int, axis: int = -1, largest: bool = True, **kw: Any) -> tuple["Tensor", "Tensor"]:
        return _ops.topk(self, k, axis, largest, **kw)

    def any(self, axis: Any = None, keepdims: bool = False, **kw: Any) -> "Tensor":
        return _ops.any(self, axis, keepdims, **kw)

    def all(self, axis: Any = None, keepdims: bool = False, **kw: Any) -> "Tensor":
        return _ops.all(self, axis, keepdims, **kw)

    def softmax(self, axis: int = -1, **kw: Any) -> "Tensor":
        return _ops.softmax(self, axis, **kw)

    def log_softmax(self, axis: int = -1, **kw: Any) -> "Tensor":
        return _ops.log_softmax(self, axis, **kw)

    # shape manipulation
    def reshape(self, *shape: Any) -> "Tensor":
        return _ops.reshape(self, _shape_args(shape))

    view = reshape

    def view_as(self, other: "Tensor") -> "Tensor":
        return _ops.reshape(self, other.shape)

    reshape_as = view_as

    def transpose(self, *axes: Any) -> "Tensor":
        """NumPy permutation (``len(axes) == ndim``) or PyTorch swap (two axes)."""
        axes = _shape_args(axes)
        if not axes:
            return self.T
        if len(axes) == self.ndim:
            return _ops.permute(self, axes)
        if len(axes) == 2:
            return _ops.swapaxes(self, axes[0], axes[1])
        raise ValueError(f"transpose expects {self.ndim} axes (permutation) or 2 axes (swap), got {axes}")

    def permute(self, *axes: Any) -> "Tensor":
        return _ops.permute(self, _shape_args(axes))

    def swapaxes(self, a: int, b: int) -> "Tensor":
        return _ops.swapaxes(self, a, b)

    def moveaxis(self, source: Any, destination: Any) -> "Tensor":
        return _ops.moveaxis(self, source, destination)

    def squeeze(self, axis: Any = None, **kw: Any) -> "Tensor":
        return _ops.squeeze(self, axis, **kw)

    def unsqueeze(self, axis: int) -> "Tensor":
        return _ops.expand_dims(self, axis)

    expand_dims = unsqueeze

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> "Tensor":
        return _ops.flatten(self, start_dim, end_dim)

    def ravel(self) -> "Tensor":
        return _ops.flatten(self)

    def unflatten(self, dim: int, sizes: Sequence[int]) -> "Tensor":
        return _ops.unflatten(self, dim, sizes)

    def broadcast_to(self, shape: Sequence[int]) -> "Tensor":
        return _ops.broadcast_to(self, tuple(shape))

    def expand(self, *sizes: Any) -> "Tensor":
        """PyTorch ``expand``: ``-1`` keeps the existing size."""
        sizes = _shape_args(sizes)
        lead = len(sizes) - self.ndim
        shape = tuple(
            self.shape[i - lead] if (s == -1 and i >= lead) else s for i, s in enumerate(sizes)
        )
        return _ops.broadcast_to(self, shape)

    def expand_as(self, other: "Tensor") -> "Tensor":
        return _ops.broadcast_to(self, other.shape)

    def flip(self, axis: Any = None, **kw: Any) -> "Tensor":
        return _ops.flip(self, axis, **kw)

    def repeat(self, repeats: Any, axis: Optional[int] = None) -> "Tensor":
        """NumPy semantics (``repeat_interleave``). Use :meth:`tile` for PyTorch ``repeat``."""
        return _ops.repeat(self, repeats, axis)

    repeat_interleave = repeat

    def tile(self, *reps: Any) -> "Tensor":
        return _ops.tile(self, _shape_args(reps))

    def chunk(self, chunks: int, axis: int = 0) -> list["Tensor"]:
        return _ops.chunk(self, chunks, axis)

    def gather(self, axis: int, index: Any) -> "Tensor":
        """PyTorch ``gather`` (== ``take_along_axis``)."""
        return _ops.take_along_axis(self, index, axis)

    def take_along_axis(self, index: Any, axis: int) -> "Tensor":
        return _ops.take_along_axis(self, index, axis)

    def index_select(self, axis: int, index: Any) -> "Tensor":
        return _ops.index_select(self, axis, index)

    def tril(self, k: int = 0) -> "Tensor":
        return _ops.tril(self, k)

    def triu(self, k: int = 0) -> "Tensor":
        return _ops.triu(self, k)

    def pad(self, pad_width: Any, value: float = 0.0) -> "Tensor":
        return _ops.pad(self, pad_width, value)

    def diag(self) -> "Tensor":
        return _ops.diag(self)

    def trace(self) -> "Tensor":
        return _ops.trace(self)

    def outer(self, other: Any) -> "Tensor":
        return _ops.outer(self, other)


def _rebuild_tensor(cls: type) -> Tensor:
    return _new(cls)


def _is_dtype_string(x: Any) -> bool:
    if not isinstance(x, str):
        return False
    try:
        _backend.Device(x)
        return False
    except ValueError:
        return True


def _shape_args(args: tuple) -> tuple:
    """Accept both ``f(2, 3)`` and ``f((2, 3))`` call styles."""
    if len(args) == 1 and isinstance(args[0], (tuple, list)):
        return tuple(args[0])
    if len(args) == 1 and isinstance(args[0], Tensor):
        return tuple(int(v) for v in args[0].tolist())
    return tuple(args)


class _IndexUpdateHelper:
    __slots__ = ("_t",)

    def __init__(self, t: Tensor) -> None:
        self._t = t

    def __getitem__(self, index: Any) -> "_IndexUpdateRef":
        return _IndexUpdateRef(self._t, index)


class _IndexUpdateRef:
    __slots__ = ("_t", "_index")

    def __init__(self, t: Tensor, index: Any) -> None:
        self._t = t
        self._index = index

    def get(self) -> Tensor:
        return _ops.getitem(self._t, self._index)

    def set(self, value: Any) -> Tensor:
        return _ops.index_update(self._t, self._index, value, mode="set")

    def add(self, value: Any) -> Tensor:
        return _ops.index_update(self._t, self._index, value, mode="add")

    def multiply(self, value: Any) -> Tensor:
        return _ops.index_update(self._t, self._index, self.get() * value, mode="set")

    def divide(self, value: Any) -> Tensor:
        return _ops.index_update(self._t, self._index, self.get() / value, mode="set")


class Parameter(Tensor):
    """A tensor that is a learnable parameter of a :class:`axyvora.nn.Module`."""

    __slots__ = ()

    def __init__(self, data: Any = None, requires_grad: bool = True, dtype: Any = None) -> None:
        if data is None:
            data = np.empty((0,), dtype=_dt.get_default_dtype())
        if isinstance(data, Tensor):
            data = data.data
        super().__init__(data, dtype=dtype)
        if requires_grad:
            self.requires_grad_(True)

    def __repr__(self) -> str:
        return "Parameter containing:\n" + super().__repr__()


# Late import: ops need Tensor/Function defined above.
from . import ops as _ops  # noqa: E402
