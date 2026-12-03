"""Custom operator SDK: define, test, export and distribute your own primitives.

::

    import numpy as np
    import axyvora as ax

    @ax.library.custom_op("mylib::bias_gelu")
    def bias_gelu(x: np.ndarray, b: np.ndarray, *, approximate: str = "none") -> np.ndarray:
        h = x + b
        return 0.5 * h * (1 + np.tanh(0.7978845608 * (h + 0.044715 * h ** 3)))   # any NumPy / CuPy / C code

    @bias_gelu.register_backward
    def _(ctx, g):                        # ctx.inputs are Tensors; write the rule with differentiable ops
        x, b = ctx.inputs
        h = x + b
        ...
        return dx, db                     # one gradient (or None) per input

    y = bias_gelu(x, b, approximate="tanh")        # behaves like a built-in op
    ax.library.opcheck(bias_gelu, x, b, approximate="tanh")   # forward, gradients, jit, .axm, ONNX

A custom op is a real primitive: autograd records it, ``ax.jit`` / ``ax.export`` capture it as
one graph node, the compiler and the viewer see it by name, and ``InferenceSession`` runs it
(import the module that defines it before loading a model that uses it, or ship it as a plugin,
below). The forward function receives NumPy (or CuPy) arrays plus keyword *attributes*, which
must be JSON-serialisable to be exportable.

**ONNX.** Without a lowering, the op exports as a node in a custom domain (the part of the name
before ``::``, e.g. ``mylib``) — usable by runtimes that register a kernel for it (ONNX Runtime
custom-op libraries). ``op.register_onnx(fn)`` instead lowers it to standard ONNX ops.

**Plugins.** A package can expose ops through the ``axyvora.ops`` entry-point group
(``[project.entry-points."axyvora.ops"] mylib = "mylib.ops"``); :func:`load_plugins` imports
them, and model loading tries it automatically when it meets an unknown op.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

import numpy as np

from ._tensor import OP_REGISTRY, Context, Function, Tensor, _make

__all__ = ["custom_op", "CustomOp", "opcheck", "OpCheckError", "list_ops", "load_plugins", "get_op"]

_OPS: dict[str, "CustomOp"] = {}
_PLUGINS_LOADED = False


class OpCheckError(AssertionError):
    """:func:`opcheck` found a problem with a custom operator."""


class CustomOp:
    """A user-defined primitive created by :func:`custom_op`. Call it like a function."""

    def __init__(self, name: str, forward: Callable[..., Any], backward: Optional[Callable] = None,
                 onnx_domain: Optional[str] = None, n_outputs: int = 1) -> None:
        if not name or any(c.isspace() for c in name):
            raise ValueError(f"invalid operator name {name!r}")
        if name in OP_REGISTRY and name not in _OPS:
            raise ValueError(f"operator name {name!r} is already used by a built-in op")
        if n_outputs != 1:
            raise NotImplementedError("custom ops currently return exactly one array")
        self.name = name
        self.forward_fn = forward
        self.backward_fn = backward
        self.onnx_domain = onnx_domain if onnx_domain is not None else (name.split("::")[0] if "::" in name else
                                                                        "ai.axyvora.custom")
        self.onnx_op_type = name.split("::")[-1].split(".")[-1]
        self.__doc__ = getattr(forward, "__doc__", None)
        self.__name__ = getattr(forward, "__name__", name)
        self.__module__ = getattr(forward, "__module__", __name__)
        op = self

        def _forward(ctx: Context, *arrays: Any, **attrs: Any) -> Any:
            return op.forward_fn(*arrays, **attrs)

        def _backward(ctx: Context, grad: Tensor) -> Any:
            if op.backward_fn is None:
                raise RuntimeError(f"custom op {op.name!r} has no backward; register one with "
                                   f"@{op.__name__}.register_backward")
            grads = op.backward_fn(ctx, grad)
            return grads if isinstance(grads, tuple) else (grads,) if not isinstance(grads, list) else tuple(grads)

        self.function: type[Function] = type(f"CustomOp[{name}]", (Function,), {
            "op_name": name, "forward": staticmethod(_forward), "backward": staticmethod(_backward),
            "differentiable": backward is not None, "__module__": self.__module__,
        })
        _OPS[name] = self
        self._register_default_onnx()

    # -- registration -------------------------------------------------------------------------- #
    def register_backward(self, fn: Callable[[Context, Tensor], Any]) -> Callable:
        """Decorator: ``fn(ctx, grad) -> grads`` (one per input; ``ctx.inputs``, ``ctx.attrs``, ``ctx.output``)."""
        self.backward_fn = fn
        self.function.differentiable = True
        return fn

    def register_onnx(self, fn: Callable) -> Callable:
        """Decorator: an ONNX lowering ``fn(builder, node) -> output name`` (see ``ax.onnx.register_op``)."""
        from .onnx.export import register_op

        register_op(self.name)(fn)
        return fn

    def _register_default_onnx(self) -> None:
        import importlib

        _ox = importlib.import_module(".onnx.export", __package__)

        if self.name in _ox._TRANSLATORS:
            return
        op = self

        def lower(b: Any, n: Any) -> str:
            attrs = {k: v for k, v in n.attrs.items() if v is not None}
            return b.node(op.onnx_op_type, n.inputs, domain=op.onnx_domain, **attrs)

        lower.__axyvora_custom_domain__ = True  # type: ignore[attr-defined]
        _ox._TRANSLATORS[self.name] = lower

    # -- calling ------------------------------------------------------------------------------- #
    def __call__(self, *inputs: Any, **attrs: Any) -> Tensor:
        ts = tuple(x if isinstance(x, Tensor) else _make(np.asarray(x)) for x in inputs)
        return self.function.apply(*ts, **attrs)

    def __repr__(self) -> str:
        grad = "differentiable" if self.backward_fn is not None else "no backward"
        return f"<custom op {self.name} ({grad}, ONNX domain {self.onnx_domain!r})>"


def custom_op(name: str, fn: Optional[Callable] = None, *, backward: Optional[Callable] = None,
              onnx_domain: Optional[str] = None) -> Any:
    """Define a custom primitive named ``name`` (``"namespace::op"`` is the convention).

    Use as ``@custom_op("ns::op")`` on the forward function, or ``custom_op("ns::op", fwd,
    backward=bwd)``. Defining the same name again replaces the earlier definition.
    """

    def make(f: Callable) -> CustomOp:
        return CustomOp(name, f, backward, onnx_domain)

    return make(fn) if fn is not None else make


def get_op(name: str) -> CustomOp:
    return _OPS[name]


def list_ops() -> list[str]:
    """Names of the custom ops defined in this process."""
    return sorted(_OPS)


def load_plugins(group: str = "axyvora.ops") -> list[str]:
    """Import every module registered under the ``group`` entry point; returns the names loaded.

    Uses :mod:`axyvora.plugins`: a plugin that fails to import is reported with a
    ``PluginWarning`` (and in ``axyvora.plugins.errors()``) and skipped, so one broken package
    cannot stop models that do not need it from loading.
    """
    global _PLUGINS_LOADED
    from . import plugins

    if group in plugins.GROUPS:
        loaded = sorted(plugins.load(group))
    else:  # a custom group: import each entry point's module
        loaded = [ep.name for ep in plugins.entry_points(group) if plugins._load_one(group, ep) is not None]
    _PLUGINS_LOADED = True
    return loaded


def _plugins_loaded() -> bool:
    return _PLUGINS_LOADED


# --------------------------------------------------------------------------- #
# opcheck
# --------------------------------------------------------------------------- #
def _close(a: np.ndarray, b: np.ndarray, rtol: float, atol: float) -> bool:
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def opcheck(op: CustomOp, *inputs: Any, rtol: float = 1e-4, atol: float = 1e-5,
            checks: tuple[str, ...] = ("forward", "attrs", "gradients", "jit", "export", "onnx"),
            **attrs: Any) -> dict[str, str]:
    """Test a custom op on example ``inputs``; raise :class:`OpCheckError` on the first failure.

    Checks: the forward returns an array and is deterministic; attributes are JSON-serialisable
    (needed for export); the backward matches finite differences in float64 (``gradcheck``);
    ``ax.jit`` and an exported ``.axm`` (saved, reloaded, run by ``InferenceSession``) give the
    eager result; ONNX export succeeds, and ONNX Runtime reproduces the result when the op is
    lowered to standard ONNX and ``onnxruntime`` is installed. Returns ``{check: "ok" | reason skipped}``.
    """
    import os
    import tempfile

    if not isinstance(op, CustomOp):
        raise TypeError("opcheck expects an op created with ax.library.custom_op")
    xs = [x if isinstance(x, Tensor) else _make(np.asarray(x)) for x in inputs]
    report: dict[str, str] = {}
    ref = op(*xs, **attrs).numpy()

    if "forward" in checks:
        if not isinstance(ref, np.ndarray):
            raise OpCheckError(f"{op.name}: forward must return an array, got {type(ref).__name__}")
        again = op(*xs, **attrs).numpy()
        if not np.array_equal(ref, again, equal_nan=True):
            raise OpCheckError(f"{op.name}: forward is not deterministic for identical inputs")
        report["forward"] = "ok"

    if "attrs" in checks:
        try:
            json.dumps(attrs)
        except TypeError as e:
            raise OpCheckError(f"{op.name}: attributes must be JSON-serialisable to export ({e})") from e
        report["attrs"] = "ok"

    if "gradients" in checks:
        float_idx = [i for i, x in enumerate(xs) if x.dtype.kind == "f"]
        if op.backward_fn is None:
            report["gradients"] = "skipped: no backward registered"
        elif not float_idx:
            report["gradients"] = "skipped: no floating-point inputs"
        else:
            from .autograd.gradcheck import gradcheck

            x64 = [_make(x.numpy().astype(np.float64)) if i in float_idx else x for i, x in enumerate(xs)]
            for i in float_idx:
                x64[i].requires_grad_(True)
            try:
                ok = gradcheck(lambda *a: op(*a, **attrs), tuple(x64), raise_exception=True)
            except Exception as e:  # noqa: BLE001 - re-raised as an OpCheckError with context
                raise OpCheckError(f"{op.name}: backward does not match finite differences: {e}") from e
            if not ok:
                raise OpCheckError(f"{op.name}: backward does not match finite differences")
            report["gradients"] = "ok"

    if "jit" in checks:
        from .jit import jit

        got = jit(lambda *a: op(*a, **attrs))(*xs).numpy()
        if not _close(got, ref, rtol, atol):
            raise OpCheckError(f"{op.name}: ax.jit result differs from eager")
        report["jit"] = "ok"

    prog = None
    if "export" in checks or "onnx" in checks:
        from .deploy import export, load_model

        prog = export(lambda *a: op(*a, **attrs), tuple(xs))
    if "export" in checks:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "op.axm")
            prog.save(path)
            out = load_model(path).run(*[x.numpy() for x in xs])
        out = out[0] if isinstance(out, (list, tuple)) else out
        if not _close(np.asarray(out), ref, rtol, atol):
            raise OpCheckError(f"{op.name}: exported .axm result differs from eager")
        report["export"] = "ok"

    if "onnx" in checks:
        import importlib

        _ox = importlib.import_module(".onnx.export", __package__)

        model_bytes = _ox.export(prog)
        custom = getattr(_ox._TRANSLATORS.get(op.name), "__axyvora_custom_domain__", False)
        if custom:
            report["onnx"] = f"ok (custom domain {op.onnx_domain!r}; needs a runtime kernel to execute)"
        else:
            try:
                import onnxruntime as ort
            except ImportError:
                report["onnx"] = "ok (export only: onnxruntime not installed)"
            else:
                sess = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
                feeds = {i.name: x.numpy() for i, x in zip(sess.get_inputs(), xs)}
                got = sess.run(None, feeds)[0]
                if not _close(np.asarray(got), ref, max(rtol, 1e-4), max(atol, 1e-5)):
                    raise OpCheckError(f"{op.name}: ONNX Runtime result differs from eager")
                report["onnx"] = "ok (ONNX Runtime matches)"
    return report
