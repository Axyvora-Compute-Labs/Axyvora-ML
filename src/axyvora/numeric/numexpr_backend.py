"""``numexpr``: fast element-wise expressions on NumPy arrays (multithreaded, no full-size temporaries).

NumExpr compiles an expression to its own virtual machine and evaluates it in cache-sized blocks on
several threads. It is chosen automatically for :func:`~axyvora.numeric.evaluate` on NumPy arrays of
at least :data:`AUTO_MIN_SIZE` elements, when the expression's functions and dtypes are ones NumExpr
supports *with NumPy's result dtype*.

Typing. NumPy computes a Python number next to a float32 array in float32 (the number is a "weak"
scalar: NEP 50, and value-based casting before NumPy 2). NumExpr types every float literal as
float64, so ``a * 0.5`` would come out float64 and ``a > 0.1`` would compare in float64 where NumPy
compares in float32 (the two disagree where ``a == float32(0.1)``). Such numbers, and variables
holding Python numbers, are therefore passed to NumExpr as float32 constants. Expressions that
NumExpr still types differently from NumPy run on NumPy instead, so results never change type with
the backend: NumExpr 2.14 computes ``maximum``, ``minimum``, ``hypot`` and ``sign`` of float32 in
float64, ``abs`` of int32 in float64, and int32 + float32 in float32 (NumPy: float64).
"""

from __future__ import annotations

import threading
from typing import Any, Optional

import numpy as np

from ._base import Backend
from ._expr import Expr, float32_numbers

__all__ = ["NumexprBackend", "backend", "AUTO_MIN_SIZE", "set_threads"]

#: smallest output (elements) for which automatic selection uses NumExpr: measured 2.4x NumPy's speed at
#: 2^14 elements, a tie at 2^12 (docs/numeric-benchmarks.md)
AUTO_MIN_SIZE = 2**14
_DTYPES = {np.dtype(t) for t in (np.bool_, np.int32, np.int64, np.float32, np.float64, np.complex64, np.complex128)}


class NumexprBackend(Backend):
    name = "numexpr"
    family = "numpy"
    requires = ("numexpr",)
    extra = "cpu"
    ops = frozenset({"evaluate"})
    summary = "element-wise expressions, multithreaded, blockwise (no temporaries)"

    def __init__(self) -> None:
        super().__init__()
        self._plans: dict = {}
        self._plans_lock = threading.Lock()

    def check(self, op: str, args: tuple, kwargs: dict, auto: bool) -> Optional[str]:
        if op != "evaluate":
            return f"numexpr does not implement {op}"
        expr, env, out = args
        missing = expr.functions - set(self.load()["numexpr"].expressions.functions)
        if missing:
            return f"numexpr {self.version()} lacks {', '.join(sorted(missing))}"
        arrays = [v for v in env.values() if isinstance(v, np.ndarray)]
        if not arrays:
            return "numexpr needs at least one array"
        bad = {str(a.dtype) for a in arrays if a.dtype not in _DTYPES}
        if bad:
            return f"numexpr does not support {', '.join(sorted(bad))}"
        if out is not None and not (isinstance(out, np.ndarray) and out.flags.c_contiguous):
            return "numexpr writes only into C-contiguous NumPy arrays"
        if auto and int(np.prod(np.broadcast_shapes(*(a.shape for a in arrays)), dtype=np.int64)) < AUTO_MIN_SIZE:
            return f"fewer than {AUTO_MIN_SIZE} elements: NumPy is as fast"
        return self._plan(expr, env)[0] or None

    def _plan(self, expr: Expr, env: dict) -> tuple:
        """``(reason, text, constants)``, worked out once per expression and input types; ``reason`` is
        empty when NumExpr gives NumPy's result dtype."""
        key = (expr.text, tuple((k, v.dtype.str if isinstance(v, np.ndarray) else type(v).__name__)
                                for k, v in env.items()))
        plan = self._plans.get(key)
        if plan is None:
            try:
                with np.errstate(all="ignore"):
                    text, constants, want = typed_text(expr, env)
                    small = {k: (np.ones(2, dtype=v.dtype) if isinstance(v, np.ndarray) else v) for k, v in env.items()}
                    got = np.asarray(self.load()["numexpr"].evaluate(text, local_dict=_bind(small, constants))).dtype
                reason = "" if got == want else f"numexpr types this expression as {got}, NumPy as {want}"
                plan = (reason, text, constants)
            except Exception as e:  # noqa: BLE001 - NumExpr refuses some operand types
                plan = (f"numexpr cannot evaluate it ({type(e).__name__}: {e})", "", {})
            with self._plans_lock:
                if len(self._plans) > 1024:
                    self._plans.clear()
                self._plans[key] = plan
        return plan

    def evaluate(self, expr: Expr, env: dict, out: Any, max_memory: Optional[int]) -> Any:
        _, text, constants = self._plan(expr, env)
        return self.load()["numexpr"].evaluate(text, local_dict=_bind(env, constants), out=out)


def _bind(env: dict, constants: dict) -> dict:
    if not constants:
        return env
    bound = dict(env)
    for name, (kind, source, dtype) in constants.items():
        bound[name] = dtype(env[source] if kind == "var" else source)
    return bound


def typed_text(expr: Expr, env: dict) -> tuple:
    """``(text, constants, dtype)``: NumExpr text in which each Python number next to float32 data is
    a typed constant ``_c0, _c1, ...`` (user variables cannot start with ``_``): float32 where NumPy
    computes it in float32, float64 where NumPy 1.x widens it (NumExpr would otherwise compute an
    integer literal next to float32 data in float32). ``constants`` maps each name to
    ``(kind, source, type)``; ``dtype`` is NumPy's result dtype."""
    wide: list = []
    numbers, dtype = float32_numbers(expr, env, wide)
    typed = [(node, source, np.float32) for node, source in numbers]
    typed += [(node, source, np.float64) for node, source in wide]
    names = {id(node): f"_c{i}" for i, (node, _, _) in enumerate(typed)}
    constants = {f"_c{i}": (*source, t) for i, (_, source, t) in enumerate(typed)}
    return expr.render(replace=names), constants, dtype


def set_threads(n: int) -> int:
    """Set NumExpr's thread count; returns the previous one."""
    return int(backend.load()["numexpr"].set_num_threads(int(n)))


backend = NumexprBackend()
