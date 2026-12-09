"""Symbolic mathematics with SymPy, turned into fast numerical code on any backend.

* :func:`lambdify` compiles a SymPy expression to a function on NumPy, JAX, CuPy, NumExpr, Dask
  (NumPy functions on Dask arrays stay lazy) or Axyvora tensors (differentiable).
* :func:`to_expression` converts it to the text of :func:`axyvora.numeric.evaluate`, so it can run
  through every backend's expression engine, including Numba's fused ufuncs.
* :func:`gradient` differentiates symbolically, a cross-check for automatic differentiation::

      import sympy as sp
      x, y = sp.symbols("x y")
      f = sp.sin(x) * sp.exp(-y**2)
      fn = lambdify(f, (x, y), backend="jax")
      df = lambdify(gradient(f, (x, y)), (x, y))

Install: ``pip install "axyvora-ml[symbolic]"``.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

from ._base import BackendUnavailable, install_hint
from ._expr import FUNCTIONS, ExpressionError

__all__ = ["lambdify", "to_expression", "gradient", "evaluate"]

_SYMPY_FUNCTIONS = {
    "sin": "sin", "cos": "cos", "tan": "tan", "asin": "arcsin", "acos": "arccos", "atan": "arctan",
    "atan2": "arctan2", "sinh": "sinh", "cosh": "cosh", "tanh": "tanh", "asinh": "arcsinh", "acosh": "arccosh",
    "atanh": "arctanh", "exp": "exp", "log": "log", "Abs": "abs", "floor": "floor", "ceiling": "ceil",
    "sign": "sign", "Max": "maximum", "Min": "minimum",
}


def _sp() -> Any:
    try:
        import sympy
    except ImportError as e:
        raise BackendUnavailable(f"SymPy is not installed: {install_hint('symbolic')}") from e
    return sympy


def _axyvora_namespace() -> dict:
    import axyvora as ax

    names = {"arcsin": "asin", "arccos": "acos", "arctan": "atan", "arcsinh": "asinh", "arccosh": "acosh",
             "arctanh": "atanh", "abs": "Abs", "ceil": "ceiling"}
    found = {}
    for ours in FUNCTIONS:
        fn = getattr(ax, ours, None)
        if fn is not None:
            found[names.get(ours, ours)] = fn
    return found


def lambdify(expr: Any, symbols: Sequence[Any], backend: str = "numpy") -> Callable:
    """A function of ``symbols`` that evaluates ``expr`` (or a list of expressions) on ``backend``:
    ``"numpy"``, ``"jax"``, ``"cupy"``, ``"numexpr"``, ``"dask"`` or ``"axyvora"``."""
    sp = _sp()
    if backend in ("numpy", "dask"):
        modules: Any = "numpy"
    elif backend in ("jax", "cupy", "numexpr"):
        modules = backend
    elif backend == "axyvora":
        modules = [_axyvora_namespace()]
    else:
        raise ValueError(f"lambdify backends: numpy, jax, cupy, numexpr, dask, axyvora; not {backend!r}")
    return sp.lambdify(symbols, expr, modules=modules)


def gradient(expr: Any, symbols: Sequence[Any]) -> list:
    """``[d expr / d s for s in symbols]``, symbolically."""
    sp = _sp()
    return [sp.diff(expr, s) for s in symbols]


def to_expression(expr: Any) -> str:
    """The text of ``expr`` in the language of :func:`axyvora.numeric.evaluate`.

    Raises :class:`~axyvora.numeric.ExpressionError` for parts that language lacks (integrals,
    special functions, piecewise definitions with more than two branches).
    """
    sp = _sp()

    def render(e: Any) -> str:
        if e.is_Symbol:
            if not e.name.isidentifier() or e.name.startswith("_"):
                raise ExpressionError(f"symbol name {e.name!r} is not a valid variable name")
            return e.name
        if e is sp.pi:
            return "pi"
        if e.is_Integer:
            return str(int(e))
        if e.is_Number or e is sp.E:
            value = complex(e.evalf(17)) if e.is_complex and not e.is_real else float(e.evalf(17))
            return repr(value)
        if e.is_Add:
            return "(" + " + ".join(render(a) for a in e.args) + ")"
        if e.is_Mul:
            return "(" + " * ".join(render(a) for a in e.args) + ")"
        if e.is_Pow:
            base, power = e.args
            if power == sp.Rational(1, 2):
                return f"sqrt({render(base)})"
            return f"({render(base)} ** {render(power)})"
        if isinstance(e, sp.Piecewise):
            pieces = e.args
            if len(pieces) == 2 and pieces[1].cond == sp.true:
                return f"where({render(pieces[0].cond)}, {render(pieces[0].expr)}, {render(pieces[1].expr)})"
            raise ExpressionError("only two-branch Piecewise expressions (if/else) are supported")
        if isinstance(e, sp.core.relational.Relational):
            return f"({render(e.lhs)} {e.rel_op} {render(e.rhs)})"
        name = type(e).__name__
        if name in _SYMPY_FUNCTIONS:
            ours = _SYMPY_FUNCTIONS[name]
            args = [render(a) for a in e.args]
            if ours in ("maximum", "minimum") and len(args) > 2:  # fold n-ary Max/Min
                out = args[0]
                for a in args[1:]:
                    out = f"{ours}({out}, {a})"
                return out
            if ours == "log" and len(args) == 2:
                return f"(log({args[0]}) / log({args[1]}))"
            return f"{ours}({', '.join(args)})"
        raise ExpressionError(f"SymPy {name} has no counterpart in axyvora.numeric.evaluate")

    return render(sp.sympify(expr))


def evaluate(expr: Any, *, backend: Optional[str] = None, **values: Any) -> Any:
    """``axyvora.numeric.evaluate(to_expression(expr), backend=backend, **values)``."""
    from ._ops import evaluate as _evaluate

    return _evaluate(to_expression(expr), backend=backend, **values)
