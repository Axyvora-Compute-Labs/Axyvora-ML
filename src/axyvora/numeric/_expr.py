"""Element-wise expressions: one small, safe language for every backend.

``parse("2*a + where(b > 0, sqrt(b), 0)")`` validates the text against a whitelist and returns an
:class:`Expr`. The same tree is then

* interpreted with an array namespace (NumPy, CuPy, ``jax.numpy``, ``dask.array``): :meth:`Expr.interpret`;
* rendered as a NumExpr string: :meth:`Expr.render`;
* rendered as a scalar Python function for ``numba.vectorize``: :meth:`Expr.scalar_source`.

The language: numbers, variable names, ``+ - * / **``, unary ``-``/``+``, comparisons, ``& | ~`` on
booleans, parentheses, the constant ``pi`` and the functions in :data:`FUNCTIONS`. Nothing else
parses: no attribute access, indexing, keyword arguments, ``and``/``or``, lambdas or comprehensions,
so evaluating untrusted text cannot reach anything outside this list.
"""

from __future__ import annotations

import ast
import math
import threading
from typing import Any, Callable, Optional

import numpy as np

__all__ = ["Expr", "parse", "FUNCTIONS", "ExpressionError", "float32_numbers", "probe_dtype"]


class ExpressionError(ValueError):
    """The text is not a valid expression of this language."""


#: function name -> number of arguments
FUNCTIONS = {
    "sin": 1, "cos": 1, "tan": 1, "arcsin": 1, "arccos": 1, "arctan": 1, "arctan2": 2,
    "sinh": 1, "cosh": 1, "tanh": 1, "arcsinh": 1, "arccosh": 1, "arctanh": 1,
    "exp": 1, "expm1": 1, "log": 1, "log10": 1, "log1p": 1, "log2": 1, "sqrt": 1,
    "abs": 1, "floor": 1, "ceil": 1, "sign": 1, "isnan": 1, "isfinite": 1, "isinf": 1,
    "where": 3, "maximum": 2, "minimum": 2, "hypot": 2, "copysign": 2,
}
CONSTANTS = {"pi": math.pi}

_BINOPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "**", ast.BitAnd: "&",
           ast.BitOr: "|"}
_CMPOPS = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}
_UNARY = {ast.USub: "-", ast.UAdd: "+", ast.Invert: "~"}
_PY_OPS = {
    "+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": lambda a, b: a / b,
    "**": lambda a, b: a ** b, "&": lambda a, b: a & b, "|": lambda a, b: a | b, "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b, "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}
_MAX_LENGTH = 10_000
_MAX_NODES = 2_000

# Nodes are tuples: ("num", value) | ("var", name) | ("un", op, x) | ("bin", op, left, right)
#                   | ("call", name, (args...))


def _convert(node: ast.AST, count: list) -> tuple:
    count[0] += 1
    if count[0] > _MAX_NODES:
        raise ExpressionError(f"expression too long (more than {_MAX_NODES} terms)")
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool) or not isinstance(v, (int, float, complex)):
            raise ExpressionError(f"unsupported constant {v!r}: only numbers")
        return ("num", v)
    if isinstance(node, ast.Name):
        if node.id in CONSTANTS:
            return ("const", node.id)
        if node.id.startswith("_"):
            raise ExpressionError(f"variable names may not start with '_': {node.id!r}")
        return ("var", node.id)
    if isinstance(node, ast.UnaryOp):
        op = _UNARY.get(type(node.op))
        if op is None:
            raise ExpressionError("'not' is not supported: use '~' on boolean arrays")
        return ("un", op, _convert(node.operand, count))
    if isinstance(node, ast.BinOp):
        op = _BINOPS.get(type(node.op))
        if op is None:
            raise ExpressionError(f"operator {type(node.op).__name__} is not supported (allowed: + - * / ** & |)")
        return ("bin", op, _convert(node.left, count), _convert(node.right, count))
    if isinstance(node, ast.Compare):
        if len(node.ops) != 1:
            raise ExpressionError("chained comparisons such as 'a < b < c' are not supported: use (a < b) & (b < c)")
        op = _CMPOPS.get(type(node.ops[0]))
        if op is None:
            raise ExpressionError(f"comparison {type(node.ops[0]).__name__} is not supported")
        return ("bin", op, _convert(node.left, count), _convert(node.comparators[0], count))
    if isinstance(node, ast.BoolOp):
        raise ExpressionError("'and'/'or' are not supported: use '&' and '|' with parentheses")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
            name = node.func.id if isinstance(node.func, ast.Name) else ast.dump(node.func)
            raise ExpressionError(f"unknown function {name!r}; available: {', '.join(sorted(FUNCTIONS))}")
        if node.keywords or any(isinstance(a, ast.Starred) for a in node.args):
            raise ExpressionError(f"{node.func.id}() takes positional arguments only")
        arity = FUNCTIONS[node.func.id]
        if len(node.args) != arity:
            raise ExpressionError(f"{node.func.id}() takes {arity} argument(s), got {len(node.args)}")
        return ("call", node.func.id, tuple(_convert(a, count) for a in node.args))
    raise ExpressionError(f"{type(node).__name__} is not allowed in an expression")


def _peak(node: tuple) -> tuple:
    """``(peak, result)``: most temporaries alive while evaluating ``node`` left to right, and whether
    its own result is a new temporary (variables and numbers are not)."""
    kind = node[0]
    if kind in ("num", "var", "const"):
        return 0, 0
    children = [node[2]] if kind == "un" else [node[2], node[3]] if kind == "bin" else list(node[2])
    peak, held = 0, 0
    for child in children:
        p, r = _peak(child)
        peak = max(peak, held + p)
        held += r
    return max(peak, held + 1), 1


class Expr:
    """A parsed, validated expression. Create it with :func:`parse`."""

    __slots__ = ("text", "tree", "variables", "_compiled", "_lock")

    def __init__(self, text: str, tree: tuple) -> None:
        self.text = text
        self.tree = tree
        names: list = []
        self._collect(tree, names)
        #: variable names in order of first appearance
        self.variables = tuple(dict.fromkeys(names))
        self._compiled: dict = {}
        self._lock = threading.Lock()

    def _collect(self, node: tuple, out: list) -> None:
        if node[0] == "var":
            out.append(node[1])
        elif node[0] == "un":
            self._collect(node[2], out)
        elif node[0] == "bin":
            self._collect(node[2], out)
            self._collect(node[3], out)
        elif node[0] == "call":
            for a in node[2]:
                self._collect(a, out)

    @property
    def functions(self) -> set:
        """Names of the functions the expression calls."""
        found: set = set()

        def walk(node: tuple) -> None:
            if node[0] == "call":
                found.add(node[1])
                for a in node[2]:
                    walk(a)
            elif node[0] == "un":
                walk(node[2])
            elif node[0] == "bin":
                walk(node[2])
                walk(node[3])

        walk(self.tree)
        return found

    @property
    def temporaries(self) -> int:
        """Most full-size temporary arrays alive at once when the tree is interpreted (memory planning)."""
        return _peak(self.tree)[0]

    # -- interpretation with an array namespace ------------------------------------------------------ #
    def interpret(self, xp: Any, env: dict) -> Any:
        """Evaluate with the namespace ``xp`` (``numpy``, ``cupy``, ``jax.numpy``, ``dask.array``)."""
        fn = self._compiled.get(id(xp))
        if fn is None:
            with self._lock:
                fn = self._compiled.get(id(xp))
                if fn is None:
                    fn = self._compiled[id(xp)] = (xp, self._build(self.tree, xp))
        return fn[1](env)

    def _build(self, node: tuple, xp: Any) -> Callable:
        kind = node[0]
        if kind == "num":
            v = node[1]
            return lambda env: v
        if kind == "const":
            v = CONSTANTS[node[1]]
            return lambda env: v
        if kind == "var":
            name = node[1]
            return lambda env: env[name]
        if kind == "un":
            x = self._build(node[2], xp)
            if node[1] == "-":
                return lambda env: -x(env)
            if node[1] == "+":
                return lambda env: +x(env)
            invert = xp.invert
            return lambda env: invert(x(env))
        if kind == "bin":
            left, right, op = self._build(node[2], xp), self._build(node[3], xp), _PY_OPS[node[1]]
            return lambda env: op(left(env), right(env))
        fn = _function(xp, node[1])
        args = [self._build(a, xp) for a in node[2]]
        if len(args) == 1:
            a0 = args[0]
            return lambda env: fn(a0(env))
        if len(args) == 2:
            a0, a1 = args
            return lambda env: fn(a0(env), a1(env))
        a0, a1, a2 = args
        return lambda env: fn(a0(env), a1(env), a2(env))

    # -- rendering ---------------------------------------------------------------------------------- #
    def render(self, name: Callable[[str], str] = str, replace: Optional[dict] = None) -> str:
        """Fully parenthesised text (NumExpr syntax); ``name`` maps variable names and ``replace`` maps
        ``id(node)`` to the text that stands for that sub-tree (see :func:`float32_numbers`)."""
        return self._render(self.tree, name, replace or {})

    def _render(self, node: tuple, name: Callable[[str], str], replace: dict) -> str:
        if id(node) in replace:
            return replace[id(node)]
        kind = node[0]
        if kind == "num":
            return repr(node[1])
        if kind == "const":
            return repr(CONSTANTS[node[1]])
        if kind == "var":
            return name(node[1])
        if kind == "un":
            return f"({node[1]}{self._render(node[2], name, replace)})"
        if kind == "bin":
            return f"({self._render(node[2], name, replace)} {node[1]} {self._render(node[3], name, replace)})"
        return f"{node[1]}({', '.join(self._render(a, name, replace) for a in node[2])})"

    def scalar_source(self, fname: str = "_kernel", replace: Optional[dict] = None) -> str:
        """Source of a scalar function ``fname(v_<name>, ...)`` for ``numba.vectorize`` (uses ``np``);
        ``replace`` as in :meth:`render`."""
        args = ", ".join(f"v_{v}" for v in self.variables)
        return f"def {fname}({args}):\n    return {self._scalar(self.tree, replace or {})}\n"

    def _scalar(self, node: tuple, replace: dict) -> str:
        if id(node) in replace:
            return replace[id(node)]
        kind = node[0]
        if kind == "num":
            return repr(node[1])
        if kind == "const":
            return repr(CONSTANTS[node[1]])
        if kind == "var":
            return f"v_{node[1]}"
        if kind == "un":
            inner = self._scalar(node[2], replace)
            return f"np.invert({inner})" if node[1] == "~" else f"({node[1]}{inner})"
        if kind == "bin":
            left, right = self._scalar(node[2], replace), self._scalar(node[3], replace)
            if node[1] == "&":
                return f"np.bitwise_and({left}, {right})"
            if node[1] == "|":
                return f"np.bitwise_or({left}, {right})"
            return f"({left} {node[1]} {right})"
        args = [self._scalar(a, replace) for a in node[2]]
        if node[1] == "where":
            return f"({args[1]} if {args[0]} else {args[2]})"
        return f"np.{_NP_NAME.get(node[1], node[1])}({', '.join(args)})"

    def __repr__(self) -> str:
        return f"Expr({self.text!r})"


_NP_NAME = {"abs": "absolute"}


def _function(xp: Any, name: str) -> Callable:
    fn = getattr(xp, name, None)
    if fn is None and name == "abs":
        fn = getattr(xp, "absolute", None)
    if fn is None:
        raise ExpressionError(f"{getattr(xp, '__name__', xp)!s} has no function {name!r}")
    return fn


_CACHE: dict = {}
_CACHE_LOCK = threading.Lock()


def parse(text: Any) -> Expr:
    """Parse and validate ``text``; an :class:`Expr` passes through. Results are cached by text."""
    if isinstance(text, Expr):
        return text
    if not isinstance(text, str):
        raise TypeError(f"an expression is a string, not {type(text).__name__}")
    expr = _CACHE.get(text)
    if expr is not None:
        return expr
    if len(text) > _MAX_LENGTH:
        raise ExpressionError(f"expression longer than {_MAX_LENGTH} characters")
    try:
        node = ast.parse(text.strip(), mode="eval")
    except SyntaxError as e:
        raise ExpressionError(f"invalid expression {text!r}: {e.msg}") from None
    expr = Expr(text, _convert(node.body, [0]))
    with _CACHE_LOCK:
        if len(_CACHE) > 512:
            _CACHE.clear()
        _CACHE[text] = expr
    return expr


def probe_dtype(expr: Expr, env: dict) -> np.dtype:
    """The NumPy result dtype of ``expr`` for these inputs, found on one-element arrays."""
    small = {k: (np.zeros(1, dtype=v.dtype) if isinstance(v, np.ndarray) else v) for k, v in env.items()}
    with np.errstate(all="ignore"):
        return np.asarray(expr.interpret(np, small)).dtype


def _weak(v: Any) -> bool:
    """A Python int or float: NumPy lets the array next to it choose the type."""
    return isinstance(v, (int, float)) and not isinstance(v, (bool, np.generic))


def _is_float32(v: Any) -> bool:
    return isinstance(v, np.ndarray) and v.dtype == np.float32


def _exact_power(v: Any) -> bool:
    """Exponents NumExpr turns into multiplications or a square root, keeping the base's dtype."""
    return float(v).is_integer() or abs(v) == 0.5


def float32_numbers(expr: Expr, env: dict, wide: Optional[list] = None) -> tuple:
    """``(numbers, dtype)``: the Python numbers in ``expr`` that NumPy computes in float32 for these
    inputs, and NumPy's result dtype.

    NumPy computes a Python number next to a float32 array in float32 (the number is a "weak" scalar:
    NEP 50; before NumPy 2, value-based casting does so only for numbers that fit in float32). NumExpr
    and Numba type a float literal as float64: ``a * 0.5`` comes out float64, and ``a > 0.1`` compares
    in float64 where NumPy compares in float32 (the two disagree where ``a == float32(0.1)``). Backends
    that compile the expression pass each number listed here as a float32 constant. ``numbers`` holds
    ``(node, source)`` pairs: ``source`` is ``("num", value)`` for a literal or arithmetic on literals
    (computed in Python, as NumPy does) and ``("var", name)`` for a variable holding a Python number.
    NumPy itself, run on one-element arrays, decides every type.

    ``wide``, if given, receives the ``(node, source)`` pairs of Python numbers next to float32 data
    that NumPy computes in float64 instead: under NumPy 1.x, numbers that do not fit in float32.
    """

    small = {k: (np.ones(1, dtype=v.dtype) if isinstance(v, np.ndarray) else v) for k, v in env.items()}
    numbers: list = []

    def float32_scalar(node: tuple, source: tuple) -> bool:
        # NumPy 2 keeps every Python number next to float32 data in float32; NumPy 1.x does so only
        # when the value fits (value-based casting: float32 == 16777217 compares in float64 there).
        # result_type applies the rules of the NumPy that is installed.
        v = source[1] if source[0] == "num" else small[source[1]]
        if np.result_type(np.float32, v) == np.float32:
            return True
        if wide is not None:
            wide.append((node, source))
        return False

    def walk(node: tuple) -> tuple:  # (value on the small inputs, source if a Python number)
        kind = node[0]
        if kind in ("num", "const"):
            v = node[1] if kind == "num" else CONSTANTS[node[1]]
            return v, ("num", v) if _weak(v) else None
        if kind == "var":
            v = small[node[1]]
            return v, ("var", node[1]) if _weak(v) else None
        if kind == "un":
            v, source = walk(node[2])
            value = np.invert(v) if node[1] == "~" else -v if node[1] == "-" else +v
            return value, ("num", value) if source and source[0] == "num" and _weak(value) else None
        if kind == "bin":
            op, left, right = node[1], node[2], node[3]
            (lv, ls), (rv, rs) = walk(left), walk(right)
            value = _PY_OPS[op](lv, rv)
            if ls and rs:  # arithmetic on Python numbers stays a Python number
                return value, ("num", value) if ls[0] == rs[0] == "num" and _weak(value) else None
            if ls and _is_float32(rv) and float32_scalar(left, ls):
                numbers.append((left, ls))
            if rs and _is_float32(lv) and not (op == "**" and rs[0] == "num" and _exact_power(rs[1])) \
                    and float32_scalar(right, rs):
                numbers.append((right, rs))
            return value, None
        parts = [walk(a) for a in node[2]]
        value = _function(np, node[1])(*(p[0] for p in parts))
        peers = (1, 2) if node[1] == "where" else tuple(range(len(parts)))  # not where's condition
        for i in peers:
            if parts[i][1] and any(_is_float32(parts[j][0]) for j in peers if j != i) \
                    and float32_scalar(node[2][i], parts[i][1]):
                numbers.append((node[2][i], parts[i][1]))
        return value, None

    with np.errstate(all="ignore"):
        value, _ = walk(expr.tree)
    return numbers, np.asarray(value).dtype
