"""SymPy with ``axyvora.numeric``: symbolic expressions as numerical code on each backend, and symbolic
derivatives as a cross-check of automatic differentiation."""

import numpy as np
import pytest

import axyvora.numeric as nx
from _numeric_support import require, require_module


@pytest.fixture
def sp():
    return require_module("sympy")


@pytest.fixture
def sy(sp):
    from axyvora.numeric import symbolic

    nx.set_backend("auto")
    return symbolic


def test_expressions_become_evaluate_text_with_the_same_values(sp, sy):
    x, y = sp.symbols("x y")
    cases = [
        sp.sin(x) * sp.exp(-y ** 2) + sp.Max(x, y),
        sp.sqrt(x ** 2 + y ** 2) / (1 + sp.Abs(x)),
        sp.Piecewise((x ** 2, x > 0.5), (-y, True)),
        sp.log(y + 2, 10) + sp.atan2(x, y) + sp.pi * sp.E,
        sp.Min(x, y, 0.25),  # n-ary Min becomes nested minimum()
        sp.Rational(1, 3) * x + sp.floor(4 * y) + sp.cosh(x) ** 2,
    ]
    xv, yv = np.linspace(-1, 1, 101), np.linspace(0.1, 2, 101)
    for expr in cases:
        text = sy.to_expression(expr)
        got = nx.evaluate(text, x=xv, y=yv)
        # reference: SymPy's scalar "math" printer, element by element (SymPy 1.11's NumPy printer
        # writes Min(x, y, 0.25) as amin((0.25, x, y)), which fails on a scalar next to arrays)
        want = np.broadcast_to(np.vectorize(sp.lambdify((x, y), expr, "math"), otypes=[float])(xv, yv), got.shape)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15, err_msg=text)
        np.testing.assert_allclose(sy.evaluate(expr, x=xv, y=yv), want, rtol=1e-12, atol=1e-15)


def test_parts_without_a_counterpart_are_refused(sp, sy):
    x = sp.symbols("x")
    with pytest.raises(nx.ExpressionError, match="no counterpart"):
        sy.to_expression(sp.gamma(x))
    with pytest.raises(nx.ExpressionError, match="two-branch"):
        sy.to_expression(sp.Piecewise((x, x > 0), (2 * x, x > -1), (0, True)))
    with pytest.raises(nx.ExpressionError, match="not a valid variable name"):
        sy.to_expression(sp.Symbol("_hidden") + 1)


@pytest.mark.parametrize("backend", ["numpy", "numexpr", "dask", "jax", "axyvora"])
def test_lambdify_runs_on_each_backend(sp, sy, backend):
    x, y = sp.symbols("x y")
    expr = sp.sin(x) * sp.exp(-y ** 2) + x * y
    xv, yv = np.linspace(0, 1, 50), np.linspace(-1, 1, 50)
    want = np.sin(xv) * np.exp(-yv ** 2) + xv * yv
    if backend == "numexpr":
        require_module("numexpr")
    elif backend in ("dask", "jax"):
        require(backend)  # before lambdify, which imports the module
    fn = sy.lambdify(expr, (x, y), backend=backend)
    if backend in ("numpy", "numexpr"):
        got = fn(xv, yv)
    elif backend == "dask":
        lazy = fn(nx.to_backend(xv, "dask", chunks=10), nx.to_backend(yv, "dask", chunks=10))
        assert nx.backend_of(lazy) == "dask"  # NumPy functions on Dask arrays stay lazy
        got = nx.to_numpy(lazy)
    elif backend == "jax":
        out = fn(nx.to_backend(xv, "jax", dtype=np.float32), nx.to_backend(yv, "jax", dtype=np.float32))
        assert nx.backend_of(out) == "jax"
        np.testing.assert_allclose(np.asarray(out), want, rtol=1e-5, atol=1e-6)
        return
    else:
        import axyvora as ax

        out = fn(ax.tensor(xv), ax.tensor(yv))
        assert nx.backend_of(out) == "axyvora"
        got = nx.to_numpy(out)
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_symbolic_and_automatic_gradients_agree(sp, sy):
    x, y = sp.symbols("x y")
    expr = sp.sin(x) * sp.exp(-y ** 2) + x ** 3 * y
    symbolic = sy.lambdify(sy.gradient(expr, (x, y)), (x, y))
    xv, yv = np.array([0.3, -1.2, 2.0]), np.array([0.5, 0.1, -0.7])

    def f(u, w):
        xp = nx.array_namespace(u)
        return xp.sum(xp.sin(u) * xp.exp(-w ** 2) + u ** 3 * w)

    want = symbolic(xv, yv)
    for got in [nx.grad(f, argnums=(0, 1))(xv, yv)]:  # NumPy inputs: Axyvora's autograd
        np.testing.assert_allclose(got[0], want[0], rtol=1e-12)
        np.testing.assert_allclose(got[1], want[1], rtol=1e-12)
    require("jax")
    from axyvora.numeric import jax_backend as jb

    before = jb.x64_enabled()
    jb.enable_x64()
    try:
        gx, gy = nx.grad(f, argnums=(0, 1))(nx.to_backend(xv, "jax"), nx.to_backend(yv, "jax"))
    finally:
        jb.enable_x64(before)
    np.testing.assert_allclose(np.asarray(gx), want[0], rtol=1e-12)
    np.testing.assert_allclose(np.asarray(gy), want[1], rtol=1e-12)
