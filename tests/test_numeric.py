"""Tests for ``axyvora.numeric`` that need nothing beyond NumPy: detection, conversion, the
expression language, the NumPy reference backend, selection and fallback, transforms and memory.

The optional backends have their own files (test_numeric_backends.py, test_numeric_jax.py,
test_numeric_dask.py, test_numeric_symbolic.py, test_numeric_gpu.py).
"""

import math
import sys
import threading
import tracemalloc
import warnings

import numpy as np
import pytest

import axyvora as ax
import axyvora.numeric as nx
from axyvora.numeric import _kernels, _registry
from axyvora.numeric._base import Backend
from axyvora.numeric._compiled import KernelBackend
from axyvora.numeric._expr import ExpressionError, parse
from axyvora.numeric.numpy_backend import moving_reference

RNG = np.random.default_rng(1234)


@pytest.fixture(autouse=True)
def _fresh_selection():
    """Each test starts with automatic selection and fallback warnings not yet shown."""
    nx.set_backend("auto")
    _registry._warned.clear()
    yield
    nx.set_backend("auto")


def _with_nans(shape, frac=0.15, dtype=np.float64):
    x = RNG.standard_normal(shape).astype(dtype)
    x[RNG.random(shape) < frac] = np.nan
    return x


# -- detection ---------------------------------------------------------------------------------------- #
def test_backend_of_reads_the_array_type():
    assert nx.backend_of(np.ones(3)) == "numpy"
    assert nx.backend_of(np.float32(1)) == "numpy"
    assert nx.backend_of(1.5) is None and nx.backend_of([1, 2]) is None and nx.backend_of((1,)) is None
    assert nx.backend_of(ax.as_tensor(np.ones(2))) == "axyvora"

    class ArrayLike:
        def __array__(self, dtype=None, copy=None):
            return np.zeros(2)

    assert nx.backend_of(ArrayLike()) is None
    with pytest.raises(nx.BackendMismatch, match="not an array type"):
        nx.backend_of(object())


def test_memmaps_are_numpy_arrays(tmp_path):
    m = np.memmap(tmp_path / "a.bin", dtype=np.float64, mode="w+", shape=(10,))
    assert nx.backend_of(m) == "numpy"


def test_families_are_never_mixed_implicitly():
    t = ax.as_tensor(np.ones(3))
    with pytest.raises(nx.BackendMismatch, match="mixed"):
        nx.matmul(np.ones((2, 3)), t)
    with pytest.raises(nx.BackendMismatch, match="tensor.numpy"):
        nx.nansum(t)


# -- conversion ----------------------------------------------------------------------------------------- #
def test_to_backend_numpy_copy_semantics():
    a = np.arange(6.0)
    assert nx.to_backend(a, "numpy") is a
    assert not np.shares_memory(nx.to_backend(a, "numpy", copy=True), a)
    b = nx.to_backend(a, "numpy", dtype=np.float32)
    assert b.dtype == np.float32 and not np.shares_memory(a, b)
    with pytest.raises(nx.ConversionError, match="needs a copy"):
        nx.to_backend(a, "numpy", dtype=np.float32, copy=False)
    assert nx.to_backend([1.0, 2.0], "numpy").dtype == np.float64
    assert nx.to_numpy(a) is a


def test_to_backend_axyvora_shares_memory_unless_asked():
    a = np.arange(4.0)
    t = nx.to_backend(a, "axyvora")
    assert isinstance(t, ax.Tensor) and np.shares_memory(t.numpy(), a)
    t2 = nx.to_backend(a, "axyvora", copy=True)
    assert not np.shares_memory(t2.numpy(), a)
    back = nx.to_numpy(t)
    assert np.shares_memory(back, a)
    assert not np.shares_memory(nx.to_numpy(t, copy=True), a)
    assert nx.to_backend(t, "axyvora") is t


def test_accelerator_names_mean_their_family():
    a = np.arange(3.0)
    assert nx.to_backend(a, "numba") is a  # Numba computes on NumPy arrays
    with pytest.raises(ValueError, match="unknown backend"):
        nx.to_backend(a, "fortran")


def test_array_namespace():
    assert nx.array_namespace(np.ones(2), 3.0) is np
    assert nx.array_namespace(ax.as_tensor(np.ones(2))) is ax
    with pytest.raises(nx.BackendMismatch):
        nx.array_namespace(np.ones(2), ax.as_tensor(np.ones(2)))


# -- the expression language ---------------------------------------------------------------------------- #
@pytest.mark.parametrize("text, reference", [
    ("2*a + 3*b**2", lambda a, b: 2 * a + 3 * b ** 2),
    ("where(a > 0, sqrt(abs(a)), -b) * pi", lambda a, b: np.where(a > 0, np.sqrt(np.abs(a)), -b) * np.pi),
    ("(a > 0) & ~(b < 0.5) | isnan(a)", lambda a, b: (a > 0) & ~(b < 0.5) | np.isnan(a)),
    ("arctan2(a, b) + hypot(a, b) - copysign(1.5, a)",
     lambda a, b: np.arctan2(a, b) + np.hypot(a, b) - np.copysign(1.5, a)),
    ("maximum(a, b) * minimum(a, 0) + floor(a) - ceil(b) + sign(a)",
     lambda a, b: np.maximum(a, b) * np.minimum(a, 0) + np.floor(a) - np.ceil(b) + np.sign(a)),
    ("log1p(b) + expm1(-b) + log2(b + 1) + log10(b + 1) + tanh(a) - 1e-3",
     lambda a, b: np.log1p(b) + np.expm1(-b) + np.log2(b + 1) + np.log10(b + 1) + np.tanh(a) - 1e-3),
    ("-a", lambda a, b: -a),
    ("+b", lambda a, b: +b),
])
def test_expressions_match_numpy(text, reference):
    a, b = RNG.standard_normal((30, 4)), RNG.random((30, 4))
    np.testing.assert_allclose(nx.evaluate(text, a=a, b=b), reference(a, b), rtol=1e-14)
    np.testing.assert_allclose(nx.evaluate(text, {"a": a, "b": b}), reference(a, b), rtol=1e-14)


@pytest.mark.parametrize("text, message", [
    ("a.T", "Attribute"),
    ("__import__('os')", "unknown function|may not start"),
    ("a[0]", "Subscript"),
    ("(lambda: 1)()", "unknown function|Lambda"),
    ("a and b", "'and'/'or'"),
    ("not a", "'not'"),
    ("a < b < 1", "chained"),
    ("sin(x=a)", "positional"),
    ("sin(a, b)", "takes 1"),
    ("open('f')", "unknown function"),
    ("_a + 1", "may not start"),
    ("'text'", "only numbers"),
    ("True", "only numbers"),
    ("a // b", "not supported"),
    ("a % b", "not supported"),
    ("[a, b]", "List"),
    ("a if b else 1", "IfExp"),
    ("a +", "invalid expression"),
])
def test_expressions_outside_the_language_are_refused(text, message):
    with pytest.raises(ExpressionError, match=message):
        parse(text)


def test_expression_limits_and_missing_values():
    with pytest.raises(ExpressionError, match="longer than"):
        parse("a+" * 6000 + "a")
    with pytest.raises(ExpressionError, match="no value given for 'b'"):
        nx.evaluate("a + b", a=np.ones(2))
    with pytest.raises(TypeError):
        parse(3)
    e = parse("sin(a) * b + c")
    assert e.variables == ("a", "b", "c") and e.functions == {"sin"}
    assert parse("sin(a) * b + c") is e  # cached


def test_expression_temporaries_model():
    assert parse("a").temporaries == 0
    assert parse("a + b").temporaries == 1
    assert parse("(a + b) * (c + d)").temporaries == 3
    assert parse("sin(a) + cos(b)").temporaries == 3


def test_scalar_inputs_follow_numpy_promotion():
    a32 = RNG.standard_normal(10).astype(np.float32)
    assert nx.evaluate("a * 2.5", a=a32).dtype == np.float32
    assert nx.evaluate("a * k", a=a32, k=0.5).dtype == (a32 * 0.5).dtype
    assert nx.evaluate("a + b", a=np.arange(3), b=np.arange(3.0)).dtype == np.float64
    assert nx.evaluate("2 * 3.0") == 6.0


def test_memory_bounded_evaluation_matches_and_holds_less():
    a, b = RNG.standard_normal((2000, 250)), RNG.random((2000, 250))
    text = "sin(a) * b + cos(b) * a - sqrt(b) * 2"
    full = nx.evaluate(text, a=a, b=b, backend="numpy")  # NumExpr, when installed, needs no blocks at all
    tracemalloc.start()
    nx.evaluate(text, a=a, b=b, backend="numpy")
    unbounded = tracemalloc.get_traced_memory()[1]
    tracemalloc.reset_peak()
    blocked = nx.evaluate(text, a=a, b=b, max_memory="512KB", backend="numpy")
    bounded = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    np.testing.assert_array_equal(blocked, full)
    out_bytes = full.nbytes
    assert bounded < out_bytes + 1_000_000, (bounded, out_bytes)  # the output plus about the budget
    assert unbounded > 2 * out_bytes, unbounded                    # NumPy alone holds several temporaries
    out = np.empty_like(full)
    assert nx.evaluate(text, a=a, b=b, out=out, max_memory=2**20, backend="numpy") is out
    np.testing.assert_array_equal(out, full)


def test_bounded_evaluation_broadcasts_rows_and_columns():
    a, row, col = RNG.standard_normal((300, 40)), RNG.standard_normal(40), RNG.standard_normal((300, 1))
    got = nx.evaluate("a * row + col", a=a, row=row, col=col, max_memory="16KB")
    np.testing.assert_allclose(got, a * row + col)


# -- the NumPy reference backend -------------------------------------------------------------------------- #
@pytest.mark.parametrize("op", nx.REDUCTIONS)
@pytest.mark.parametrize("axis", [None, 0, 1, -1, (0, 1)])
def test_reductions_are_numpy(op, axis):
    x = _with_nans((7, 9))
    kw = {"ddof": 1} if op.endswith(("std", "var")) else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        got = getattr(nx, op)(x, axis=axis, backend="numpy", **kw)  # bit-identical; accelerators: test_numeric_backends
        want = getattr(np, op)(x, axis=axis, **kw)
    np.testing.assert_array_equal(got, want)
    assert nx.last_dispatch().op == "reduce"


def test_reduction_argument_checks():
    x = np.ones((2, 3))
    with pytest.raises(TypeError, match="takes no ddof"):
        nx.sum(x, ddof=1)
    with pytest.raises(ValueError, match="ddof"):
        nx.std(x, ddof=-1)
    with pytest.raises(np.exceptions.AxisError if hasattr(np, "exceptions") else np.AxisError):  # noqa: NPY201
        nx.mean(x, axis=2)
    with pytest.raises(ValueError, match="repeated"):
        nx.mean(x, axis=(0, 0))
    assert nx.sum([1, 2, 3]) == 6


@pytest.mark.parametrize("kind", nx.FFTS)
def test_fft_is_numpy(kind):
    x = RNG.standard_normal((6, 16))
    if kind in ("ifft",):
        x = x + 1j * RNG.standard_normal((6, 16))
    if kind == "irfft":
        x = np.fft.rfft(x)
    for n, axis, norm in [(None, -1, None), (8, 0, "ortho"), (20, 1, "forward")]:
        np.testing.assert_allclose(getattr(nx, kind)(x, n, axis, norm), getattr(np.fft, kind)(x, n, axis, norm))
    with pytest.raises(ValueError, match="norm"):
        getattr(nx, kind)(x, norm="bad")


def test_matmul_and_random_numbers():
    a, b = RNG.standard_normal((5, 3)), RNG.standard_normal((3, 4))
    np.testing.assert_array_equal(nx.matmul(a, b), a @ b)
    np.testing.assert_array_equal(nx.matmul([[1, 2]], [[3], [4]]), [[11]])
    with pytest.raises(ValueError, match="scalar"):
        nx.matmul(a, 2.0)
    np.testing.assert_array_equal(nx.normal((3, 4), seed=7), np.random.default_rng(7).standard_normal((3, 4)))
    u = nx.uniform(1000, low=-2, high=3, seed=1, dtype=np.float32)
    assert u.dtype == np.float32 and u.min() >= -2 and u.max() < 3
    n = nx.normal(5000, loc=10, scale=2, seed=3)
    assert abs(n.mean() - 10) < 0.1 and abs(n.std() - 2) < 0.1
    with pytest.raises(TypeError, match="float32 or float64"):
        nx.normal(3, dtype=np.int32)
    with pytest.raises(ValueError):
        nx.normal(-1)
    gen = np.random.default_rng(5)
    assert nx.normal(2, seed=gen).shape == (2,)


# -- moving windows ------------------------------------------------------------------------------------- #
def _brute_force(x, window, op, min_count, ddof):
    out = np.full(x.shape, np.nan)
    for i in range(x.size):
        vals = x[max(0, i - window + 1): i + 1]
        vals = vals[~np.isnan(vals)]
        if vals.size < min_count:
            continue
        if op == "sum":
            out[i] = math.fsum(vals)
        elif op == "mean":
            out[i] = math.fsum(vals) / vals.size
        elif op in ("var", "std"):
            if vals.size <= ddof:
                continue
            m = math.fsum(vals) / vals.size
            v = math.fsum((vals - m) ** 2) / (vals.size - ddof)
            out[i] = v if op == "var" else math.sqrt(v)
        elif op == "min":
            out[i] = vals.min()
        else:
            out[i] = vals.max()
    return out


@pytest.mark.parametrize("op", nx.MOVING)
def test_moving_reference_against_a_brute_force_loop(op):
    for trial in range(6):
        n = int(RNG.integers(1, 40))
        x = _with_nans(n, frac=0.3)
        window = int(RNG.integers(1, n + 1))
        min_count = int(RNG.integers(1, window + 1))
        ddof = int(RNG.integers(0, 2)) if op in ("std", "var") else 0
        kw = {"ddof": ddof} if op in ("std", "var") else {}
        got = getattr(nx, f"move_{op}")(x, window, min_count=min_count, **kw)
        np.testing.assert_allclose(got, _brute_force(x, window, op, min_count, ddof), rtol=1e-12, atol=1e-12,
                                   equal_nan=True, err_msg=f"trial {trial}: n={n} w={window} mc={min_count}")


def test_moving_known_values_from_bottleneck():
    x = np.array([1.0, np.nan, 3.0, 4.0, np.nan, np.nan, 7.0])
    nan = np.nan
    np.testing.assert_allclose(nx.move_std(x, 2, min_count=1, ddof=1), [nan, nan, nan, 0.70710678, nan, nan, nan],
                               equal_nan=True)
    np.testing.assert_allclose(nx.move_var(x, 3, min_count=1), [0, 0, 1, 0.25, 0.25, 0, 0])
    assert np.isnan(nx.move_mean(x, 3)).all()
    np.testing.assert_array_equal(nx.move_min(x, 3, min_count=1), [1, 1, 1, 3, 3, 4, 7])
    np.testing.assert_array_equal(nx.move_max(x, 3, min_count=1), [1, 1, 3, 4, 4, 4, 7])
    np.testing.assert_allclose(nx.move_mean(x, 7, min_count=1)[-1], 3.75)


def test_moving_axes_dtypes_and_blocks():
    x = _with_nans((5, 60, 3))
    for axis in (0, 1, 2, -1):
        n = x.shape[axis]
        got = nx.move_mean(x, min(4, n), axis=axis, min_count=1)
        want = np.apply_along_axis(lambda r: _brute_force(r, min(4, n), "mean", 1, 0), axis, x)
        np.testing.assert_allclose(got, want, rtol=1e-12, equal_nan=True)
    assert nx.move_sum(x.astype(np.float32), 3).dtype == np.float32
    assert nx.move_min(np.arange(10), 3).dtype == np.float64
    big = _with_nans((3, 500))
    small_blocks = moving_reference(big, 25, "std", 1, 5, 1, block_bytes=4096)
    np.testing.assert_allclose(small_blocks, moving_reference(big, 25, "std", 1, 5, 1), rtol=1e-12, equal_nan=True)


def test_moving_argument_checks():
    x = np.arange(7.0)
    with pytest.raises(ValueError, match="window"):
        nx.move_mean(x, 0)
    with pytest.raises(ValueError, match="window"):
        nx.move_mean(x, 8)
    with pytest.raises(ValueError, match="min_count"):
        nx.move_mean(x, 3, min_count=4)
    with pytest.raises(TypeError, match="takes no ddof"):
        nx.move_sum(x, 3, ddof=1)
    with pytest.raises(ValueError, match="at least one dimension"):
        nx.move_mean(np.float64(1.0), 1)
    with pytest.raises(TypeError, match="window must be an integer"):
        nx.move_mean(x, 2.5)


# -- the shared loop kernels, run as plain Python ------------------------------------------------------- #
class _PythonKernels(KernelBackend):
    """The kernels of _kernels.py uncompiled, cut into 3 chunks per row: checks the algorithm (and the
    chunked combination) that Numba and Pythran compile, without either compiler."""

    name = "python-kernels"
    requires = ("numpy",)
    parallel = True

    def kernels(self):
        return _kernels

    def _chunks(self, rows, n, min_chunk):
        return 3


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_loop_kernels_match_the_reference(dtype):
    b = _PythonKernels()
    x = _with_nans((3, 23), frac=0.25, dtype=dtype)
    x[1] = np.nan  # an all-NaN row
    tol = 1e-5 if dtype == np.float32 else 1e-12
    for op in nx.MOVING:
        for window, mc in [(1, 1), (4, 2), (23, 1), (5, 5)]:
            ddof = 1 if op in ("std", "var") else 0
            got = b.moving(x, window, op, 1, mc, ddof)
            want = moving_reference(x, window, op, 1, mc, ddof)
            assert got.dtype == want.dtype
            np.testing.assert_allclose(got, want, rtol=tol, atol=tol, equal_nan=True, err_msg=f"{op} w={window}")
    for op in nx.REDUCTIONS:
        for axis in (None, 0, 1):
            ddof = 1 if op.endswith(("std", "var")) else 0
            kw = {"ddof": ddof} if ddof else {}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                want = getattr(np, op)(x.astype(np.float64), axis=axis, **kw)
            got = b.reduce(x, op, axis, ddof)
            np.testing.assert_allclose(got, want, rtol=tol, atol=tol, equal_nan=True, err_msg=f"{op} axis={axis}")
            assert np.asarray(got).dtype == dtype


# -- selection, fallback and plugins -------------------------------------------------------------------- #
class _SumOnly(Backend):
    """A real third-party-style backend: implements `sum` only, and fails on purpose for float16."""

    name = "test-sum-only"
    family = "numpy"
    requires = ("numpy",)
    ops = frozenset({"reduce"})

    def check(self, op, args, kwargs, auto):
        if op != "reduce" or args[1] != "sum":
            return "only sum"
        return None

    def reduce(self, x, op, axis, ddof):
        if x.dtype == np.float16:
            raise FloatingPointError("float16 is not supported by this test backend")
        return np.add.reduce(x, axis=axis)


@pytest.fixture
def sum_only():
    b = nx.register(_SumOnly())
    yield b
    nx.unregister(b.name)


def test_selection_contexts_nest_and_stay_in_their_thread(sum_only):
    assert nx.current_backend() == ("auto", False)
    with nx.use_backend("test-sum-only") as chosen:
        assert chosen is sum_only and nx.current_backend() == ("test-sum-only", False)
        with nx.use_backend("numpy", strict=True):
            assert nx.current_backend() == ("numpy", True)
        seen = []
        t = threading.Thread(target=lambda: seen.append(nx.current_backend()))
        t.start()
        t.join()
        assert seen == [("auto", False)]
        assert nx.sum(np.ones(4)) == 4 and nx.last_dispatch().backend == "test-sum-only"
    nx.set_backend("test-sum-only")
    assert nx.current_backend() == ("test-sum-only", False)
    nx.set_backend("auto")
    with pytest.raises(ValueError, match="unknown backend"):
        nx.set_backend("nope")
    with pytest.raises(ValueError, match="built-in"):
        nx.unregister("numpy")


def test_declined_operations_fall_back_with_one_warning(sum_only):
    x = np.arange(5.0)
    with pytest.warns(nx.NumericFallbackWarning, match="only sum"):
        assert nx.mean(x, backend="test-sum-only") == 2.0
    record = nx.last_dispatch()
    assert record.backend == "numpy" and record.requested == "test-sum-only" and record.fell_back
    assert record.skipped == (("test-sum-only", "only sum"),)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nx.mean(x, backend="test-sum-only")  # warned once already
    with nx.use_backend("test-sum-only", strict=True):
        with pytest.raises(nx.UnsupportedOperation, match="only sum"):
            nx.mean(x)


def test_runtime_failures_fall_back_or_raise_in_strict_mode(sum_only):
    x = np.ones(4, dtype=np.float16)
    with pytest.warns(nx.NumericFallbackWarning, match="FloatingPointError"):
        assert nx.sum(x, backend="test-sum-only") == 4
    assert nx.last_dispatch().backend == "numpy"
    with nx.use_backend("test-sum-only", strict=True), pytest.raises(FloatingPointError):
        nx.sum(x)


class _NotInstalled(Backend):
    """A backend whose library does not exist anywhere: the situation of any optional backend on a
    machine without it."""

    name = "test-not-installed"
    family = "numpy"
    requires = ("axyvora_numeric_library_that_does_not_exist",)
    extra = "cpu"
    ops = frozenset({"moving"})


def test_unavailable_backends_fall_back_or_raise():
    b = nx.register(_NotInstalled())
    try:
        assert not b.available() and "pip install" in b.unavailable_reason()
        x = np.arange(6.0)
        with pytest.warns(nx.NumericFallbackWarning, match="install it with"):
            assert nx.move_sum(x, 2, backend=b.name)[-1] == 9
        assert nx.last_dispatch().backend == "numpy"
        with nx.use_backend(b.name, strict=True), pytest.raises(nx.BackendUnavailable, match="pip install"):
            nx.move_sum(x, 2)
    finally:
        nx.unregister(b.name)


def test_a_backend_of_another_family_is_a_mismatch_not_a_conversion():
    with pytest.raises(nx.BackendMismatch, match="convert them explicitly"):
        nx.nansum(np.ones(3), backend="jax")


def test_info_report_and_install_hints():
    rows = {r["name"]: r for r in nx.info()}
    assert list(rows) == list(_registry.BUILTIN)
    assert rows["numpy"]["available"] and rows["numpy"]["install"] == "(core)"
    gpu = 'pip install "axyvora-ml[gpu]"'
    if sys.platform == "darwin":  # [gpu] installs nothing there: the hint says where it works
        assert rows["cupy"]["install"] == gpu + " on Linux or Windows with an NVIDIA GPU (CuPy has no macOS build)"
    else:
        assert rows["cupy"]["install"] == gpu
    assert rows["scipy"]["install"] == 'pip install "axyvora-ml[cpu]"'
    assert rows["numba"]["compiles"] and not rows["bottleneck"]["compiles"]
    for r in rows.values():
        assert r["available"] == (r["reason"] is None)
    text = nx.report()
    assert "numpy" in text and "host memory" in text
    assert nx.best_backend(gpu=False) == "numpy"
    assert nx.best_backend() in ("numpy", "cupy", "jax")
    assert {d["backend"] for d in nx.devices()} >= {"numpy"}
    assert nx.backends(family="numpy")[0] == "numpy"
    assert "numpy" in nx.backends(available=True)


# -- transforms ------------------------------------------------------------------------------------------ #
def _energy(x):
    xp = nx.array_namespace(x)
    return xp.sum(xp.tanh(x) ** 2)


def test_grad_of_numpy_inputs_uses_axyvora_autograd():
    x = RNG.standard_normal(6)
    g = nx.grad(_energy)(x)
    assert isinstance(g, np.ndarray)
    np.testing.assert_allclose(g, 2 * np.tanh(x) * (1 - np.tanh(x) ** 2), rtol=1e-12)
    value, g2 = nx.value_and_grad(_energy)(x)
    assert value == pytest.approx(np.sum(np.tanh(x) ** 2)) and np.allclose(g2, g)
    gx, gy = nx.grad(lambda a, b: nx.array_namespace(a).sum(a * b), argnums=(0, 1))(x, 2 * x)
    np.testing.assert_allclose(gx, 2 * x)
    np.testing.assert_allclose(gy, x)
    (v, aux), g3 = nx.value_and_grad(lambda a: (_energy(a), a.shape), has_aux=True)(x)
    assert aux == (6,)
    assert nx.grad(lambda s: s ** 3)(2.0) == pytest.approx(12.0)
    t = ax.as_tensor(x)
    assert isinstance(nx.grad(_energy)(t), ax.Tensor)


def test_grad_failures_are_loud():
    with pytest.raises(TypeError, match="floating-point"):
        nx.grad(_energy)(np.arange(3))
    with pytest.raises(TypeError):  # NumPy functions refuse tensors instead of dropping the gradient
        nx.grad(lambda x: np.sum(np.sin(x)))(np.ones(3))
    with pytest.raises(ValueError, match="argnums"):
        nx.grad(_energy, argnums=2)(np.ones(3))


def test_vmap_loops_over_numpy_and_batches_tensors():
    x = RNG.standard_normal((4, 3))
    np.testing.assert_allclose(nx.vmap(lambda r: (r ** 2).sum())(x), (x ** 2).sum(axis=1))
    np.testing.assert_allclose(nx.vmap(lambda r, s: r * s, in_axes=(1, None))(x, 2.0), (x * 2).T)
    pair = nx.vmap(lambda r: (r.sum(), r.max()), in_axes=0)(x)
    np.testing.assert_allclose(pair[1], x.max(axis=1))
    t = nx.vmap(lambda r: (r * r).sum())(ax.as_tensor(x))
    assert isinstance(t, ax.Tensor)
    np.testing.assert_allclose(t.numpy(), (x ** 2).sum(axis=1))
    with pytest.raises(ValueError, match="different sizes"):
        nx.vmap(lambda a, b: a + b)(np.ones((2, 1)), np.ones((3, 1)))
    with pytest.raises(ValueError, match="at least one mapped"):
        nx.vmap(lambda a: a, in_axes=None)(np.ones(2))


def test_jit_chooses_by_arguments():
    def f(x):
        return (x * x).sum()

    jf = nx.jit(f)
    x = RNG.standard_normal(5)
    if nx.get_backend("numba").available():
        assert jf(x) == pytest.approx(f(x))
    else:
        with pytest.warns(nx.NumericFallbackWarning, match="runs uncompiled"):
            assert jf(x) == pytest.approx(f(x))
    t = ax.as_tensor(x)
    assert float(jf(t).item()) == pytest.approx(f(x))
    assert nx.jit(f, backend="axyvora")(t).item() == pytest.approx(f(x))
    with pytest.raises(ValueError, match="jit backends"):
        nx.jit(f, backend="cupy")
    decorated = nx.jit(backend="axyvora")(f)
    assert decorated(t).item() == pytest.approx(f(x))


# -- memory ------------------------------------------------------------------------------------------- #
def test_host_memory_without_psutil():
    mem = nx.host_memory(use_psutil=False)
    assert mem["total"] and mem["total"] > 2**28
    if mem["available"] is not None:
        assert 0 < mem["available"] <= mem["total"]
    info = nx.memory_info()
    assert info["host"]["total"] == mem["total"] or abs(info["host"]["total"] - mem["total"]) < 2**30
    assert isinstance(info["gpus"], list)


def test_parse_bytes():
    assert nx.parse_bytes("256MB") == 256 * 10**6
    assert nx.parse_bytes("1.5 GiB") == int(1.5 * 2**30)
    assert nx.parse_bytes(4096) == 4096 and nx.parse_bytes(None) is None
    for bad in ("lots", "-1MB", 0, "5 parsecs"):
        with pytest.raises(ValueError):
            nx.parse_bytes(bad)


def test_blockwise_streams_memmaps(tmp_path):
    n = 10_000
    src = np.memmap(tmp_path / "in.bin", dtype=np.float64, mode="w+", shape=(n, 8))
    src[:] = RNG.standard_normal((n, 8))
    dst = np.memmap(tmp_path / "out.bin", dtype=np.float64, mode="w+", shape=(n, 8))
    seen = []

    def fn(block):
        seen.append(block.shape[0])
        return np.sqrt(np.abs(block)) * 2

    assert nx.blockwise(fn, src, out=dst, max_memory="64KB") is dst
    np.testing.assert_allclose(dst, np.sqrt(np.abs(src)) * 2)
    assert len(seen) > 1 and max(seen) * 8 * 8 * 6 <= 64_000
    y = nx.blockwise(lambda a, b: a + b, np.arange(10.0), np.ones(10), max_memory="1KB")
    np.testing.assert_array_equal(y, np.arange(10.0) + 1)
    with pytest.raises(ValueError, match="same length"):
        nx.blockwise(np.add, np.ones(3), np.ones(4))
    with pytest.raises(nx.BackendMismatch):
        nx.blockwise(lambda t: t, ax.as_tensor(np.ones(3)))


# -- integrations without their libraries ------------------------------------------------------------------ #
def test_lightweight_evaluation_is_recorded():
    ev = nx.lightweight.EVALUATION
    assert ev["tinynumpy"]["decision"] == "rejected"
    assert ev["rustynum"]["measured"]["to_rustynum_1M_float64_ms"] > 0
    if not nx.lightweight.rustynum_available():
        with pytest.raises(nx.BackendUnavailable, match="rustynum"):
            nx.lightweight.to_rustynum(np.ones(3))


def test_missing_integrations_say_what_to_install():
    try:
        import xarray  # noqa: F401
    except ImportError:
        with pytest.raises(nx.BackendUnavailable, match=r"axyvora-ml\[distributed\]"):
            nx.labeled.example_dataset()
    try:
        import sympy  # noqa: F401
    except ImportError:
        with pytest.raises(nx.BackendUnavailable, match=r"axyvora-ml\[symbolic\]"):
            nx.symbolic.gradient(None, ())


def test_optimize_with_numpy_starting_point():
    def rosen(p):
        xp = nx.array_namespace(p)
        return xp.sum(100 * (p[1:] - p[:-1] ** 2) ** 2 + (1 - p[:-1]) ** 2)

    res = nx.optimize.minimize(lambda p: ((p - 3.0) ** 2).sum(), np.zeros(3), method="gd", learning_rate=0.1)
    np.testing.assert_allclose(res.x, 3.0, atol=1e-5)
    assert res.success and res.engine == "axyvora" and res.method == "gd"
    res = nx.optimize.minimize(rosen, np.zeros(3), method="adam", learning_rate=0.05, maxiter=50)
    assert not res.success and res.nit == 50 and "maxiter" in res.message
    try:
        import scipy  # noqa: F401
    except ImportError:
        with pytest.raises(nx.BackendUnavailable, match="SciPy"):
            nx.optimize.minimize(rosen, np.zeros(3))
    else:
        res = nx.optimize.minimize(rosen, np.zeros(4))
        np.testing.assert_allclose(res.x, 1.0, atol=1e-4)
        assert res.success
    with pytest.raises(ValueError, match="method"):
        nx.optimize.minimize(rosen, np.zeros(3), method="newton")
