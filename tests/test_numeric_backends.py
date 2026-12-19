"""The CPU accelerators of ``axyvora.numeric``: NumExpr, Bottleneck, SciPy, Numba, Cython and Pythran.

Each is compared with the NumPy reference within floating-point tolerances: accelerators sum in a
different order (one pass, per thread) than NumPy's pairwise sums, and accumulate float32 data in
float64. Comparisons with float32 data must match NumPy exactly. Tests skip when a library is missing
unless ``AXYVORA_REQUIRE_NUMERIC`` names it.
"""

import os
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest

import axyvora.numeric as nx
from _numeric_support import require
from axyvora.numeric import _registry
from axyvora.numeric.numpy_backend import moving_reference

RNG = np.random.default_rng(2024)
COMPILED = ["numba", "cython", "pythran"]
KERNELS = ["bottleneck", *COMPILED]


@pytest.fixture(autouse=True)
def _fresh_selection():
    nx.set_backend("auto")
    _registry._warned.clear()
    yield
    nx.set_backend("auto")


def _data(shape, dtype=np.float64, nan_fraction=0.1):
    x = RNG.standard_normal(shape).astype(dtype)
    x[RNG.random(shape) < nan_fraction] = np.nan
    return x


def _tol(dtype):
    return (2e-5, 2e-5) if np.dtype(dtype) == np.float32 else (1e-9, 1e-9)


# -- moving windows and reductions -------------------------------------------------------------------- #
@pytest.mark.parametrize("name", KERNELS)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_moving_windows_match_the_reference(name, dtype):
    require(name)
    # 2 long rows: the parallel backends cut each row into chunks that warm up their windows
    x = _data((2, 70_000), dtype)
    rtol, atol = _tol(dtype)
    for op in nx.MOVING:
        for window, min_count in [(1, 1), (16, 4), (500, None)]:
            kw = {"ddof": 1} if op in ("std", "var") else {}
            got = getattr(nx, f"move_{op}")(x, window, axis=1, min_count=min_count, backend=name, **kw)
            assert nx.last_dispatch().backend == name
            want = moving_reference(x, window, op, 1, min_count or window, kw.get("ddof", 0))
            assert got.dtype == want.dtype
            np.testing.assert_allclose(got, want, rtol=rtol, atol=atol, equal_nan=True,
                                       err_msg=f"{name} move_{op} window={window}")


@pytest.mark.parametrize("name", KERNELS)
def test_moving_windows_along_other_axes(name):
    require(name)
    x = _data((300, 4, 5))
    for axis in (0, 1, -1):
        got = nx.move_std(x, 3, axis=axis, min_count=2, ddof=1, backend=name)
        assert nx.last_dispatch().backend == name
        want = moving_reference(x, 3, "std", axis % 3, 2, 1)
        # running sums leave ~1e-12 absolute error behind on windows with a small spread
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-10, equal_nan=True)


@pytest.mark.parametrize("block_bytes", [None, 8 * 1000])
def test_bottleneck_float32_moving_sums_do_not_drift(monkeypatch, block_bytes):
    require("bottleneck")
    if block_bytes:  # small blocks: whole rows per block, then long rows cut into overlapping blocks
        monkeypatch.setattr(nx.bottleneck_backend, "BLOCK_BYTES", block_bytes)
    x = (RNG.standard_normal((3, 300_000)) + 3).astype(np.float32)
    x[RNG.random(x.shape) < 0.01] = np.nan
    for op in ("sum", "mean", "std"):
        got = getattr(nx, f"move_{op}")(x, 20, axis=1, min_count=15, backend="bottleneck")
        assert nx.last_dispatch().backend == "bottleneck" and got.dtype == np.float32
        want = moving_reference(x, 20, op, 1, 15, 0)
        # float32 rounding of the exact result; Bottleneck's own float32 path drifts to ~1e-4 here
        np.testing.assert_allclose(got, want, rtol=2e-7, atol=1e-6, equal_nan=True, err_msg=op)
    columns = x[:, :50].T  # moving along axis 0 of a strided view: blocked without a copy
    np.testing.assert_allclose(nx.move_var(columns, 5, axis=0, ddof=1, backend="bottleneck"),
                               moving_reference(columns, 5, "var", 0, 5, 1), rtol=2e-6, equal_nan=True)


@pytest.mark.parametrize("name", KERNELS)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_reductions_match_numpy(name, dtype):
    require(name)
    x = _data((3, 50_000), dtype)
    x[2] = np.nan  # a row with nothing but NaN
    rtol, atol = _tol(dtype)
    ops = [op for op in nx.REDUCTIONS if name != "bottleneck" or op.startswith("nan")]
    # Bottleneck accumulates float32 in float32: those reductions run on NumPy instead
    numpy_runs = {"nansum", "nanmean", "nanstd", "nanvar"} if (name, dtype) == ("bottleneck", np.float32) else set()
    for op in ops:
        for axis in (None, 0, 1):
            kw = {"ddof": 1} if op.endswith(("std", "var")) else {}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                got = getattr(nx, op)(x, axis=axis, backend=name, **kw)
                want = getattr(np, op)(x.astype(np.float64), axis=axis, **kw)
            assert nx.last_dispatch().backend == ("numpy" if op in numpy_runs else name), op
            assert np.asarray(got).dtype == dtype, (op, np.asarray(got).dtype)
            scale = np.nanmax(np.abs(want)) if np.isfinite(want).any() else 1.0
            np.testing.assert_allclose(got, want, rtol=rtol, atol=atol * max(1.0, float(scale)), equal_nan=True,
                                       err_msg=f"{name} {op} axis={axis}")


@pytest.mark.parametrize("name", KERNELS)
def test_unsupported_inputs_fall_back_to_numpy(name):
    require(name)
    ints = np.arange(20)
    with pytest.warns(nx.NumericFallbackWarning, match="float32 and float64|float32/float64"):
        got = nx.move_mean(ints, 4, backend=name)
    np.testing.assert_allclose(got, moving_reference(ints, 4, "mean", 0, 4, 0), equal_nan=True)
    assert nx.last_dispatch().backend == "numpy" and nx.last_dispatch().fell_back
    with nx.use_backend(name, strict=True), pytest.raises(nx.UnsupportedOperation):
        nx.move_mean(ints, 4)
    empty = np.empty((0,), dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert nx.nansum(empty, backend=name) == 0.0


def test_bottleneck_is_chosen_automatically_where_it_is_faster():
    require("bottleneck")
    small = _data(1000)
    assert isinstance(nx.nanstd(small), np.float64)
    assert nx.last_dispatch().backend == "bottleneck"  # less call overhead than NumPy's nan* functions
    m = nx.nanmax(small.astype(np.float32))
    assert nx.last_dispatch().backend == "bottleneck" and isinstance(m, np.float32)  # exact in any dtype
    nx.nansum(small.astype(np.float32))  # float32 sums: NumPy's pairwise sum is more accurate
    assert nx.last_dispatch().backend == "numpy"
    assert "float32 in float32" in dict(nx.last_dispatch().skipped)["bottleneck"]
    nx.nanmean(_data(nx.bottleneck_backend.AUTO_MAX_SIZE + 1))  # larger: NumPy's SIMD loops are faster
    assert nx.last_dispatch().backend == "numpy"
    nx.move_mean(small.astype(np.float32), 10)  # moving windows: O(n) instead of O(n * window)
    assert nx.last_dispatch().backend == "bottleneck"
    nx.sum(small)  # plain sums are NumPy's
    assert nx.last_dispatch().backend == "numpy"
    nx.nansum(small, axis=(0,))  # Bottleneck takes one axis or None
    assert nx.last_dispatch().backend == "numpy"


def test_compiling_backends_are_never_chosen_automatically():
    x = _data(100_000)
    for fn in (lambda: nx.nanmean(x), lambda: nx.move_std(x, 5), lambda: nx.evaluate("a * 2", a=x)):
        fn()
        assert nx.last_dispatch().backend not in COMPILED


# -- expressions ------------------------------------------------------------------------------------------ #
EXPRESSIONS = [
    "2*a + sin(b)**2",
    "where(a > 0, sqrt(b), -b) * 3",
    "log1p(b) / (abs(a) + 1)",
    "(a > 0) & (b < 0.5)",
    "maximum(a, b) - hypot(a, b) + arctan2(a, b)",
    "a ** 2 + b ** 0.5 - exp(-a * a)",
    "0.5 * a + b * 2.5 - pi / 3 + b ** 1.7",
    "where(a > 0.1, a, 0.25) * k",
]
#: NumExpr 2.14 computes maximum and hypot of float32 in float64, so NumPy runs these
NUMEXPR_FLOAT32_DECLINES = {"maximum(a, b) - hypot(a, b) + arctan2(a, b)"}


def _numexpr_lacks(text):
    from axyvora.numeric import _expr

    ne = nx.get_backend("numexpr").load()["numexpr"]
    return bool(_expr.parse(text).functions - set(ne.expressions.functions))


@pytest.mark.parametrize("name", ["numexpr", "numba"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_expressions_match_numpy(name, dtype):
    require(name)
    a = RNG.standard_normal((300, 200)).astype(dtype)
    b = (RNG.random((300, 200)) + 0.1).astype(dtype)
    rtol = 1e-5 if dtype == np.float32 else 1e-12
    for text in EXPRESSIONS:
        # older NumExpr releases lack some functions (2.8.4: hypot, maximum); the backend says so
        lacking = name == "numexpr" and _numexpr_lacks(text)
        declined = lacking or (name == "numexpr" and dtype == np.float32 and text in NUMEXPR_FLOAT32_DECLINES)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore" if declined else "error", nx.NumericFallbackWarning)
            got = nx.evaluate(text, a=a, b=b, k=0.75, backend=name)
        if declined:
            assert nx.last_dispatch().backend == "numpy"
            reason = dict(nx.last_dispatch().skipped)["numexpr"]
            assert ("lacks" if lacking else "types this expression") in reason, reason
        else:
            assert nx.last_dispatch().backend == name, (text, nx.last_dispatch())
        want = nx.evaluate(text, a=a, b=b, k=0.75, backend="numpy")
        assert got.dtype == want.dtype, (text, got.dtype, want.dtype)
        np.testing.assert_allclose(got, want, rtol=rtol, atol=rtol, err_msg=text)


@pytest.mark.parametrize("name", ["numexpr", "numba"])
def test_float32_comparisons_and_constants_are_exactly_numpys(name):
    require(name)
    # NumPy computes a Python number next to float32 data in float32: a > 0.1 is False where
    # a == float32(0.1), and float32(16777217) == 16777216; computing in float64 gets these wrong
    a = np.repeat(np.float32([0.1, 0.2, 0.3, 16777216]), 20_000)
    for text in ["a > 0.1", "a == 0.1", "a <= 0.3", "a == 16777217", "where(a >= 0.2, a * 0.1, a + 0.7)",
                 "a * k > 0.02", "(a != 0.2) & (a < 1 / 3)"]:
        with warnings.catch_warnings():
            warnings.simplefilter("error", nx.NumericFallbackWarning)
            got = nx.evaluate(text, a=a, k=0.1, backend=name)
        assert nx.last_dispatch().backend == name, (text, nx.last_dispatch())
        want = nx.evaluate(text, a=a, k=0.1, backend="numpy")
        assert got.dtype == want.dtype, text
        np.testing.assert_array_equal(got, want, err_msg=text)


@pytest.mark.parametrize("name", ["numexpr", "numba"])
def test_expressions_with_scalars_broadcasting_and_out(name):
    require(name)
    a = RNG.standard_normal((200, 50))
    row = RNG.standard_normal(50)
    got = nx.evaluate("a * k + row", a=a, k=2.5, row=row, backend=name)
    assert nx.last_dispatch().backend == name
    np.testing.assert_allclose(got, a * 2.5 + row, rtol=1e-12)
    out = np.empty_like(a)
    assert nx.evaluate("a * 2", a=a, out=out, backend=name) is out
    np.testing.assert_allclose(out, a * 2)


def test_numexpr_keeps_numpy_result_types():
    require("numexpr")
    i32 = np.arange(100_000, dtype=np.int32)
    f32 = np.ones(100_000, dtype=np.float32)
    got = nx.evaluate("i + f", i=i32, f=f32)  # NumPy: float64; NumExpr would give float32, so NumPy runs
    assert got.dtype == (i32 + f32).dtype
    assert nx.last_dispatch().backend == "numpy"
    assert "types this expression" in dict(nx.last_dispatch().skipped)["numexpr"]
    big = RNG.standard_normal(100_000)
    nx.evaluate("big * 2 + 1", big=big)
    assert nx.last_dispatch().backend == "numexpr"
    nx.evaluate("small * 2", small=big[:100])
    assert nx.last_dispatch().backend == "numpy"  # too small to profit
    previous = nx.numexpr_backend.set_threads(2)
    assert nx.numexpr_backend.set_threads(previous) == 2


# -- FFT ---------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", nx.FFTS)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_scipy_fft_matches_numpy(kind, dtype):
    require("scipy")
    x = RNG.standard_normal((64, 128)).astype(dtype)
    if kind == "ifft":
        x = (x + 1j * x[::-1]).astype(np.result_type(dtype, np.complex64))
    if kind == "irfft":
        x = np.fft.rfft(x)
    for n, axis, norm in [(None, -1, None), (100, 0, "ortho")]:
        got = getattr(nx, kind)(x, n, axis, norm, backend="scipy")
        assert nx.last_dispatch().backend == "scipy"
        want = getattr(np.fft, kind)(x, n, axis, norm)
        assert got.dtype == want.dtype
        np.testing.assert_allclose(got, want, rtol=1e-4 if dtype == np.float32 else 1e-10, atol=1e-3)


def test_scipy_fft_is_chosen_from_its_size_threshold():
    require("scipy")
    nx.fft(RNG.standard_normal((1024, 512)))
    assert nx.last_dispatch().backend == "scipy"
    nx.rfft(RNG.standard_normal(nx.scipy_backend.AUTO_MIN_SINGLE))  # one transform: a lower threshold
    assert nx.last_dispatch().backend == "scipy"
    nx.fft(RNG.standard_normal(nx.scipy_backend.AUTO_MIN_SINGLE // 2))
    assert nx.last_dispatch().backend == "numpy"
    nx.fft(RNG.standard_normal((8, nx.scipy_backend.AUTO_MIN_SINGLE // 8)))  # a small batch: thread start-up
    assert nx.last_dispatch().backend == "numpy"


# -- Numba specifics -------------------------------------------------------------------------------------- #
def test_numba_threads_and_jit():
    require("numba")
    previous = nx.numba_backend.set_threads(2)
    try:
        assert nx.numba_backend.get_threads() == 2
        x = _data((1, 100_000))
        np.testing.assert_allclose(nx.move_mean(x, 10, backend="numba"), moving_reference(x, 10, "mean", -1, 10, 0),
                                   rtol=1e-9, atol=1e-12, equal_nan=True)  # running sums: ~1e-15 absolute
    finally:
        nx.numba_backend.set_threads(previous)

    @nx.jit(backend="numba", cache=False)
    def total(v):
        s = 0.0
        for i in range(v.shape[0]):
            s += v[i]
        return s

    assert total(np.arange(10.0)) == 45.0

    def calls_plain_python(v):
        return _plain_python_helper(v) * 2  # Numba cannot call an ordinary Python function

    lazy = nx.jit(calls_plain_python)  # chosen from the arguments: Numba for NumPy arrays
    with pytest.warns(nx.NumericFallbackWarning, match="could not compile"):
        assert lazy(np.ones(3)) == 6.0
    assert lazy(np.ones(2)) == 4.0  # the plain function from now on, without another attempt
    with pytest.raises(Exception, match="_plain_python_helper"):  # named explicitly: Numba's error
        nx.jit(calls_plain_python, backend="numba")(np.ones(3))


def _plain_python_helper(v):
    return float(sum(v))


# -- Cython and Pythran builds -------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["cython", "pythran"])
def test_builds_are_cached(name):
    require(name)
    nx.get_backend(name).kernels()  # built (or loaded) once per process
    from axyvora.numeric._compiled import cache_dir

    built = [f for root, _, files in os.walk(cache_dir(name)) for f in files if f.endswith((".so", ".pyd"))]
    assert built, f"no {name} extension in {cache_dir(name)}"


def test_a_failing_build_makes_the_backend_unavailable_not_broken(tmp_path):
    require("cython")
    # a fresh cache and a compiler that does not exist: the build fails, the backend reports why,
    # and a selection of it falls back to NumPy
    code = textwrap.dedent("""
        import warnings, numpy as np
        import axyvora.numeric as nx
        b = nx.get_backend("cython")
        try:
            b.kernels()
        except nx.BackendUnavailable as e:
            print("UNAVAILABLE", "compiler" in str(e))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            y = nx.move_mean(np.arange(10.0), 3, backend="cython")
        print("RAN", nx.last_dispatch().backend, any("cython failed" in str(m.message) for m in w))
    """)
    env = dict(os.environ, AXYVORA_CACHE_DIR=str(tmp_path), CC="/nonexistent/cc", LDSHARED="/nonexistent/cc -shared")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert "UNAVAILABLE True" in out.stdout, out.stdout + out.stderr
    assert "RAN numpy True" in out.stdout, out.stdout + out.stderr


@pytest.mark.parametrize("fails", [False, True], ids=["built", "failed"])
def test_a_failed_build_leaves_nothing_in_the_cache(tmp_path, fails):
    from axyvora.numeric import _compiled

    final = str(tmp_path / "pythran" / "key")
    try:
        with _compiled.building(final) as tmp:
            open(os.path.join(tmp, "kernels.so"), "w").close()
            if fails:
                raise nx.BackendUnavailable("no C compiler")
    except nx.BackendUnavailable:
        assert fails
    assert os.listdir(tmp_path / "pythran") == ([] if fails else ["key"])  # no .build-* directory left


def test_pythran_build_without_a_compiler_leaves_nothing(tmp_path, monkeypatch):
    """Before, every failed build left a ``.build-*`` directory in ``~/.cache/axyvora/numeric``."""
    from axyvora.numeric import _compiled, pythran_backend

    monkeypatch.setenv("AXYVORA_CACHE_DIR", str(tmp_path))

    def no_compiler(script, args, what, timeout=600):
        raise nx.BackendUnavailable(f"building the {what} failed (a C/C++ compiler is required)")

    monkeypatch.setattr(pythran_backend, "build_in_subprocess", no_compiler)
    with pytest.raises(nx.BackendUnavailable, match="compiler"):
        pythran_backend._build("def f(x):\n    return x\n", "axyvora_pythran_test", "Pythran kernels", "0")
    left = sorted(p.relative_to(tmp_path).as_posix() for p in (tmp_path / "numeric" / "pythran").rglob("*"))
    assert not [p for p in left if ".build-" in p], left  # the build directory and its source are gone
    assert all((tmp_path / p).is_dir() and not any((tmp_path / p).iterdir()) for p in left)  # an empty slot only
    assert _compiled.cache_dir("pythran") == str(tmp_path / "numeric" / "pythran")


def test_pythran_compiles_user_code():
    require("pythran")
    source = """
        #pythran export rms(float64[:])
        import numpy as np
        def rms(x):
            return np.sqrt(np.mean(x * x))
    """
    mod = nx.pythran_backend.compile_module(source)
    x = RNG.standard_normal(1000)
    assert mod.rms(x) == pytest.approx(np.sqrt(np.mean(x * x)), rel=1e-12)
    assert nx.pythran_backend.compile_module(source).rms(x) == mod.rms(x)  # second call: from the cache
    with pytest.raises(ValueError, match="exports nothing"):
        nx.pythran_backend.compile_module("def f(x):\n    return x\n")
    with pytest.raises(nx.BackendUnavailable, match="failed"):
        nx.pythran_backend.compile_module("#pythran export f(float64[:])\ndef f(x):\n    return undefined_name(x)\n")
