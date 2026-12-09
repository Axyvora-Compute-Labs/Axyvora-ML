"""``axyvora.numeric`` with JAX arrays: explicit conversion, operations, transforms, devices and optimisation.

JAX's 64-bit mode is a process-wide switch: the autouse fixture turns it off for every test (JAX's
default) and restores it afterwards. Multi-device code runs in a subprocess with four virtual CPU
devices (``XLA_FLAGS`` must be set before JAX starts).
"""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import axyvora.numeric as nx
from _numeric_support import require

RNG = np.random.default_rng(7)


@pytest.fixture(autouse=True)
def jb():
    require("jax")
    from axyvora.numeric import jax_backend

    before = jax_backend.x64_enabled()
    jax_backend.enable_x64(False)
    nx.set_backend("auto")
    yield jax_backend
    jax_backend.enable_x64(before)


def _aligned(n, dtype, offset=0):
    """A C-contiguous array whose memory starts ``offset`` bytes after a 64-byte boundary."""
    item = np.dtype(dtype).itemsize
    raw = np.empty(n * item + 128, dtype=np.uint8)
    start = (-raw.ctypes.data) % 64 + offset
    out = raw[start:start + n * item].view(dtype)
    out[...] = np.arange(n)
    return out


def _f(x):
    xp = nx.array_namespace(x)
    return xp.sum(xp.tanh(x) ** 2)


def _df(x):
    t = np.tanh(x)
    return 2 * t * (1 - t ** 2)


# -- conversion ------------------------------------------------------------------------------------------ #
def test_64_bit_data_is_refused_while_jax_rounds_it(jb):
    for wide in (np.zeros(3), np.arange(3), np.zeros(3, np.complex128)):
        with pytest.raises(nx.ConversionError, match="64-bit mode is off"):
            nx.to_backend(wide, "jax")
    narrow = nx.to_backend(np.array([0.1, 0.2]), "jax", dtype=np.float32)  # rounding asked for explicitly
    assert narrow.dtype == np.float32
    with pytest.raises(nx.ConversionError):
        nx.normal((3,), seed=0, dtype=np.float64, backend="jax")
    jb.enable_x64()
    exact = nx.to_backend(np.array([0.1, 0.2]), "jax")
    assert exact.dtype == np.float64 and float(exact[0]) == 0.1


def test_cpu_conversion_shares_aligned_memory_and_copies_on_request(jb):
    a = _aligned(1000, np.float32)
    ja = nx.to_backend(a, "jax", copy=False)
    assert nx.backend_of(ja) == "jax" and ja.unsafe_buffer_pointer() == a.ctypes.data
    assert nx.to_backend(a, "jax", copy=True).unsafe_buffer_pointer() != a.ctypes.data
    back = nx.to_numpy(ja)
    assert np.shares_memory(back, a) and not back.flags.writeable  # JAX arrays are immutable
    own = nx.to_numpy(ja, copy=True)
    assert not np.shares_memory(own, a) and own.flags.writeable

    # Recent jaxlib copies host memory that is not 64-byte aligned, and then copy=False must raise;
    # older jaxlib (0.4.20) shares it. Either is correct; a silent copy is not.
    unaligned = _aligned(1000, np.float32, offset=4)
    try:
        shared = nx.to_backend(unaligned, "jax", copy=False)
    except nx.ConversionError as e:
        assert "64-byte aligned" in str(e)
    else:
        assert shared.unsafe_buffer_pointer() == unaligned.ctypes.data
    np.testing.assert_array_equal(np.asarray(nx.to_backend(unaligned, "jax")), unaligned)  # copied
    strided = a[::2]
    with pytest.raises(nx.ConversionError, match="C-contiguous"):
        nx.to_backend(strided, "jax", copy=False)
    np.testing.assert_array_equal(np.asarray(nx.to_backend(strided, "jax")), strided)


def test_families_are_never_mixed(jb):
    a = RNG.standard_normal((4, 4)).astype(np.float32)
    ja = nx.to_backend(a, "jax")
    with pytest.raises(nx.BackendMismatch, match="convert explicitly"):
        nx.matmul(a, ja)
    with pytest.raises(nx.BackendMismatch):
        nx.evaluate("x + y", x=a, y=ja)
    assert nx.array_namespace(ja).__name__ == "jax.numpy"


# -- operations ------------------------------------------------------------------------------------------ #
def test_operations_run_on_jax_and_match_numpy(jb):
    jb.enable_x64()  # compare at float64 precision
    x = RNG.standard_normal((64, 48))
    x[3, 5] = np.nan
    jx = nx.to_backend(x, "jax")
    clean = np.nan_to_num(x)
    jc = nx.to_backend(clean, "jax")

    def same(got, want, rtol=1e-10):
        assert nx.backend_of(got) == "jax" and nx.last_dispatch().backend == "jax"
        np.testing.assert_allclose(np.asarray(got), want, rtol=rtol, atol=1e-10, equal_nan=True)

    same(nx.matmul(jc, jc.T), clean @ clean.T)
    same(nx.evaluate("2*a + where(a > 0.1, sin(a)**2, -a)", a=jc),
         2 * clean + np.where(clean > 0.1, np.sin(clean) ** 2, -clean))
    for op in ("sum", "mean", "max"):
        same(getattr(nx, op)(jc, axis=0), getattr(np, op)(clean, axis=0))
    for op in ("nansum", "nanmean", "nanmin"):
        same(getattr(nx, op)(jx, axis=1), getattr(np, op)(x, axis=1))
    same(nx.nanstd(jx, axis=0, ddof=1), np.nanstd(x, axis=0, ddof=1))
    same(nx.fft(jc, axis=0), np.fft.fft(clean, axis=0))
    same(nx.irfft(nx.rfft(jc), n=48), clean)


def test_unsupported_operations_say_so(jb):
    ja = nx.to_backend(np.ones(10, np.float32), "jax")
    with pytest.raises(nx.UnsupportedOperation, match="NumPy-family arrays"):
        nx.move_mean(ja, 3)  # convert with to_numpy for moving windows
    with pytest.raises(nx.UnsupportedOperation, match="immutable"):
        nx.evaluate("a * 2", a=ja, out=ja)


def test_random_numbers_are_reproducible_jax_arrays(jb):
    a = nx.normal((1000,), seed=3, backend="jax")
    assert nx.backend_of(a) == "jax" and a.dtype == np.float32
    np.testing.assert_array_equal(np.asarray(a), np.asarray(nx.normal((1000,), seed=3, backend="jax")))
    assert not np.array_equal(np.asarray(a), np.asarray(nx.normal((1000,), seed=4, backend="jax")))
    assert abs(float(np.asarray(a).mean())) < 0.15 and abs(float(np.asarray(a).std()) - 1) < 0.1
    u = np.asarray(nx.uniform((1000,), low=2.0, high=3.0, seed=1, backend="jax"))
    assert u.min() >= 2.0 and u.max() < 3.0
    shifted = np.asarray(nx.normal((1000,), loc=5.0, scale=0.1, seed=3, backend="jax"))
    np.testing.assert_allclose(shifted, np.asarray(a) * 0.1 + 5.0, rtol=1e-6)


# -- transforms ---------------------------------------------------------------------------------------- #
def test_grad_and_value_and_grad_use_jax_for_jax_arrays(jb):
    jb.enable_x64()
    x = RNG.standard_normal(6)
    jx = nx.to_backend(x, "jax")
    g = nx.grad(_f)(jx)
    assert nx.backend_of(g) == "jax"
    np.testing.assert_allclose(np.asarray(g), _df(x), rtol=1e-12)
    np.testing.assert_allclose(nx.grad(_f)(x), _df(x), rtol=1e-12)  # NumPy: Axyvora's autograd, same answer
    value, g = nx.value_and_grad(_f)(jx)
    assert float(value) == pytest.approx(float(np.sum(np.tanh(x) ** 2)), rel=1e-12)

    def loss(w, b):
        xp = nx.array_namespace(w)
        return xp.sum((w * 2 + b) ** 2), w.shape[0]

    (value, aux), (gw, gb) = nx.value_and_grad(loss, argnums=(0, 1), has_aux=True)(jx, nx.to_backend(1.5, "jax"))
    assert aux == 6
    np.testing.assert_allclose(np.asarray(gw), 4 * (2 * x + 1.5), rtol=1e-12)
    assert float(gb) == pytest.approx(float(np.sum(2 * (2 * x + 1.5))), rel=1e-12)


def test_jit_and_vmap_use_jax_for_jax_arrays(jb):
    x = RNG.standard_normal((5, 3)).astype(np.float32)
    jx = nx.to_backend(x, "jax")
    compiled = nx.jit(_f)
    assert float(compiled(jx)) == pytest.approx(float(np.sum(np.tanh(x) ** 2)), rel=1e-5)
    assert float(compiled(jx * 2)) == pytest.approx(float(np.sum(np.tanh(2 * x) ** 2)), rel=1e-5)

    @nx.jit(backend="jax", static_argnums=1)
    def power_sum(v, k):
        return (v ** k).sum()

    assert float(power_sum(jx, 3)) == pytest.approx(float((x ** 3).sum()), rel=1e-4)
    rows = nx.vmap(lambda r: (r ** 2).sum())(jx)
    assert nx.backend_of(rows) == "jax"
    np.testing.assert_allclose(np.asarray(rows), (x ** 2).sum(axis=1), rtol=1e-5)
    np.testing.assert_allclose(nx.vmap(lambda r: (r ** 2).sum())(x), (x ** 2).sum(axis=1), rtol=1e-5)  # NumPy loop


def test_minimize_keeps_jax_arrays(jb):
    jb.enable_x64()

    def rosen(p):
        xp = nx.array_namespace(p)
        return xp.sum(100 * (p[1:] - p[:-1] ** 2) ** 2 + (1 - p[:-1]) ** 2)

    for method, options in (("adam", {"learning_rate": 0.05, "maxiter": 4000, "tol": 1e-4}),):
        res = nx.optimize.minimize(rosen, nx.to_backend(np.zeros(3), "jax"), method=method, **options)
        assert nx.backend_of(res.x) == "jax" and res.engine == "jax"
        assert res.fun < 1e-4
    require("scipy")
    res = nx.optimize.minimize(rosen, nx.to_backend(np.zeros(4), "jax"))  # L-BFGS-B through SciPy
    assert nx.backend_of(res.x) == "jax" and res.success
    np.testing.assert_allclose(np.asarray(res.x), np.ones(4), atol=1e-4)


# -- devices ------------------------------------------------------------------------------------------- #
def test_devices_are_reported(jb):
    assert jb.device_count() >= 1 and jb.device_count("cpu") >= 1
    found = [d for d in nx.devices() if d["backend"] == "jax"]
    assert found and {"type", "id", "name"} <= set(found[0])


def test_shard_and_pmap_over_four_virtual_devices():
    code = textwrap.dedent("""
        import numpy as np, jax, jax.numpy as jnp
        import axyvora.numeric as nx
        from axyvora.numeric import jax_backend as jb
        print("COUNT", jb.device_count(), jb.device_count("cpu"))
        x = np.arange(8 * 3, dtype=np.float32).reshape(8, 3)
        xs = jb.shard(nx.to_backend(x, "jax"), axis=0)
        print("SHARDS", len(xs.sharding.device_set), xs.addressable_shards[0].data.shape)
        y = jax.jit(lambda v: jnp.sin(v) * 2)(xs)
        print("SHARDED_RESULT", len(y.sharding.device_set), np.allclose(np.asarray(y), np.sin(x) * 2, atol=1e-6))
        cols = jb.shard(nx.to_backend(x.T.copy(), "jax"), axis=1)
        print("AXIS1", cols.addressable_shards[0].data.shape)
        total = jb.pmap(lambda v: jax.lax.psum(v.sum(), "i"), axis_name="i")(x.reshape(4, 2, 3))
        print("PSUM", np.allclose(np.asarray(total), x.sum()))
        try:
            jb.shard(np.ones((6, 2), np.float32))
        except ValueError as e:
            print("INDIVISIBLE", "divisible" in str(e))
    """)
    env = dict(os.environ, XLA_FLAGS="--xla_force_host_platform_device_count=4", JAX_PLATFORMS="cpu")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    lines = dict(line.split(" ", 1) for line in out.stdout.splitlines() if " " in line)
    assert lines.get("COUNT") == "4 4", out.stdout + out.stderr
    assert lines.get("SHARDS") == "4 (2, 3)"
    assert lines.get("SHARDED_RESULT") == "4 True"
    assert lines.get("AXIS1") == "(3, 2)"
    assert lines.get("PSUM") == "True"
    assert lines.get("INDIVISIBLE") == "True"
