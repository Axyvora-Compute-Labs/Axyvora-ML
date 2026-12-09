"""``axyvora.numeric`` on NVIDIA GPUs with CuPy (and JAX, when it sees a GPU).

Hardware-gated: every test needs CuPy and a usable CUDA device, and skips without one unless
``AXYVORA_REQUIRE_NUMERIC`` names ``cupy``. The self-hosted GPU workflow (``.github/workflows/gpu.yml``)
sets it, so a broken CUDA installation fails there instead of skipping. These tests have not run
on the development machine of this release, which has no NVIDIA GPU.
"""

import numpy as np
import pytest

import axyvora.numeric as nx
from _numeric_support import require

RNG = np.random.default_rng(5)


@pytest.fixture(autouse=True)
def cp():
    require("cupy")
    import cupy

    nx.set_backend("auto")
    return cupy


def test_host_and_gpu_exchange_data_only_by_explicit_copies(cp):
    x = RNG.standard_normal((256, 128)).astype(np.float32)
    g = nx.to_backend(x, "cupy")
    assert isinstance(g, cp.ndarray) and nx.backend_of(g) == "cupy"
    with pytest.raises(nx.ConversionError, match="always copies"):
        nx.to_backend(x, "cupy", copy=False)
    with pytest.raises(nx.ConversionError, match="always copies"):
        nx.to_numpy(g, copy=False)
    back = nx.to_numpy(g)
    assert isinstance(back, np.ndarray)
    np.testing.assert_array_equal(back, x)
    with pytest.raises(nx.BackendMismatch):
        nx.matmul(x, g)
    assert nx.array_namespace(g) is cp
    assert nx.to_backend(g, "cupy") is g  # already there: no copy
    assert nx.to_backend(g, "cupy", copy=True).data.ptr != g.data.ptr
    assert nx.to_backend(g, "cupy", dtype=np.float64).dtype == np.float64


def test_operations_run_on_the_gpu_and_match_numpy(cp):
    x = RNG.standard_normal((512, 256))
    x[3, 4] = np.nan
    clean = np.nan_to_num(x)
    gx, gc = nx.to_backend(x, "cupy"), nx.to_backend(clean, "cupy")

    def same(got, want, rtol=1e-10):
        assert nx.backend_of(got) == "cupy" and nx.last_dispatch().backend == "cupy"
        np.testing.assert_allclose(nx.to_numpy(got), want, rtol=rtol, atol=1e-9, equal_nan=True)

    same(nx.matmul(gc, gc.T), clean @ clean.T, rtol=1e-9)
    same(nx.evaluate("2*a + where(a > 0.1, sin(a)**2, -a)", a=gc),
         2 * clean + np.where(clean > 0.1, np.sin(clean) ** 2, -clean))
    out = cp.empty_like(gc)
    assert nx.evaluate("a * 3", a=gc, out=out) is out
    same(nx.nanmean(gx, axis=0), np.nanmean(x, axis=0))
    same(nx.nanstd(gx, axis=1, ddof=1), np.nanstd(x, axis=1, ddof=1))
    same(nx.sum(gc), clean.sum())
    same(nx.fft(gc, axis=0), np.fft.fft(clean, axis=0))
    same(nx.irfft(nx.rfft(gc), n=256), clean)
    with pytest.raises(nx.UnsupportedOperation, match="NumPy-family"):
        nx.move_mean(gc, 3)


def test_random_numbers_on_the_gpu(cp):
    a = nx.normal((1000,), seed=3, backend="cupy")
    assert nx.backend_of(a) == "cupy"
    np.testing.assert_array_equal(nx.to_numpy(a), nx.to_numpy(nx.normal((1000,), seed=3, backend="cupy")))
    u = nx.to_numpy(nx.uniform((1000,), low=1.0, high=2.0, seed=1, dtype=np.float32, backend="cupy"))
    assert u.dtype == np.float32 and u.min() >= 1.0 and u.max() < 2.0


def test_devices_memory_controls_and_best_backend(cp):
    found = [d for d in nx.devices() if d["backend"] == "cupy"]
    assert found and found[0]["total"] > 0 and 0 <= found[0]["free"] <= found[0]["total"]
    assert nx.best_backend() == "cupy" and nx.best_backend(gpu=False) == "numpy"
    nx.cupy_backend.free_memory()
    assert isinstance(nx.cupy_backend.memory_summary(), str)
    if len(found) > 1:
        assert nx.to_backend(np.ones(4), "cupy", device="cuda:1").device.id == 1


def test_dask_arrays_with_gpu_chunks(cp):
    require("dask")
    g = nx.to_backend(RNG.standard_normal((1000, 10)), "cupy")
    d = nx.get_backend("dask").from_device_array(g, chunks=(250, 10))
    m = nx.nanmean(d, axis=0)
    assert nx.backend_of(m) == "dask"
    np.testing.assert_allclose(nx.to_numpy(m), nx.to_numpy(nx.nanmean(g, axis=0)), rtol=1e-12)


def test_cupy_and_jax_exchange_through_dlpack(cp):
    require("jax")
    from axyvora.numeric import jax_backend as jb

    if jb.device_count("gpu") == 0:
        pytest.skip("JAX sees no GPU here (install jax[cuda12])")
    g = nx.to_backend(np.arange(8, dtype=np.float32), "cupy")
    j = nx.to_backend(g, "jax")
    assert nx.backend_of(j) == "jax"
    np.testing.assert_array_equal(np.asarray(j), np.arange(8, dtype=np.float32))
    assert nx.backend_of(nx.to_backend(j, "cupy")) == "cupy"
