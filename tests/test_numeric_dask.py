"""``axyvora.numeric`` with Dask (lazy, chunked, distributed) and xarray (labelled) arrays.

Every operation on a Dask array must return a Dask array without computing anything, and give the
in-memory NumPy answer once computed, including moving windows whose windows cross chunk borders.
"""

import numpy as np
import pytest

import axyvora.numeric as nx
from _numeric_support import require, require_module
from axyvora.numeric.numpy_backend import moving_reference

RNG = np.random.default_rng(11)


@pytest.fixture(autouse=True)
def _dask():
    require("dask")
    nx.set_backend("auto")
    yield


def _lazy(x):
    return nx.backend_of(x) == "dask"


# -- conversion ------------------------------------------------------------------------------------------ #
def test_conversion_wraps_numpy_memory_unless_a_copy_is_asked_for():
    x = RNG.standard_normal((1000, 20))
    d = nx.to_backend(x, "dask", chunks=(250, 20))
    assert _lazy(d) and d.chunks == ((250,) * 4, (20,))
    x[0, 0] = 123.0  # the graph reads the NumPy array it was made from
    assert float(d[0, 0].compute()) == 123.0
    c = nx.to_backend(x, "dask", copy=True)
    x[0, 0] = -1.0
    assert float(c[0, 0].compute()) == 123.0
    np.testing.assert_array_equal(nx.to_numpy(d), x)
    with pytest.raises(nx.ConversionError, match="computed into new memory"):
        nx.to_numpy(d, copy=False)
    f32 = nx.to_backend(x, "dask", dtype=np.float32)
    assert f32.dtype == np.float32 and _lazy(f32)


def test_numpy_operands_join_dask_arrays():
    d = nx.to_backend(np.ones((100, 4)), "dask", chunks=50)
    r = nx.evaluate("a + b", a=d, b=np.arange(4.0))
    assert _lazy(r) and nx.last_dispatch().backend == "dask"
    np.testing.assert_allclose(nx.to_numpy(r), 1 + np.arange(4.0)[None, :].repeat(100, axis=0))
    m = nx.matmul(d, np.ones((4, 2)))
    assert _lazy(m)
    np.testing.assert_allclose(nx.to_numpy(m), np.full((100, 2), 4.0))
    with pytest.raises(nx.UnsupportedOperation, match="lazy"):
        nx.evaluate("a * 2", a=d, out=d)


# -- operations ------------------------------------------------------------------------------------------ #
def test_operations_stay_lazy_and_match_numpy():
    x = RNG.standard_normal((600, 40))
    x[RNG.random(x.shape) < 0.05] = np.nan
    clean = np.nan_to_num(x)
    d = nx.to_backend(x, "dask", chunks=(100, 20))
    dc = nx.to_backend(clean, "dask", chunks=(100, 20))
    cases = [
        ("matmul", nx.matmul(dc, dc.T), clean @ clean.T),
        ("evaluate", nx.evaluate("2*a + where(a > 0.1, sin(a), -a)", a=dc),
         2 * clean + np.where(clean > 0.1, np.sin(clean), -clean)),
        ("nanmean", nx.nanmean(d, axis=0), np.nanmean(x, axis=0)),
        ("nanstd", nx.nanstd(d, axis=1, ddof=1), np.nanstd(x, axis=1, ddof=1)),
        ("nanmax", nx.nanmax(d), np.nanmax(x)),
        ("sum", nx.sum(dc, axis=0), clean.sum(axis=0)),
        ("fft", nx.fft(dc, axis=0), np.fft.fft(clean, axis=0)),  # axis 0 spans 6 chunks: rechunked lazily
        ("rfft", nx.rfft(dc, axis=1), np.fft.rfft(clean, axis=1)),
    ]
    for name, got, want in cases:
        assert _lazy(got), name
        np.testing.assert_allclose(nx.to_numpy(got), want, rtol=1e-10, atol=1e-10, equal_nan=True, err_msg=name)


@pytest.mark.parametrize("op", nx.MOVING)
def test_moving_windows_cross_chunk_borders(op):
    x = RNG.standard_normal((500, 3))
    x[RNG.random(x.shape) < 0.1] = np.nan
    d = nx.to_backend(x, "dask", chunks=(7, 3))  # chunks shorter than the window: rechunked
    for window, min_count in [(1, 1), (5, 3), (20, None)]:
        kw = {"ddof": 1} if op in ("std", "var") else {}
        got = getattr(nx, f"move_{op}")(d, window, axis=0, min_count=min_count, **kw)
        assert _lazy(got)
        want = moving_reference(x, window, op, 0, min_count or window, kw.get("ddof", 0))
        np.testing.assert_allclose(nx.to_numpy(got), want, rtol=1e-9, atol=1e-10, equal_nan=True,
                                   err_msg=f"window={window}")
    f32 = getattr(nx, f"move_{op}")(d.astype(np.float32), 5, axis=0)
    assert f32.dtype == np.float32 and nx.to_numpy(f32).dtype == np.float32


def test_nothing_is_computed_until_asked():
    import dask
    import dask.array as da

    calls = []

    def load():
        calls.append(1)
        return np.arange(400.0).reshape(100, 4)

    d = da.from_delayed(dask.delayed(load)(), shape=(100, 4), dtype=np.float64)
    result = nx.nanmean(nx.move_mean(nx.evaluate("a * 2", a=d), 5, axis=0), axis=0)
    assert calls == [] and _lazy(result)
    want = np.nanmean(moving_reference(np.arange(400.0).reshape(100, 4) * 2, 5, "mean", 0, 5, 0), axis=0)
    np.testing.assert_allclose(nx.to_numpy(result), want)
    assert calls == [1]


def test_random_numbers_are_lazy_and_reproducible():
    a = nx.normal((2000, 10), seed=5, backend="dask")
    assert _lazy(a)
    np.testing.assert_array_equal(nx.to_numpy(a), nx.to_numpy(nx.normal((2000, 10), seed=5, backend="dask")))
    assert not np.array_equal(nx.to_numpy(a), nx.to_numpy(nx.normal((2000, 10), seed=6, backend="dask")))
    u = nx.to_numpy(nx.uniform((1000,), low=-1.0, high=1.0, seed=2, backend="dask"))
    assert u.min() >= -1.0 and u.max() < 1.0
    assert nx.normal((10,), seed=1, dtype=np.float32, backend="dask").dtype == np.float32


def test_a_memory_mapped_file_is_processed_chunk_by_chunk(tmp_path):
    # the pattern for data larger than RAM: the file stays on disk, each task reads one chunk
    import tracemalloc

    path = tmp_path / "series.npy"
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(40_000, 50))
    mm[:] = RNG.standard_normal(mm.shape).astype(np.float32)
    mm.flush()
    del mm
    on_disk = np.load(path, mmap_mode="r")
    tracemalloc.start()
    try:
        d = nx.to_backend(on_disk, "dask", chunks=(4_000, 50))
        held = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
    assert held < on_disk.nbytes / 20, f"{held} bytes held for an {on_disk.nbytes}-byte file"  # not read
    got = nx.to_numpy(nx.nanmean(nx.move_mean(d, 10, axis=0), axis=0))
    want = np.nanmean(moving_reference(np.asarray(on_disk), 10, "mean", 0, 10, 0), axis=0)
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-7)  # float32 column means near zero


def test_a_local_cluster_runs_the_same_graph():
    require_module("distributed")
    from axyvora.numeric import dask_backend as dkb

    x = RNG.standard_normal((4_000, 8))
    lazy = nx.nanstd(nx.move_mean(nx.to_backend(x, "dask", chunks=(1_000, 8)), 5, axis=0), axis=0)
    local = nx.to_numpy(lazy)
    with dkb.local_cluster(n_workers=2, threads_per_worker=1) as client:
        assert dkb.active_client() is client
        workers = nx.get_backend("dask").devices()
        assert len(workers) == 2 and all(w["type"] == "worker" for w in workers)
        on_cluster = nx.to_numpy(lazy)
    assert dkb.active_client() is None
    np.testing.assert_allclose(on_cluster, local, rtol=1e-12)


# -- xarray --------------------------------------------------------------------------------------------- #
@pytest.fixture
def lb():
    require_module("xarray", "pandas")
    from axyvora.numeric import labeled

    return labeled


def test_labelled_climate_steps_are_lazy_and_match_numpy(lb):
    ds = lb.example_dataset(years=4, nlat=6, nlon=8, noise=0.5)
    t = lb.chunk(ds["temperature"], {"time": 12})
    assert _lazy(t.data)
    series = lb.area_weighted_mean(lb.anomalies(t))
    smooth = lb.rolling(series, "time", 12)
    assert _lazy(series.data) and _lazy(smooth.data)

    x = ds["temperature"].values.astype(np.float64)  # the same steps written out in NumPy
    month = np.arange(x.shape[0]) % 12
    climatology = np.stack([x[month == m].mean(axis=0) for m in range(12)])
    w = np.cos(np.deg2rad(ds["lat"].values))[None, :, None]
    series_np = ((x - climatology[month]) * w).sum(axis=(1, 2)) / (w.sum() * x.shape[2])
    np.testing.assert_allclose(series.compute().values, series_np, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(smooth.compute().values, moving_reference(series_np, 12, "mean", 0, 12, 0),
                               rtol=1e-4, atol=1e-5, equal_nan=True)


def test_rolling_and_anomalies_keep_usable_chunks(lb):
    """xarray 2025.6 with Dask 2026.11 splits a groupby result into one chunk per date; a rolling window
    longer than the chunks then failed ("Moving window (=12) must between 1 and 11")."""
    ds = lb.example_dataset(years=3, nlat=4, nlon=4, noise=0.5)
    t = lb.chunk(ds["temperature"], {"time": 12})
    assert lb.anomalies(t).chunksizes["time"] == t.chunksizes["time"]
    series = lb.area_weighted_mean(ds["temperature"])
    expect = lb.rolling(series, "time", 12, op="mean").values
    for size in (1, 5):
        got = lb.rolling(lb.chunk(series, {"time": size}), "time", 12, op="mean")
        assert _lazy(got.data)
        np.testing.assert_allclose(got.compute().values, expect, rtol=1e-6, atol=1e-7, equal_nan=True)


def test_trend_recovers_the_warming_rate(lb):
    ds = lb.example_dataset(years=10, nlat=4, nlon=4, noise=0.0, warming=0.03)
    assert float(lb.trend(lb.area_weighted_mean(ds["temperature"]))) == pytest.approx(0.03, rel=0.02)


def test_labelled_arrays_wrap_without_copying_and_refuse_jax(lb):
    data = np.ones((3, 2))
    arr = lb.labeled(data, ("x", "y"), name="ones")
    assert np.shares_memory(arr.values, data)
    as_dask = nx.to_backend(arr, "dask", chunks=1)
    assert _lazy(as_dask.data) and as_dask.dims == ("x", "y")
    with pytest.raises(nx.BackendMismatch, match="no array namespace"):
        nx.array_namespace(arr)
    require("jax")
    with pytest.raises(nx.BackendMismatch, match="to_numpy"):
        lb.labeled(nx.to_backend(np.ones((2, 2), np.float32), "jax"), ("a", "b"))
