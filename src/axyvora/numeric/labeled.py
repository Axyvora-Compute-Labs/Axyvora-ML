"""Labelled arrays with xarray: named dimensions, coordinates, Datasets, and lazy Dask-backed data.

xarray wraps NumPy, Dask (and CuPy) arrays without converting them, adding names: ``da.mean("time")``
instead of ``x.mean(axis=0)``, alignment by coordinate, and ``groupby`` on dates. This module adds the
steps most climate and other gridded-data analyses start with, each a thin, documented composition
of xarray's own API, so the results are ordinary xarray objects::

    from axyvora.numeric import labeled as lb

    ds = lb.example_dataset()                      # synthetic monthly temperatures (time, lat, lon)
    t = lb.chunk(ds["temperature"], {"time": 24})  # Dask-backed: everything below is lazy
    anom = lb.anomalies(t)                         # minus the mean seasonal cycle
    series = lb.area_weighted_mean(anom)           # global mean, weighted by cos(latitude)
    lb.rolling(series, "time", 12).compute()       # 12-month running mean, computed now

xarray coerces arrays it does not know to NumPy. JAX arrays are among them, so :func:`labeled`
refuses them rather than converting them silently: pass ``to_numpy(x)`` explicitly.

Install: ``pip install "axyvora-ml[distributed]"`` (xarray with Dask).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._base import BackendMismatch, BackendUnavailable, install_hint
from ._detect import backend_of

__all__ = ["labeled", "chunk", "climatology", "anomalies", "area_weighted_mean", "rolling", "trend",
           "example_dataset"]


def _xr() -> Any:
    try:
        import xarray as xr
    except ImportError as e:
        raise BackendUnavailable(f"xarray is not installed: {install_hint('distributed')}") from e
    return xr


def labeled(data: Any, dims: Any, coords: Any = None, *, name: Optional[str] = None,
            attrs: Optional[dict] = None) -> Any:
    """An ``xarray.DataArray`` over ``data`` (NumPy, Dask or CuPy; never copied) with named ``dims``."""
    family = backend_of(data)
    if family in ("jax", "axyvora"):
        raise BackendMismatch(f"xarray would turn {family} arrays into NumPy arrays implicitly; convert explicitly "
                              "with axyvora.numeric.to_numpy(x) first")
    return _xr().DataArray(data, dims=dims, coords=coords, name=name, attrs=attrs)


def chunk(obj: Any, chunks: Any = "auto") -> Any:
    """``obj.chunk(chunks)``: the DataArray or Dataset backed by Dask, so operations become lazy."""
    try:
        return obj.chunk(chunks)
    except (ImportError, ValueError) as e:
        if "dask" in str(e).lower():
            raise BackendUnavailable(f"chunking needs Dask: {install_hint('distributed')}") from e
        raise


def _chunks_along(obj: Any, dim: str) -> Optional[tuple]:
    """The Dask chunk sizes of ``obj`` along ``dim``, or None when it is not Dask-backed there."""
    sizes = getattr(obj, "chunksizes", None) or {}  # {} for NumPy-backed data
    return tuple(sizes[dim]) if dim in sizes else None


def climatology(obj: Any, dim: str = "time", group: str = "month") -> Any:
    """Mean over ``dim`` for each ``group`` of its dates (``"month"``, ``"season"``, ``"dayofyear"``)."""
    return obj.groupby(f"{dim}.{group}").mean(dim)


def anomalies(obj: Any, dim: str = "time", group: str = "month") -> Any:
    """``obj`` minus its :func:`climatology`: departures from the mean seasonal cycle."""
    grouped = obj.groupby(f"{dim}.{group}")
    out = grouped - grouped.mean(dim)
    before, after = _chunks_along(obj, dim), _chunks_along(out, dim)
    if before is not None and after is not None and len(after) > len(before):
        # Some xarray and Dask versions (xarray 2025.6 with Dask 2026.11) return one chunk per date
        # here: hundreds of tiny tasks, and too short for a later rolling window. Keep the input's.
        out = out.chunk({dim: before})
    return out


def area_weighted_mean(obj: Any, lat: str = "lat", dims: Optional[tuple] = None) -> Any:
    """Mean over ``dims`` (default: ``lat`` and ``lon``) with ``cos(latitude)`` weights, the area of a
    cell on a regular latitude-longitude grid. NaNs (land, missing data) are skipped."""
    if dims is None:
        dims = tuple(d for d in (lat, "lon") if d in obj.dims)
    weights = np.cos(np.deg2rad(obj[lat]))
    return obj.weighted(weights).mean(dims)


def rolling(obj: Any, dim: str, window: int, op: str = "mean", *, min_periods: Optional[int] = None,
            center: bool = False) -> Any:
    """Moving-window ``op`` (``mean``, ``sum``, ``std``, ``var``, ``min``, ``max``, ``median``) along
    ``dim``. Trailing windows unless ``center``; positions with fewer than ``min_periods`` values
    (default: ``window``) are NaN."""
    if op not in ("mean", "sum", "std", "var", "min", "max", "median"):
        raise ValueError(f"unknown rolling op {op!r}")
    chunks = _chunks_along(obj, dim)
    if chunks is not None and min(chunks) < window:
        # xarray runs the window over each Dask chunk plus its neighbours' overlap, which fails (or, with
        # Bottleneck, raises "Moving window must between 1 and n") when a chunk is shorter than the window
        obj = obj.chunk({dim: min(obj.sizes[dim], max(window, *chunks))})
    return getattr(obj.rolling({dim: window}, min_periods=min_periods, center=center), op)()


def trend(obj: Any, dim: str = "time", per: float = 365.25) -> Any:
    """Least-squares linear trend along ``dim``: change per ``per`` days for a datetime coordinate,
    per unit of the coordinate otherwise."""
    coord = obj[dim]
    fit = obj.polyfit(dim, deg=1, skipna=True)
    slope = (fit["polyfit_coefficients"] if "polyfit_coefficients" in fit else
             next(iter(fit.data_vars.values()))).sel(degree=1, drop=True)
    if np.issubdtype(coord.dtype, np.datetime64):
        slope = slope * 86_400e9 * per  # xarray fits against nanoseconds
    return slope


def example_dataset(years: int = 10, nlat: int = 18, nlon: int = 36, *, seed: int = 0,
                    warming: float = 0.02, noise: float = 1.0) -> Any:
    """A synthetic monthly surface-temperature Dataset (``time``, ``lat``, ``lon``) for examples and
    tests: a latitude gradient, a seasonal cycle of opposite sign in each hemisphere, a warming
    trend of ``warming`` degrees per year, and Gaussian noise of standard deviation ``noise``.
    Not real data."""
    xr = _xr()
    import pandas as pd

    rng = np.random.default_rng(seed)
    time = pd.date_range("2000-01-01", periods=12 * years, freq="MS")
    lat = np.linspace(-85.0, 85.0, nlat)
    lon = np.linspace(0.0, 350.0, nlon)
    months = np.arange(time.size)
    base = 28.0 - 0.4 * np.abs(lat)[None, :, None]
    season = 8.0 * np.sin(np.deg2rad(lat))[None, :, None] * np.cos(2 * np.pi * (months[:, None, None] % 12) / 12)
    drift = warming * months[:, None, None] / 12.0
    jitter = noise * rng.standard_normal((time.size, nlat, nlon))
    temperature = (base + season + drift + jitter).astype(np.float32)
    return xr.Dataset({"temperature": (("time", "lat", "lon"), temperature, {"units": "degC"})},
                      coords={"time": time, "lat": lat, "lon": lon},
                      attrs={"title": "synthetic temperatures (axyvora.numeric.labeled.example_dataset)"})
