"""Time-series forecasting: windows, baselines, neural forecasters, metrics and backtesting.

::

    from axyvora import timeseries as ts

    X, Y = ts.make_windows(series, input_len=96, horizon=24)        # (n, 96), (n, 24) [+ channels]
    model = ts.DLinear(input_len=96, horizon=24)                     # or ts.NBeats(96, 24)
    ax.Trainer(model, ax.optim.Adam(model.parameters(), 1e-3), ax.nn.MSELoss()).fit((X, Y), epochs=20)
    report = ts.backtest(lambda hist: model_forecast(hist), series, input_len=96, horizon=24, n_windows=20)
    ts.mase(y_true, y_pred, y_train, season=24)

* **Baselines** — :func:`naive_forecast`, :func:`seasonal_naive_forecast`,
  :func:`seasonal_mean_forecast` (same weekday averaged over the last weeks), :class:`HoltWinters`
  (additive level, optional damped trend and season, smoothing constants fitted by minimising
  one-step squared error).
  Always compare against them: on many series they are hard to beat.
* **DLinear** (Zeng et al. 2023): moving-average decomposition into trend and remainder, one
  linear map each from the input window to the horizon.
* **N-BEATS** (Oreshkin et al. 2020, generic architecture): stacks of fully connected blocks, each
  emitting a backcast (subtracted from its input) and a forecast (summed).
* **Metrics** — MAE, RMSE, MAPE, sMAPE and MASE (scaled by the in-sample seasonal-naive error).
* **Backtesting** — rolling-origin evaluation: forecast from many cut-off points, never using data
  after the cut-off.

Models take ``(batch, input_len)`` or ``(batch, input_len, channels)`` inputs (channels modelled
independently, "channel-independent" as in DLinear/PatchTST).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from . import ops as _ops
from ._tensor import Tensor
from .nn import functional as F
from .nn.modules.layers import Linear
from .nn.modules.module import Module, ModuleList

__all__ = ["make_windows", "naive_forecast", "seasonal_naive_forecast", "seasonal_mean_forecast", "HoltWinters",
           "DLinear", "NBeats", "mae", "rmse", "mape", "smape", "mase", "backtest", "BacktestReport"]


def make_windows(series: Any, input_len: int, horizon: int, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Sliding ``(inputs, targets)`` pairs from a ``(T,)`` or ``(T, C)`` series."""
    if min(input_len, horizon, stride) < 1:
        raise ValueError("input_len, horizon and stride must be at least 1")
    s = np.asarray(series, dtype=np.float32)
    n = (len(s) - input_len - horizon) // stride + 1
    if n <= 0:
        raise ValueError(f"series of length {len(s)} is too short for input_len={input_len} + horizon={horizon}")
    starts = np.arange(n) * stride
    idx_in = starts[:, None] + np.arange(input_len)[None]
    idx_out = starts[:, None] + input_len + np.arange(horizon)[None]
    return s[idx_in], s[idx_out]


# --------------------------------------------------------------------------- #
# baselines
# --------------------------------------------------------------------------- #
def naive_forecast(history: np.ndarray, horizon: int) -> np.ndarray:
    h = np.asarray(history)
    if h.shape[-1] == 0:
        raise ValueError("the history is empty")
    return np.repeat(h[..., -1:], horizon, axis=-1)


def seasonal_naive_forecast(history: np.ndarray, horizon: int, season: int) -> np.ndarray:
    h = np.asarray(history)
    if not 1 <= season <= h.shape[-1]:
        raise ValueError(f"need at least one season ({season}) of history; got {h.shape[-1]}")
    last = h[..., -season:]
    reps = -(-horizon // season)
    return np.concatenate([last] * reps, axis=-1)[..., :horizon]


def seasonal_mean_forecast(history: np.ndarray, horizon: int, season: int, cycles: int = 4) -> np.ndarray:
    """The mean of the same seasonal position over the last ``cycles`` seasons (for daily retail data:
    the average of the same weekday over the last ``cycles`` weeks). Less noisy than the seasonal
    naive forecast and often hard to beat; ``cycles`` is capped by the history available."""
    h = np.asarray(history, dtype=np.float64)
    k = min(cycles, h.shape[-1] // season)
    if k < 1:
        raise ValueError(f"need at least one season ({season}) of history; got {h.shape[-1]}")
    last = h[..., -k * season:].reshape(h.shape[:-1] + (k, season)).mean(axis=-2)
    reps = -(-horizon // season)
    return np.concatenate([last] * reps, axis=-1)[..., :horizon]


class HoltWinters:
    """Additive Holt-Winters exponential smoothing: level, optional (damped) trend, optional season.

    The smoothing constants (and the damping factor with ``damped=True``) minimise the one-step-ahead
    squared error over a grid; all grid points are run at once as arrays. Initial states follow the
    usual heuristic: the level is the mean of the first season, the trend the change between the
    means of the first two seasons, the seasonal indices the first season's deviations from that trend,
    and smoothing starts after the first season (without a season: ``y[0]`` and ``y[1] - y[0]``).

    ``trend=False`` smooths level and season only (ETS(A,N,A)); ``damped=True`` lets the trend fade
    over the horizon (``phi`` from ``(0.8, 0.9, 0.98)``), usually the safer choice for multi-step
    forecasts of noisy series. ``params`` holds the chosen ``(alpha, beta, gamma)``, ``phi`` the
    damping factor (1 without damping).
    """

    PHIS = (0.8, 0.9, 0.98)

    def __init__(self, season: Optional[int] = None, grid: int = 6, *, trend: bool = True,
                 damped: bool = False) -> None:
        if damped and not trend:
            raise ValueError("damped=True needs trend=True")
        self.season, self.grid, self.trend, self.damped = season, grid, trend, damped
        self.params: Optional[tuple[float, float, float]] = None
        self.phi = 1.0

    def _initial(self, y: np.ndarray) -> tuple[float, float, np.ndarray, int]:
        m = self.season or 0
        if m:
            if len(y) <= m:
                raise ValueError(f"Holt-Winters with season={m} needs more than {m} observations; got {len(y)}")
            mean0 = float(y[:m].mean())
            trend = float(y[m:2 * m].mean() - mean0) / m if self.trend and len(y) >= 2 * m else 0.0
            centred = (np.arange(m) - (m - 1) / 2) * trend  # the trend inside the first season
            return mean0 + (m - 1) / 2 * trend, trend, y[:m] - mean0 - centred, m
        if len(y) < 2:
            raise ValueError("Holt-Winters needs at least 2 observations")
        return float(y[0]), float(y[1] - y[0]) if self.trend else 0.0, np.zeros(0), 1

    def _run(self, y: np.ndarray, a: np.ndarray, b: np.ndarray, g: np.ndarray, phi: np.ndarray) -> tuple:
        """The smoothing recursion for every parameter set at once (arrays of equal length)."""
        level0, trend0, season0, t0 = self._initial(y)
        m = self.season or 0
        level, trend = np.full(a.shape, level0), np.full(a.shape, trend0)
        season = np.tile(season0, (a.size, 1))
        sse = np.zeros(a.shape)
        for t in range(t0, len(y)):
            yt = y[t]
            s = season[:, t % m] if m else 0.0
            damped_trend = phi * trend
            err = yt - (level + damped_trend + s)
            sse += err * err
            new_level = a * (yt - s) + (1 - a) * (level + damped_trend)
            if self.trend:
                trend = b * (new_level - level) + (1 - b) * damped_trend
            if m:
                season[:, t % m] = g * (yt - new_level) + (1 - g) * s
            level = new_level
        return level, trend, season, sse

    def fit(self, y: Any) -> "HoltWinters":
        y = np.asarray(y, dtype=np.float64)
        if y.ndim != 1:
            raise ValueError(f"fit takes one series, got an array of shape {y.shape}: fit each column on its own")
        if not np.isfinite(y).all():
            raise ValueError("the series contains NaN or infinite values; fill or drop them first")
        vals = np.linspace(0.05, 0.95, self.grid)
        betas = vals[: max(2, self.grid // 2)] if self.trend else np.zeros(1)
        gammas = vals if self.season else np.zeros(1)
        phis = np.array(self.PHIS if self.damped else (1.0,))
        a, b, g, phi = (v.reshape(-1) for v in np.meshgrid(vals, betas, gammas, phis, indexing="ij"))
        level, trend, season, sse = self._run(y, a, b, g, phi)
        k = int(np.argmin(sse))
        self.params = (float(a[k]), float(b[k]), float(g[k]))
        self.phi = float(phi[k])
        self._state = (float(level[k]), float(trend[k]), season[k].copy(), float(sse[k]))
        self._n = len(y)
        return self

    def forecast(self, horizon: int) -> np.ndarray:
        if self.params is None:
            raise RuntimeError("call fit() first")
        level, trend, season, _ = self._state
        m = self.season or 0
        steps = np.arange(1, horizon + 1)
        growth = np.cumsum(self.phi ** steps) if self.damped else steps
        s = season[(self._n - 1 + steps) % m] if m else 0.0
        return level + growth * trend + s


# --------------------------------------------------------------------------- #
# neural forecasters
# --------------------------------------------------------------------------- #
def _to_bc(x: Tensor) -> tuple[Tensor, Optional[int]]:
    """(B, L) or (B, L, C) -> (B*C, L) and the channel count."""
    if x.ndim == 2:
        return x, None
    b, length, c = x.shape
    return x.permute(0, 2, 1).reshape((b * c, length)), c


def _from_bc(y: Tensor, c: Optional[int]) -> Tensor:
    if c is None:
        return y
    bc, h = y.shape
    return y.reshape((bc // c, c, h)).permute(0, 2, 1)


class DLinear(Module):
    def __init__(self, input_len: int, horizon: int, kernel_size: int = 25) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        self.input_len, self.horizon, self.kernel_size = input_len, horizon, kernel_size
        self.trend = Linear(input_len, horizon)
        self.seasonal = Linear(input_len, horizon)

    def decompose(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Moving-average trend (edges padded by repetition) and the remainder."""
        k = self.kernel_size // 2
        padded = _ops.concatenate([x[:, :1].repeat(k, axis=1), x, x[:, -1:].repeat(k, axis=1)], axis=1)
        csum = _ops.cumsum(padded, axis=1)
        csum = _ops.concatenate([_ops.zeros((x.shape[0], 1), dtype=x.dtype), csum], axis=1)
        trend = (csum[:, self.kernel_size:] - csum[:, :-self.kernel_size]) / self.kernel_size
        return trend, x - trend

    def forward(self, x: Tensor) -> Tensor:
        xb, c = _to_bc(_ops.as_tensor(x))
        trend, seasonal = self.decompose(xb)
        return _from_bc(self.trend(trend) + self.seasonal(seasonal), c)


class _NBeatsBlock(Module):
    def __init__(self, input_len: int, horizon: int, width: int, layers: int) -> None:
        super().__init__()
        dims = [input_len] + [width] * layers
        self.fc = ModuleList([Linear(a, b) for a, b in zip(dims[:-1], dims[1:])])
        self.backcast = Linear(width, input_len)
        self.forecast = Linear(width, horizon)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        h = x
        for lin in self.fc:
            h = F.relu(lin(h))
        return self.backcast(h), self.forecast(h)


class NBeats(Module):
    def __init__(self, input_len: int, horizon: int, n_blocks: int = 3, width: int = 256, layers: int = 4,
                 normalize: bool = True) -> None:
        super().__init__()
        self.blocks = ModuleList([_NBeatsBlock(input_len, horizon, width, layers) for _ in range(n_blocks)])
        self.normalize = normalize

    def forward(self, x: Tensor) -> Tensor:
        xb, c = _to_bc(_ops.as_tensor(x))
        if self.normalize:  # per-window level/scale, restored on the output
            mu = xb.mean(axis=1, keepdims=True)
            sd = ((xb - mu) ** 2).mean(axis=1, keepdims=True).sqrt() + 1e-5
            xb = (xb - mu) / sd
        residual, forecast = xb, None
        for block in self.blocks:
            back, fore = block(residual)
            residual = residual - back
            forecast = fore if forecast is None else forecast + fore
        if self.normalize:
            forecast = forecast * sd + mu
        return _from_bc(forecast, c)


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def _np(a: Any) -> np.ndarray:
    return np.asarray(a.numpy() if isinstance(a, Tensor) else a, dtype=np.float64)


def _pair(y: Any, p: Any) -> tuple[np.ndarray, np.ndarray]:
    y, p = _np(y), _np(p)
    if y.shape != p.shape:  # (n,) against (n, 1) would broadcast to every pair and give a wrong score
        raise ValueError(f"truth and prediction differ in shape: {y.shape} and {p.shape}")
    return y, p


def mae(y: Any, p: Any) -> float:
    y, p = _pair(y, p)
    return float(np.mean(np.abs(y - p)))


def rmse(y: Any, p: Any) -> float:
    y, p = _pair(y, p)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mape(y: Any, p: Any, eps: float = 1e-8) -> float:
    y, p = _pair(y, p)
    return float(np.mean(np.abs((y - p) / np.maximum(np.abs(y), eps))) * 100)


def smape(y: Any, p: Any) -> float:
    y, p = _pair(y, p)
    denom = np.abs(y) + np.abs(p)
    return float(np.mean(np.where(denom == 0, 0.0, 2 * np.abs(y - p) / np.where(denom == 0, 1, denom))) * 100)


def mase(y: Any, p: Any, y_train: Any, season: int = 1) -> float:
    """MAE scaled by the in-sample MAE of the seasonal naive forecast (< 1 beats it)."""
    tr = _np(y_train)
    if not 1 <= season < len(tr):
        raise ValueError(f"MASE with season={season} needs more than {season} training values; got {len(tr)}")
    scale = np.mean(np.abs(tr[season:] - tr[:-season]))
    return mae(y, p) / max(scale, 1e-12)


# --------------------------------------------------------------------------- #
# backtesting
# --------------------------------------------------------------------------- #
@dataclass
class BacktestReport:
    metrics: dict
    per_window: list = field(default_factory=list)

    def __repr__(self) -> str:
        return "BacktestReport(" + ", ".join(f"{k}={v:.4g}" for k, v in self.metrics.items()) + ")"


def backtest(forecast_fn: Callable[[np.ndarray], np.ndarray], series: Any, input_len: int, horizon: int,
             n_windows: int = 10, season: int = 1, step: Optional[int] = None) -> BacktestReport:
    """Rolling-origin evaluation of ``forecast_fn(history) -> (horizon,)`` on the end of ``series``.

    The last ``n_windows`` cut-offs, ``step`` apart (default ``horizon``), are evaluated; each
    forecast sees only data before its cut-off (``history`` is everything before it).
    """
    s = np.asarray(series, dtype=np.float64)
    step = step or horizon
    first = len(s) - horizon - (n_windows - 1) * step
    if first < input_len + season:
        raise ValueError("series too short for this many backtest windows")
    rows, ys, ps = [], [], []
    for k in range(n_windows):
        cut = first + k * step
        hist, truth = s[:cut], s[cut:cut + horizon]
        pred = np.asarray(forecast_fn(hist), dtype=np.float64).reshape(truth.shape)
        rows.append({"cutoff": cut, "mae": mae(truth, pred), "mase": mase(truth, pred, hist, season)})
        ys.append(truth)
        ps.append(pred)
    y, p = np.stack(ys), np.stack(ps)
    metrics = {"mae": mae(y, p), "rmse": rmse(y, p), "smape": smape(y, p),
               "mase": float(np.mean([r["mase"] for r in rows]))}
    return BacktestReport(metrics, rows)

