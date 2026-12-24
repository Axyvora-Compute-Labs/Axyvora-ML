"""Online (streaming) learning: incremental models, concept-drift detection, prequential evaluation.

::

    from axyvora import online

    learner = online.OnlineLearner(model, ax.optim.SGD(model.parameters(), lr=0.05), loss_fn,
                                   replay_size=256, detector=online.ADWIN(direction="increase"))
    for x, y in stream:
        y_hat = learner.predict_one(x)       # test ...
        learner.learn_one(x, y)              # ... then train (prequential)
    online.prequential(learner, stream, metric="accuracy")   # the same loop, with a metric history

* :class:`ADWIN` (Bifet & Gavaldà 2007): keeps a window of recent errors and drops its oldest
  part whenever two sub-windows have significantly different means (Hoeffding bound with
  confidence ``delta``) — reports drift and adapts the window length automatically.
* :class:`PageHinkley`: cumulative deviation test for an increase of the mean error.
* :class:`OnlineLearner`: wraps any ``nn.Module`` + optimizer; mini-batches from a small replay
  buffer (``replay_size``) stabilise single-sample SGD; on drift it can reset the optimizer
  state, clear the replay buffer (stale data) or re-initialise the model.
* :class:`RunningStats` / :class:`OnlineStandardScaler`: Welford mean / variance for normalising
  streams whose statistics are not known in advance. Missing (NaN) and infinite values are left out,
  feature by feature; a feature that never changed is centred but not scaled.
"""

from __future__ import annotations

import copy
import math
from collections import deque
from typing import Any, Callable, Iterable, Optional

import numpy as np

from ._state import no_grad
from ._tensor import _make

__all__ = ["ADWIN", "PageHinkley", "RunningStats", "OnlineStandardScaler", "OnlineLearner", "prequential"]


def _finite(value: float) -> float:
    v = float(value)
    if not math.isfinite(v):  # it would stay in the running sums and switch the detector off for good
        raise ValueError(f"a drift detector needs finite values, got {v}")
    return v


class ADWIN:
    """Adaptive windowing drift detector over a stream of real values in ``[0, 1]`` (e.g. 0/1 errors).

    ``direction="increase"`` reports only rises of the mean (for error streams: degradation, not
    the improvement while a model warms up); ``"both"`` is the original two-sided test.
    """

    def __init__(self, delta: float = 0.002, max_window: int = 5000, min_window: int = 32, clock: int = 16,
                 direction: str = "both") -> None:
        if direction not in ("both", "increase", "decrease"):
            raise ValueError("direction must be 'both', 'increase' or 'decrease'")
        self.delta, self.max_window, self.min_window, self.clock = delta, int(max_window), int(min_window), int(clock)
        self.direction = direction
        self.window: deque = deque()
        self._sum = 0.0
        self._t = 0
        self.drifts: list[int] = []
        self.n_seen = 0

    @property
    def mean(self) -> float:
        return self._sum / len(self.window) if self.window else 0.0

    @property
    def width(self) -> int:
        return len(self.window)

    def update(self, value: float) -> bool:
        """Add a value; return True if a change was detected (and the window shrunk)."""
        v = _finite(value)
        self.window.append(v)
        self._sum += v
        self.n_seen += 1
        if len(self.window) > self.max_window:
            self._sum -= self.window.popleft()
        self._t += 1
        if self._t % self.clock or len(self.window) < 2 * self.min_window:
            return False
        detected = False
        while len(self.window) >= 2 * self.min_window:
            arr = np.fromiter(self.window, dtype=np.float64)
            n = arr.size
            cs = np.cumsum(arr)
            cuts = np.arange(self.min_window, n - self.min_window + 1, max(1, n // 64))
            n0, n1 = cuts.astype(np.float64), (n - cuts).astype(np.float64)
            mu0, mu1 = cs[cuts - 1] / n0, (cs[-1] - cs[cuts - 1]) / n1
            m = 1.0 / (1.0 / n0 + 1.0 / n1)
            var = arr.var()
            dd = math.log(2 * math.log(n) / self.delta)
            eps = np.sqrt(2 * m * var * dd) / m + 2 / (3 * m) * dd  # Bernstein bound (ADWIN2 paper)
            diff = {"both": np.abs(mu1 - mu0), "increase": mu1 - mu0, "decrease": mu0 - mu1}[self.direction]
            bad = diff > eps
            if not bad.any():
                break
            drop = int(cuts[np.flatnonzero(bad)[-1]])  # drop the oldest part up to the last significant cut
            for _ in range(drop):
                self._sum -= self.window.popleft()
            detected = True
        if detected:
            self.drifts.append(self.n_seen)
        return detected


class PageHinkley:
    """Page-Hinkley test for an increase in the mean (``threshold`` λ, tolerance ``delta``)."""

    def __init__(self, delta: float = 0.005, threshold: float = 50.0, alpha: float = 0.9999, min_samples: int = 30):
        self.delta, self.threshold, self.alpha, self.min_samples = delta, threshold, alpha, min_samples
        self.reset()
        self.drifts: list[int] = []
        self.n_seen = 0

    def reset(self) -> None:
        self.mean, self.n, self.cum, self.min_cum = 0.0, 0, 0.0, 0.0

    def update(self, value: float) -> bool:
        value = _finite(value)
        self.n += 1
        self.n_seen += 1
        self.mean += (value - self.mean) / self.n
        self.cum = self.alpha * self.cum + (value - self.mean - self.delta)
        self.min_cum = min(self.min_cum, self.cum)
        if self.n >= self.min_samples and self.cum - self.min_cum > self.threshold:
            self.drifts.append(self.n_seen)
            self.reset()
            return True
        return False


class RunningStats:
    """Welford's streaming mean and variance (per feature)."""

    def __init__(self) -> None:
        self.n = 0
        self.mean: Any = 0.0
        self._m2: Any = 0.0
        self._count: Any = 0  # per feature: the values that were not missing

    def update(self, x: Any) -> None:
        x = np.asarray(x, dtype=np.float64)
        rows = x.reshape(-1, *x.shape[1:]) if x.ndim > 1 else x.reshape(1, -1) if x.ndim == 1 else x.reshape(1)
        for r in rows:
            self.n += 1
            seen = np.isfinite(r)
            r = np.where(seen, r, self.mean)
            self._count = self._count + seen
            d = r - self.mean
            self.mean = self.mean + d / np.maximum(self._count, 1)
            self._m2 = self._m2 + d * (r - self.mean) * seen

    @property
    def var(self) -> Any:
        return self._m2 / np.maximum(self._count - 1, 1)

    @property
    def std(self) -> Any:
        return np.sqrt(self.var)


class OnlineStandardScaler:
    def __init__(self, eps: float = 1e-8) -> None:
        self.stats, self.eps = RunningStats(), eps

    def learn(self, x: Any) -> "OnlineStandardScaler":
        self.stats.update(x)
        return self

    def transform(self, x: Any) -> np.ndarray:
        if self.stats.n < 2:
            return np.asarray(x, dtype=np.float32)
        mean, std = self.stats.mean, self.stats.std
        scale = np.where(std > 1e-12 * np.abs(mean), std + self.eps, 1.0)  # constant so far: do not divide by ~0
        return ((np.asarray(x) - mean) / scale).astype(np.float32)


class OnlineLearner:
    """Incremental training of a neural model on a stream (see module docstring).

    Args:
        on_drift: ``"reset_optimizer"`` (fresh moment estimates), ``"clear_replay"``, ``"reinit"``
            (restore the initial weights) or ``None``. Combinations: a list.
        error_fn: maps ``(prediction, target)`` to the value fed to the detector (default 0/1
            misclassification for class targets, absolute error otherwise).
    """

    def __init__(self, model: Any, optimizer: Any, loss_fn: Callable, replay_size: int = 0, batch_size: int = 16,
                 detector: Any = None, on_drift: Any = "clear_replay",
                 error_fn: Optional[Callable] = None, seed: int = 0) -> None:
        self.model, self.optimizer, self.loss_fn = model, optimizer, loss_fn
        self.replay: deque = deque(maxlen=max(int(replay_size), 0) or None) if replay_size else deque(maxlen=1)
        self.use_replay = replay_size > 0
        self.batch_size = int(batch_size)
        self.detector = detector
        self.on_drift = [on_drift] if isinstance(on_drift, str) or on_drift is None else list(on_drift)
        self.error_fn = error_fn
        self.rng = np.random.default_rng(seed)
        self._init_state = copy.deepcopy(model.state_dict())
        self._opt_state = copy.deepcopy(optimizer.state_dict())
        self.n_seen = 0
        self.drift_points: list[int] = []

    def predict_one(self, x: Any) -> np.ndarray:
        with no_grad():
            self.model.eval()
            out = self.model(_make(np.asarray(x, dtype=np.float32)[None]))
            self.model.train()
        return out.numpy()[0]

    def _error(self, pred: np.ndarray, y: Any) -> float:
        if self.error_fn is not None:
            return float(self.error_fn(pred, y))
        y = np.asarray(y)
        if y.dtype.kind in "iu" and pred.ndim == 1 and pred.size > 1:
            return float(int(np.argmax(pred)) != int(y))
        return float(min(1.0, np.mean(np.abs(pred - y))))

    def learn_one(self, x: Any, y: Any, prediction: Optional[np.ndarray] = None) -> bool:
        """Update on one example; returns True if drift was detected at this example.

        An example with NaN or infinite features, or whose loss is not finite, raises ``ValueError`` and
        leaves the model as it was.
        """
        x = np.asarray(x, dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError("x contains NaN or infinite values: nothing was learned from this example")
        drift = False
        if self.detector is not None:
            pred = prediction if prediction is not None else self.predict_one(x)
            drift = bool(self.detector.update(self._error(pred, y)))
            if drift:
                self._react()
        self.replay.append((x, y))
        if self.use_replay and len(self.replay) > 1:
            k = min(self.batch_size - 1, len(self.replay) - 1)
            picks = self.rng.choice(len(self.replay) - 1, size=k, replace=False)
            batch = [self.replay[i] for i in picks] + [(x, y)]
        else:
            batch = [(x, y)]
        xb = _make(np.stack([b[0] for b in batch]))
        out = self.model(xb)
        targets = np.asarray([b[1] for b in batch])
        if targets.ndim != out.ndim and targets.size == math.prod(out.shape):
            targets = targets.reshape(out.shape)  # numbers for a model with one output: (n,) would broadcast to (n, n)
        self.optimizer.zero_grad()
        loss = self.loss_fn(out, _make(targets))
        if not np.isfinite(loss.item()):
            self.replay.pop()
            raise ValueError(f"the loss is {loss.item()}: nothing was learned from this example (check the target; "
                             "a learning rate that is too high also ends here)")
        loss.backward()
        self.optimizer.step()
        self.n_seen += 1
        if drift:
            self.drift_points.append(self.n_seen)
        return drift

    def _react(self) -> None:
        if "reinit" in self.on_drift:
            self.model.load_state_dict(self._init_state)
        if "reset_optimizer" in self.on_drift or "reinit" in self.on_drift:
            lrs = [g["lr"] for g in self.optimizer.param_groups]
            self.optimizer.load_state_dict(copy.deepcopy(self._opt_state))
            for g, lr in zip(self.optimizer.param_groups, lrs):
                g["lr"] = lr
        if "clear_replay" in self.on_drift:
            self.replay.clear()


def prequential(learner: OnlineLearner, stream: Iterable, metric: str = "accuracy", window: int = 200) -> dict:
    """Test-then-train evaluation: each example is predicted before it is learned.

    Returns ``{"history": per-example score (1/0 for accuracy, |error| otherwise), "rolling": the
    rolling mean over ``window``, "overall": mean, "drifts": positions}``.
    """
    hist = []
    for x, y in stream:
        pred = learner.predict_one(x)
        if metric == "accuracy":
            hist.append(float(int(np.argmax(pred)) == int(y)))
        else:
            hist.append(float(np.mean(np.abs(pred - np.asarray(y)))))
        learner.learn_one(x, y, prediction=pred)
    h = np.asarray(hist)
    roll = np.convolve(h, np.ones(window) / window, mode="valid") if h.size >= window else h
    return {"history": h, "rolling": roll, "overall": float(h.mean()) if h.size else float("nan"),
            "drifts": list(learner.drift_points)}

