"""Hyperparameter search: grid, random and TPE sampling with early stopping of bad trials.

::

    from axyvora import tune

    space = {"lr": tune.loguniform(1e-4, 1e-1), "hidden": tune.choice([32, 64, 128]),
             "dropout": tune.uniform(0.0, 0.5), "layers": tune.randint(1, 4)}

    def objective(trial):
        model = make_model(trial.params["hidden"], trial.params["layers"], trial.params["dropout"])
        opt = ax.optim.Adam(model.parameters(), lr=trial.params["lr"])
        for epoch in range(20):
            train_one_epoch(model, opt)
            trial.report(val_accuracy(model), step=epoch)   # raises tune.TrialPruned if hopeless
        return val_accuracy(model)

    study = tune.run(objective, space, num_samples=40, mode="max", sampler="tpe",
                     scheduler=tune.ASHA(min_steps=2, reduction_factor=3), seed=0)
    study.best_params, study.best_value
    print(study.summary())

* **Samplers**: ``"grid"`` (every combination of ``choice``/``grid`` values), ``"random"``, and
  ``"tpe"`` — the Tree-structured Parzen Estimator (Bergstra et al. 2011): after
  ``n_startup`` random trials, each parameter is drawn from a density of the best trials
  (top ``gamma`` fraction) and chosen to maximise ``l(x) / g(x)`` against the rest.
* **Schedulers** (early stopping through ``trial.report``): :class:`ASHA` — asynchronous successive
  halving (Li et al. 2020): at rungs ``min_steps * eta^k`` a trial continues only if it is in
  the top ``1/eta`` of the trials that reached that rung; :class:`MedianStopping` — stop
  when worse than the median of other trials at the same step.
* Reproducible: with ``seed`` the sampler and every trial's ``ax.manual_seed`` are seeded.
* Optional tracking: ``tracker=ax.tracking.Tracker(...)`` logs each trial as a run.
* A failing trial is recorded as ``FAILED`` with its traceback (``study.failed``) and the
  search continues; if no trial completes, :func:`run` raises.
"""

from __future__ import annotations

import csv
import itertools
import logging
import math
import threading
import time
import traceback
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

__all__ = ["uniform", "loguniform", "randint", "choice", "grid", "run", "Study", "Trial", "TrialPruned", "ASHA",
           "MedianStopping", "TPESampler", "RandomSampler", "GridSampler", "EvolutionSampler"]

log = logging.getLogger("axyvora.tune")


# --------------------------------------------------------------------------- #
# search space
# --------------------------------------------------------------------------- #
class Domain:
    """A parameter's distribution. ``kind``: ``float``, ``int`` or ``cat``."""

    kind = "float"
    log = False

    def sample(self, rng: np.random.Generator) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError


class _Float(Domain):
    def __init__(self, low: float, high: float, log: bool) -> None:
        if not low < high:
            raise ValueError(f"need low < high, got {low}, {high}")
        if log and low <= 0:
            raise ValueError("loguniform needs low > 0")
        self.low, self.high, self.log = float(low), float(high), log

    def to_internal(self, v: float) -> float:
        return math.log(v) if self.log else v

    def from_internal(self, u: float) -> float:
        # exp(log(0.1)) is 0.10000000000000002: rounding must not leave the range
        return min(max(float(math.exp(u)) if self.log else float(u), self.low), self.high)

    @property
    def bounds(self) -> tuple[float, float]:
        return self.to_internal(self.low), self.to_internal(self.high)

    def sample(self, rng: np.random.Generator) -> float:
        lo, hi = self.bounds
        return self.from_internal(rng.uniform(lo, hi))

    def __repr__(self) -> str:
        return f"{'loguniform' if self.log else 'uniform'}({self.low}, {self.high})"


class _Int(_Float):
    kind = "int"

    def __init__(self, low: int, high: int, log: bool = False) -> None:
        if not int(low) < int(high):
            raise ValueError(f"randint needs low < high, got {low}, {high}")
        self.ilow, self.ihigh = int(low), int(high)
        super().__init__(low - 0.5, high - 0.5, False)  # [low, high) after rounding
        self.log = False

    def from_internal(self, u: float) -> int:
        return int(min(max(round(u), self.ilow), self.ihigh - 1))

    def sample(self, rng: np.random.Generator) -> int:
        return int(rng.integers(self.ilow, self.ihigh))

    def __repr__(self) -> str:
        return f"randint({self.ilow}, {self.ihigh})"


class _Cat(Domain):
    kind = "cat"

    def __init__(self, values: Sequence[Any], is_grid: bool = False) -> None:
        if len(values) == 0:
            raise ValueError("choice needs at least one value")
        self.values, self.is_grid = list(values), is_grid

    def sample(self, rng: np.random.Generator) -> Any:
        return self.values[int(rng.integers(len(self.values)))]

    def __repr__(self) -> str:
        return f"{'grid' if self.is_grid else 'choice'}({self.values})"


def uniform(low: float, high: float) -> Domain:
    """Float uniformly distributed in ``[low, high]``."""
    return _Float(low, high, False)


def loguniform(low: float, high: float) -> Domain:
    """Float whose logarithm is uniform in ``[log low, log high]`` (learning rates, weight decay)."""
    return _Float(low, high, True)


def randint(low: int, high: int) -> Domain:
    """Integer in ``[low, high)``."""
    return _Int(low, high)


def choice(values: Sequence[Any]) -> Domain:
    """One of ``values`` (categorical)."""
    return _Cat(values)


def grid(values: Sequence[Any]) -> Domain:
    """Like :func:`choice`; the grid sampler tries every value."""
    return _Cat(values, is_grid=True)


def _same(a: Any, b: Any) -> bool:
    """Whether two choices are equal; ``True`` and ``1`` are not, and arrays compare as a whole."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return np.array_equal(a, b)


def _domains(space: dict) -> dict[str, Domain]:
    out = {}
    for k, v in space.items():
        if isinstance(v, dict) and any(isinstance(d, (Domain, dict)) for d in v.values()):
            raise ValueError(f"the space must be flat, but {k!r} is a dict of ranges: name its entries "
                             f"{', '.join(repr(f'{k}.{n}') for n in v)} instead")
        if isinstance(v, Domain):
            out[k] = v
        elif isinstance(v, (list, tuple)):
            out[k] = _Cat(v)
        else:  # constants are passed through unchanged
            out[k] = _Cat([v])
    return out


# --------------------------------------------------------------------------- #
# trials
# --------------------------------------------------------------------------- #
class TrialPruned(Exception):
    """Raised by :meth:`Trial.report` when the scheduler stops the trial."""


class Trial:
    """One evaluation of the objective: ``trial.params``, ``trial.report(value, step)``."""

    def __init__(self, number: int, params: dict, study: "Study", seed: Optional[int]) -> None:
        self.number, self.params, self.seed = number, dict(params), seed
        self._study = study
        self.state = "RUNNING"
        self.value: Optional[float] = None
        self.intermediate: dict[int, float] = {}
        self.error: Optional[str] = None
        self.duration = 0.0
        self.run: Any = None  # tracking run, if a tracker is used
        self.metrics: dict[str, float] = {}  # every number the objective returned (dict results)

    def report(self, value: float, step: int) -> None:
        """Record an intermediate value; raises :class:`TrialPruned` if the scheduler stops the trial."""
        value = float(value)
        with self._study._lock:
            self.intermediate[int(step)] = value
            if self.run is not None:
                self.run.log_metric(self._study.metric, value, step=int(step))
            prune = not math.isfinite(value) or self.should_prune(step)
        if prune:
            raise TrialPruned(f"trial {self.number} pruned at step {step} (value {value:.6g})")

    def should_prune(self, step: int) -> bool:
        sched = self._study.scheduler
        if not math.isfinite(self.intermediate.get(int(step), 0.0)):
            return True
        return bool(sched is not None and sched.should_prune(self._study, self, int(step)))

    @property
    def last_step(self) -> Optional[int]:
        return max(self.intermediate) if self.intermediate else None

    def __repr__(self) -> str:
        v = "" if self.value is None else f", value={self.value:.6g}"
        return f"Trial(#{self.number}, {self.state}{v}, params={self.params})"


# --------------------------------------------------------------------------- #
# schedulers
# --------------------------------------------------------------------------- #
class ASHA:
    """Asynchronous successive halving: prune trials not in the top ``1/eta`` at each rung.

    Rungs are at steps ``min_steps * reduction_factor ** k`` (``k = 0, 1, ...``), up to
    ``max_steps`` if given.
    """

    def __init__(self, min_steps: int = 1, reduction_factor: int = 3, max_steps: Optional[int] = None) -> None:
        if min_steps < 1 or reduction_factor < 2:
            raise ValueError("need min_steps >= 1 and reduction_factor >= 2")
        self.min_steps, self.eta, self.max_steps = int(min_steps), int(reduction_factor), max_steps
        self.rungs: dict[int, list[float]] = {}
        self._study: Any = None

    def _is_rung(self, step: int) -> bool:
        if self.max_steps is not None and step >= self.max_steps:
            return False
        r = self.min_steps
        while r <= step:
            if r == step:
                return True
            r *= self.eta
        return False

    def should_prune(self, study: "Study", trial: Trial, step: int) -> bool:
        # steps are 0-based epochs in most loops: rung "min_steps" means after min_steps reports
        n_reports = len(trial.intermediate)
        if not self._is_rung(n_reports):
            return False
        if self._study is not study:  # results of an earlier search say nothing about this one
            self._study, self.rungs = study, {}
        value = trial.intermediate[step]
        vals = self.rungs.setdefault(n_reports, [])
        vals.append(value)
        if len(vals) < self.eta:  # too few results at this rung to judge
            return False
        keep = len(vals) // self.eta
        ordered = sorted(vals, reverse=study.mode == "max")
        return not study._better_or_equal(value, ordered[keep - 1])


class MedianStopping:
    """Prune a trial whose value at a step is worse than the median of other trials at that step."""

    def __init__(self, warmup_steps: int = 0, min_trials: int = 3) -> None:
        self.warmup_steps, self.min_trials = int(warmup_steps), int(min_trials)

    def should_prune(self, study: "Study", trial: Trial, step: int) -> bool:
        if len(trial.intermediate) <= self.warmup_steps:
            return False
        others = [t.intermediate[step] for t in study.trials if t is not trial and step in t.intermediate]
        others = [v for v in others if math.isfinite(v)]  # one diverged trial would make the median NaN
        if len(others) < self.min_trials:
            return False
        return not study._better_or_equal(trial.intermediate[step], float(np.median(others)))


# --------------------------------------------------------------------------- #
# samplers
# --------------------------------------------------------------------------- #
class RandomSampler:
    def suggest(self, study: "Study", rng: np.random.Generator) -> dict:
        return {k: d.sample(rng) for k, d in study.domains.items()}


class GridSampler:
    """Every combination of the categorical (``choice`` / ``grid`` / list) parameters, in order."""

    def __init__(self, domains: dict[str, Domain]) -> None:
        bad = [k for k, d in domains.items() if not isinstance(d, _Cat)]
        if bad:
            raise ValueError(f"grid search needs categorical values (tune.grid / tune.choice / lists); got {bad}")
        keys = list(domains)
        self.combos = [dict(zip(keys, vals)) for vals in itertools.product(*(domains[k].values for k in keys))]

    def suggest(self, study: "Study", rng: np.random.Generator) -> Optional[dict]:
        i = len(study.trials)
        return self.combos[i] if i < len(self.combos) else None


class TPESampler:
    """Tree-structured Parzen Estimator with independent per-parameter densities.

    Args:
        n_startup: random trials before modelling.
        gamma: fraction of completed trials treated as "good".
        n_candidates: samples drawn from ``l(x)`` per parameter; the best ``l/g`` wins.
    """

    def __init__(self, n_startup: int = 10, gamma: float = 0.25, n_candidates: int = 24) -> None:
        self.n_startup, self.gamma, self.n_candidates = int(n_startup), float(gamma), int(n_candidates)

    def suggest(self, study: "Study", rng: np.random.Generator) -> dict:
        done = [t for t in study.trials if t.state == "COMPLETE"]
        if len(done) < self.n_startup:
            return RandomSampler().suggest(study, rng)
        done.sort(key=lambda t: t.value if study.mode == "min" else -t.value)
        n_good = max(1, int(math.ceil(self.gamma * len(done))))
        good, bad = done[:n_good], done[n_good:] or done[-1:]
        out = {}
        for name, dom in study.domains.items():
            gv = [t.params[name] for t in good if name in t.params]
            bv = [t.params[name] for t in bad if name in t.params]
            out[name] = self._cat(dom, gv, bv, rng) if isinstance(dom, _Cat) else self._num(dom, gv, bv, rng)
        return out

    def _cat(self, dom: _Cat, good: list, bad: list, rng: np.random.Generator) -> Any:
        m = len(dom.values)

        def counts(vals: list) -> np.ndarray:
            c = np.ones(m)  # +1: uniform Dirichlet prior
            for v in vals:
                for i, cand in enumerate(dom.values):
                    if _same(cand, v):
                        c[i] += 1
            return c

        # Thompson sampling of the density ratio l/g: draw both categorical densities from their
        # Dirichlet posteriors and take the best ratio. A deterministic argmax of the point
        # estimates locks onto whichever value the first good trials happened to use (the other
        # values are then never tried, so their counts never change); sampling keeps rarely
        # tried values in play until the evidence against them is strong.
        lp, gp = rng.dirichlet(counts(good)), rng.dirichlet(counts(bad))
        return dom.values[int(np.argmax(np.log(lp) - np.log(gp)))]

    def _num(self, dom: _Float, good: list, bad: list, rng: np.random.Generator) -> Any:
        lo, hi = dom.bounds
        width = hi - lo

        def mixture(vals: list) -> tuple[np.ndarray, np.ndarray]:
            # one Gaussian per observation, bandwidth = distance to the farther neighbour (clipped),
            # plus a broad prior component centred on the range
            obs = np.array([dom.to_internal(float(v)) for v in vals])
            mus = np.append(obs, (lo + hi) / 2)
            order = np.argsort(mus)
            srt = np.concatenate([[lo], mus[order], [hi]])
            gaps = np.maximum(srt[1:-1] - srt[:-2], srt[2:] - srt[1:-1])
            sig = np.empty_like(mus)
            sig[order] = gaps
            sig[-1] = width
            return mus, np.clip(sig, width / min(100.0, len(mus) + 1.0), width)

        def logpdf(u: np.ndarray, mus: np.ndarray, sig: np.ndarray) -> np.ndarray:
            z = (u[:, None] - mus[None]) / sig[None]
            comp = -0.5 * z * z - np.log(sig[None]) - 0.5 * math.log(2 * math.pi)
            mx = comp.max(axis=1, keepdims=True)
            return (mx + np.log(np.exp(comp - mx).mean(axis=1, keepdims=True)))[:, 0]

        lm, ls = mixture(good)
        gm, gs = mixture(bad)
        comp = rng.integers(len(lm), size=self.n_candidates)
        cands = np.clip(rng.normal(lm[comp], ls[comp]), lo, hi)
        score = logpdf(cands, lm, ls) - logpdf(cands, gm, gs)
        return dom.from_internal(float(cands[int(np.argmax(score))]))


class EvolutionSampler:
    """Regularized evolution (Real et al. 2019, "aging evolution"), the strategy behind AmoebaNet.

    After ``population`` random trials, each new trial copies the best of ``sample_size`` random
    members of the most recent ``population`` completed trials (older ones "age out") and
    mutates one parameter: a new categorical value, or a Gaussian step (10 % of the range, in
    log space for log domains) for numbers. Robust for architecture search, where parameters
    interact strongly.
    """

    def __init__(self, population: int = 20, sample_size: int = 5, mutation_scale: float = 0.1) -> None:
        if population < 1 or sample_size < 1:
            raise ValueError("need population >= 1 and sample_size >= 1")
        self.population, self.sample_size, self.scale = int(population), int(sample_size), float(mutation_scale)

    def suggest(self, study: "Study", rng: np.random.Generator) -> dict:
        done = [t for t in study.trials if t.state == "COMPLETE"]
        if len(done) < self.population:
            return RandomSampler().suggest(study, rng)
        alive = done[-self.population:]
        picks = [alive[int(i)] for i in rng.choice(len(alive), size=min(self.sample_size, len(alive)), replace=False)]
        parent = (min if study.mode == "min" else max)(picks, key=lambda t: t.value)
        child = dict(parent.params)
        mutable = [k for k, d in study.domains.items() if not (isinstance(d, _Cat) and len(d.values) < 2)]
        if not mutable:
            return child
        name = mutable[int(rng.integers(len(mutable)))]
        dom = study.domains[name]
        if isinstance(dom, _Cat):
            others = [v for v in dom.values if not _same(v, child[name])]
            if others:
                child[name] = others[int(rng.integers(len(others)))]
        else:
            lo, hi = dom.bounds
            u = dom.to_internal(float(child[name])) + rng.normal(0.0, self.scale * (hi - lo))
            child[name] = dom.from_internal(float(np.clip(u, lo, hi)))
            if isinstance(dom, _Int) and child[name] == parent.params[name]:  # make integer mutations move
                step = 1 if rng.random() < 0.5 else -1
                child[name] = int(np.clip(child[name] + step, dom.ilow, dom.ihigh - 1))
        return child


# --------------------------------------------------------------------------- #
# study
# --------------------------------------------------------------------------- #
class Study:
    """The results of a search: ``trials``, ``best_trial``, ``best_params``, ``best_value``."""

    def __init__(self, domains: dict[str, Domain], mode: str, metric: str, scheduler: Any) -> None:
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.domains, self.mode, self.metric, self.scheduler = domains, mode, metric, scheduler
        self.trials: list[Trial] = []
        self._lock = threading.RLock()

    def _better_or_equal(self, a: float, b: float) -> bool:
        return a <= b if self.mode == "min" else a >= b

    @property
    def completed(self) -> list[Trial]:
        return [t for t in self.trials if t.state == "COMPLETE"]

    @property
    def pruned(self) -> list[Trial]:
        return [t for t in self.trials if t.state == "PRUNED"]

    @property
    def failed(self) -> list[Trial]:
        return [t for t in self.trials if t.state == "FAILED"]

    @property
    def best_trial(self) -> Trial:
        done = self.completed
        if not done:
            raise ValueError("no completed trials")
        return (min if self.mode == "min" else max)(done, key=lambda t: t.value)

    @property
    def best_params(self) -> dict:
        return dict(self.best_trial.params)

    @property
    def best_value(self) -> float:
        return float(self.best_trial.value)

    def summary(self, top: int = 10) -> str:
        done = sorted(self.completed, key=lambda t: t.value if self.mode == "min" else -t.value)[:top]
        keys = list(self.domains)
        lines = [f"{len(self.trials)} trials: {len(self.completed)} complete, {len(self.pruned)} pruned, "
                 f"{len(self.failed)} failed  ({self.metric}, {self.mode})"]
        lines.append("  #   " + f"{self.metric:>12}  " + "  ".join(f"{k:>12}" for k in keys))
        for t in done:
            vals = "  ".join(f"{_fmt(t.params.get(k)):>12}" for k in keys)
            lines.append(f"  {t.number:<3} {t.value:>12.6g}  {vals}")
        return "\n".join(lines)

    def to_rows(self) -> list[dict]:
        return [{"number": t.number, "state": t.state, self.metric: t.value, "steps": len(t.intermediate),
                 "duration_s": round(t.duration, 4), **{f"param_{k}": v for k, v in t.params.items()},
                 **{f"metric_{k}": v for k, v in t.metrics.items() if k != self.metric}}
                for t in self.trials]

    def pareto_front(self, objectives: dict[str, str]) -> list[Trial]:
        """Completed trials not dominated on ``objectives`` (``{metric: "min" | "max"}``), e.g.
        ``{"accuracy": "max", "latency_ms": "min"}``; metrics come from dict results. Trials where one of
        them is NaN are left out."""
        wrong = {k: d for k, d in objectives.items() if d not in ("min", "max")}
        if wrong:
            raise ValueError(f"directions must be 'min' or 'max', got {wrong}")
        sign = {k: (1.0 if d == "min" else -1.0) for k, d in objectives.items()}

        def vec(t: Trial) -> np.ndarray:
            vals = {**t.metrics, self.metric: t.value}
            return np.array([sign[k] * float(vals[k]) for k in objectives])

        done = [t for t in self.completed if all(k in {**t.metrics, self.metric: 0} for k in objectives)]
        done = [t for t in done if not np.isnan(vec(t)).any()]
        vs = [vec(t) for t in done]
        front = []
        for i, t in enumerate(done):
            if not any(np.all(vs[j] <= vs[i]) and np.any(vs[j] < vs[i]) for j in range(len(done)) if j != i):
                front.append(t)
        return front

    def to_csv(self, path: str) -> str:
        rows = self.to_rows()
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        return path

    def __repr__(self) -> str:
        best = f", best={self.best_value:.6g}" if self.completed else ""
        return f"<Study {len(self.trials)} trials, mode={self.mode}{best}>"


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float, np.number)) or (hasattr(v, "item") and math.prod(getattr(v, "shape", (0,))) == 1)


def _fmt(v: Any) -> str:
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def run(objective: Callable[[Trial], Union[float, dict]], space: dict, num_samples: int = 20, *,
        mode: str = "min", metric: str = "objective", sampler: Union[str, Any] = "tpe", scheduler: Any = None,
        seed: Optional[int] = None, tracker: Any = None, experiment: str = "tune", timeout: Optional[float] = None,
        verbose: int = 1, n_jobs: int = 1) -> Study:
    """Search ``space`` for the parameters that minimise (``mode="min"``) or maximise ``objective``.

    Args:
        objective: ``f(trial) -> float`` (or a dict containing ``metric``). Use ``trial.params``
            and call ``trial.report(value, step)`` during training to allow early stopping.
        space: ``{name: tune.uniform / loguniform / randint / choice / grid | list | constant}``.
        num_samples: number of trials (the grid sampler stops when the grid is exhausted).
        sampler: ``"tpe"``, ``"random"``, ``"evolution"``, ``"grid"`` or a sampler object.
        scheduler: :class:`ASHA`, :class:`MedianStopping` or ``None``.
        seed: seeds the sampler and, per trial, ``ax.manual_seed(seed + trial.number)``.
        tracker: an :class:`axyvora.tracking.Tracker`; each trial becomes a run of ``experiment``.
        timeout: stop starting new trials after this many seconds.
        n_jobs: trials run concurrently in this many threads. NumPy releases the GIL inside
            BLAS and most array kernels, so CPU-heavy objectives overlap; Python-heavy ones do not.
            With ``n_jobs > 1`` the sampler is still seeded but ``ax.manual_seed`` is not set per
            trial (the global generator is shared between threads): seed inside the objective
            (e.g. ``ax.random.key(trial.seed)``) for reproducible trials. Samplers see completed
            trials only, so up to ``n_jobs - 1`` suggestions are made without the newest results.
    """
    n_jobs = max(1, int(n_jobs))
    if int(num_samples) < 1:
        raise ValueError(f"num_samples must be at least 1, got {num_samples}")
    domains = _domains(space)
    study = Study(domains, mode, metric, scheduler)
    if isinstance(sampler, str):
        samplers = {"tpe": TPESampler, "random": RandomSampler, "evolution": EvolutionSampler}
        if sampler == "grid":
            sampler = GridSampler(domains)
        elif sampler in samplers:
            sampler = samplers[sampler]()
        else:
            raise ValueError("sampler must be 'tpe', 'random', 'evolution', 'grid' or a sampler object")
    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()
    counter = itertools.count()
    stop = threading.Event()  # Ctrl-C, or a tracker that fails: start no more trials

    def next_trial() -> Optional[Trial]:
        with study._lock:
            number = next(counter)
            late = timeout is not None and time.perf_counter() - t_start > timeout
            if stop.is_set() or number >= int(num_samples) or late:
                return None
            params = sampler.suggest(study, rng)
            if params is None:  # grid exhausted
                return None
            trial = Trial(number, params, study, None if seed is None else int(seed) + number)
            study.trials.append(trial)
            return trial

    def execute(trial: Trial) -> None:
        number = trial.number
        if trial.seed is not None and n_jobs == 1:  # the global RNG is shared: only seeded for serial runs
            from .random import manual_seed

            manual_seed(trial.seed)
        if tracker is not None:
            trial.run = tracker.start_run(experiment, name=f"trial-{number}", params=trial.params)
        t0 = time.perf_counter()
        try:
            result = objective(trial)
            if isinstance(result, dict):
                trial.metrics = {str(k): float(v) for k, v in result.items() if _is_number(v)}
                result = result[metric]
            trial.value = float(result)
            trial.state = "COMPLETE" if math.isfinite(trial.value) else "FAILED"
            if trial.state == "FAILED":
                trial.error = f"objective returned {trial.value}"
        except TrialPruned:
            trial.state = "PRUNED"
            if trial.intermediate:
                trial.value = trial.intermediate[max(trial.intermediate)]
        except KeyboardInterrupt:
            trial.state = "FAILED"
            trial.error = "interrupted"
            raise
        except Exception:  # noqa: BLE001 - recorded on the trial, reported in the summary
            trial.state = "FAILED"
            trial.error = traceback.format_exc()
            log.warning("trial %d failed:\n%s", number, trial.error)
        finally:
            trial.duration = time.perf_counter() - t0
            if trial.run is not None:
                if trial.value is not None:
                    trial.run.log_metric(f"final_{metric}", trial.value)
                trial.run.set_tags(state=trial.state)
                trial.run.end("FINISHED" if trial.state == "COMPLETE" else trial.state)
        if verbose:
            with study._lock:
                v = "" if trial.value is None else f"{metric}={trial.value:.6g}"
                best = f"  best={study.best_value:.6g}" if study.completed else ""
                print(f"[tune] trial {number:>3} {trial.state:<8} {v:<24} {_short(trial.params)}{best}")

    if n_jobs == 1:
        while (trial := next_trial()) is not None:
            execute(trial)
    else:
        from concurrent.futures import ThreadPoolExecutor

        def worker() -> None:
            while (trial := next_trial()) is not None:
                execute(trial)

        with ThreadPoolExecutor(max_workers=n_jobs) as pool:
            try:
                for f in [pool.submit(worker) for _ in range(n_jobs)]:
                    f.result()
            except BaseException:
                stop.set()
                raise
        study.trials.sort(key=lambda t: t.number)
    if not study.completed:
        first = study.failed[0].error if study.failed else "all trials were pruned"
        raise RuntimeError(f"no trial completed. First failure:\n{first}")
    return study


def _short(params: dict) -> str:
    return " ".join(f"{k}={_fmt(v)}" for k, v in params.items())
