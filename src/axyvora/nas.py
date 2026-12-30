"""Neural architecture search: constrained multi-objective search and one-shot weight-sharing supernets.

**Standalone search** — every candidate is built and trained::

    space = {"depth": tune.randint(1, 5), "width": tune.choice([32, 64, 128, 256]), "act": ["relu", "gelu"]}
    res = nas.search(build, space, train_and_eval, num_samples=40, strategy="evolution",
                     example_input=x[:1], max_params=50_000, max_latency_ms=2.0)
    res.best_params, res.pareto(("accuracy", "max"), ("latency_ms", "min"))

``train_and_eval(model, trial) -> accuracy`` (higher is better; or a dict with ``"accuracy"``).
The search measures each model's parameter count and latency; candidates breaking a
constraint are rejected before training (state ``PRUNED``, the reason in ``trial.error``).

**One-shot search** (Once-for-All, Cai et al. 2020; SPOS, Guo et al. 2020) — train a single
:class:`ElasticMLP` supernet whose sub-networks share weights, then search sub-networks without
training them::

    sup = nas.ElasticMLP(in_features=64, out_features=10, max_width=256, max_depth=4)
    nas.train_supernet(sup, (x, y), epochs=20)              # sandwich rule: largest, smallest, random
    best = nas.search_subnets(sup, evaluate, num_samples=200, max_params=20_000)
    model = sup.extract(best.config)                        # a standalone nn.Sequential with inherited weights

Sub-network weights are the first ``width`` rows/columns of the shared layers, so the extracted
model is exact (tested) and can be fine-tuned briefly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

from . import tune
from ._state import no_grad
from ._tensor import Parameter, Tensor, _make
from .nn import functional as F
from .nn.modules.layers import Linear
from .nn.modules.module import Module, Sequential

__all__ = ["search", "NASResult", "ElasticMLP", "train_supernet", "search_subnets", "count_parameters",
           "measure_latency"]


def count_parameters(model: Module) -> int:
    return int(sum(p.data.size for p in model.parameters()))


def measure_latency(model: Module, example_input: Any, repeat: int = 20) -> float:
    """Median forward latency in milliseconds (eval mode, no grad)."""
    from .hardware import measure

    x = example_input if isinstance(example_input, Tensor) else _make(np.asarray(example_input))
    modes = [(m, m.training) for m in model.modules()]  # each its own: a frozen BatchNorm stays in eval mode
    model.eval()
    try:
        with no_grad():
            t = measure(lambda: model(x), warmup=2, repeat=repeat)
    finally:
        for m, training in modes:
            m.training = training
    return t * 1000


@dataclass
class NASResult:
    study: Any

    @property
    def best_params(self) -> dict:
        return self.study.best_params

    @property
    def best_value(self) -> float:
        return self.study.best_value

    def pareto(self, *objectives: tuple[str, str]) -> list:
        """Non-dominated trials, e.g. ``pareto(("accuracy", "max"), ("latency_ms", "min"))``."""
        return self.study.pareto_front(dict(objectives))

    def summary(self) -> str:
        return self.study.summary()


def search(build: Callable[[dict], Module], space: dict, train_and_eval: Callable[[Module, Any], Any],
           num_samples: int = 30, strategy: str = "evolution", example_input: Any = None,
           max_params: Optional[int] = None, max_latency_ms: Optional[float] = None, seed: Optional[int] = 0,
           verbose: int = 0, **tune_kwargs: Any) -> NASResult:
    """Search architectures (see module docstring). ``strategy``: evolution, tpe, random or grid."""

    def objective(trial: Any) -> dict:
        model = build(dict(trial.params))
        n = count_parameters(model)
        if max_params is not None and n > max_params:
            trial.error = f"rejected before training: {n} parameters > max_params {max_params}"
            raise tune.TrialPruned(trial.error)
        lat = measure_latency(model, example_input) if example_input is not None else float("nan")
        if max_latency_ms is not None and lat > max_latency_ms:
            trial.error = f"rejected before training: latency {lat:.3f} ms > max_latency_ms {max_latency_ms}"
            raise tune.TrialPruned(trial.error)
        res = train_and_eval(model, trial)
        out = dict(res) if isinstance(res, dict) else {"accuracy": float(res)}
        out.update(params=n, latency_ms=lat)
        return out

    sampler = tune.EvolutionSampler(population=max(4, min(20, num_samples // 3))) if strategy == "evolution" \
        else strategy
    study = tune.run(objective, space, num_samples=num_samples, mode="max", metric="accuracy", sampler=sampler,
                     seed=seed, verbose=verbose, **tune_kwargs)
    return NASResult(study)


# --------------------------------------------------------------------------- #
# one-shot supernet
# --------------------------------------------------------------------------- #
class _ElasticLinear(Module):
    """A Linear layer whose active input/output sizes are the first ``in_w`` / ``out_w`` features."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        base = Linear(in_features, out_features)
        self.weight, self.bias = base.weight, base.bias
        self.in_features, self.out_features = in_features, out_features

    def forward(self, x: Tensor, out_w: int) -> Tensor:
        in_w = x.shape[-1]
        return F.linear(x, self.weight[:out_w, :in_w], self.bias[:out_w])


class ElasticMLP(Module):
    """An MLP supernet with elastic depth (1..``max_depth`` hidden layers) and per-layer width.

    A sub-network ``config`` is ``{"depth": d, "widths": [w1, ..., wd]}`` with widths from
    ``width_choices`` (default: quarters of ``max_width``).
    """

    def __init__(self, in_features: int, out_features: int, max_width: int = 256, max_depth: int = 4,
                 width_choices: Optional[Sequence[int]] = None, activation: str = "relu") -> None:
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.max_width, self.max_depth = int(max_width), int(max_depth)
        self.width_choices = sorted(set(width_choices or [max(1, max_width * k // 4) for k in (1, 2, 3, 4)]))
        if max(self.width_choices) > self.max_width:
            raise ValueError("width choices cannot exceed max_width")
        self.act = {"relu": F.relu, "gelu": F.gelu, "silu": F.silu, "tanh": lambda t: t.tanh()}[activation]
        self.activation = activation
        self.hidden = [_ElasticLinear(in_features if i == 0 else max_width, max_width) for i in range(max_depth)]
        for i, layer in enumerate(self.hidden):
            setattr(self, f"layer{i}", layer)
        self.head = _ElasticLinear(max_width, out_features)
        self.config = self.largest()

    def largest(self) -> dict:
        return {"depth": self.max_depth, "widths": [max(self.width_choices)] * self.max_depth}

    def smallest(self) -> dict:
        return {"depth": 1, "widths": [min(self.width_choices)]}

    def sample(self, rng: np.random.Generator) -> dict:
        d = int(rng.integers(1, self.max_depth + 1))
        return {"depth": d, "widths": [int(rng.choice(self.width_choices)) for _ in range(d)]}

    def _check(self, config: dict) -> dict:
        d, widths = config["depth"], config["widths"]
        if not (1 <= d <= self.max_depth and len(widths) >= d and all(1 <= w <= self.max_width for w in widths[:d])):
            raise ValueError(f"no such sub-network: {config}; depth goes from 1 to {self.max_depth}, with one width "
                             f"from 1 to {self.max_width} per layer")
        return config

    def forward(self, x: Tensor, config: Optional[dict] = None) -> Tensor:
        cfg = self._check(config or self.config)
        h = x
        for layer, w in zip(self.hidden[:cfg["depth"]], cfg["widths"]):
            h = self.act(layer(h, w))
        return self.head(h, self.out_features)

    def subnet_parameters(self, config: dict) -> int:
        self._check(config)
        n, prev = 0, self.in_features
        for w in config["widths"][:config["depth"]]:
            n += prev * w + w
            prev = w
        return n + prev * self.out_features + self.out_features

    @no_grad()
    def extract(self, config: dict) -> Sequential:
        """A standalone ``nn.Sequential`` computing exactly this sub-network."""
        from .nn.modules.layers import GELU, ReLU, SiLU, Tanh

        self._check(config)
        act = {"relu": ReLU, "gelu": GELU, "silu": SiLU, "tanh": Tanh}[self.activation]
        mods: list[Module] = []
        prev = self.in_features
        for layer, w in zip(self.hidden[:config["depth"]], config["widths"]):
            lin = Linear(prev, w)
            lin.weight = Parameter(layer.weight.data[:w, :prev].copy())
            lin.bias = Parameter(layer.bias.data[:w].copy())
            mods += [lin, act()]
            prev = w
        head = Linear(prev, self.out_features)
        head.weight = Parameter(self.head.weight.data[:, :prev].copy())
        head.bias = Parameter(self.head.bias.data.copy())
        return Sequential(*mods, head)


def train_supernet(supernet: ElasticMLP, data: Any, epochs: int = 10, lr: float = 2e-3, batch_size: int = 64,
                   n_random: int = 2, loss_fn: Optional[Callable] = None, seed: int = 0) -> list[float]:
    """Train with the sandwich rule: each batch updates the largest, the smallest and ``n_random`` sampled
    sub-networks (gradients accumulated), so every sub-network gets well-trained shared weights."""
    from .data import DataLoader, TensorDataset
    from .optim import AdamW

    loss_fn = loss_fn or F.cross_entropy
    rng = np.random.default_rng(seed)
    loader = DataLoader(TensorDataset(*data), batch_size=batch_size, shuffle=True) if isinstance(data, tuple) else data
    opt = AdamW(supernet.parameters(), lr=lr)
    history = []
    supernet.train()
    for _ in range(epochs):
        total, n = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            cfgs = [supernet.largest(), supernet.smallest()] + [supernet.sample(rng) for _ in range(n_random)]
            for cfg in cfgs:
                loss = loss_fn(supernet(xb, cfg), yb) / len(cfgs)
                loss.backward()
                total += float(loss.item())
            n += 1
            opt.step()
        history.append(total / max(n, 1))
    return history


@dataclass
class SubnetResult:
    config: dict
    score: float
    params: int
    table: list


def search_subnets(supernet: ElasticMLP, evaluate: Callable[[Callable], float], num_samples: int = 100,
                   max_params: Optional[int] = None, population: int = 16, sample_size: int = 4,
                   seed: int = 0) -> SubnetResult:
    """Regularized evolution over sub-network configs, scored by ``evaluate(forward_fn) -> score``.

    ``forward_fn(x)`` runs the candidate sub-network with the shared weights (no training).
    Configs above ``max_params`` are skipped; a config that scores NaN is never the best.
    """
    rng = np.random.default_rng(seed)
    supernet.eval()
    table: list[tuple[dict, float, int]] = []

    def score(cfg: dict) -> Optional[float]:
        n = supernet.subnet_parameters(cfg)
        if max_params is not None and n > max_params:
            return None
        with no_grad():
            s = float(evaluate(lambda x, cfg=cfg: supernet(x if isinstance(x, Tensor) else _make(np.asarray(x)),
                                                           cfg)))
        table.append((cfg, s, n))
        return -np.inf if np.isnan(s) else s

    def mutate(cfg: dict) -> dict:
        c = {"depth": cfg["depth"], "widths": list(cfg["widths"])}
        if rng.random() < 0.3:
            c["depth"] = int(np.clip(c["depth"] + rng.choice([-1, 1]), 1, supernet.max_depth))
            while len(c["widths"]) < c["depth"]:
                c["widths"].append(int(rng.choice(supernet.width_choices)))
            c["widths"] = c["widths"][:c["depth"]]
        else:
            i = int(rng.integers(c["depth"]))
            c["widths"][i] = int(rng.choice(supernet.width_choices))
        return c

    alive: list[tuple[dict, float]] = []
    tries = 0
    while len(table) < num_samples and tries < num_samples * 20:
        tries += 1
        if len(alive) < population:
            cfg = supernet.sample(rng)
        else:
            picks = [alive[int(i)] for i in rng.choice(len(alive), size=min(sample_size, len(alive)), replace=False)]
            cfg = mutate(max(picks, key=lambda r: r[1])[0])
        s = score(cfg)
        if s is None:
            continue
        alive.append((cfg, s))
        alive = alive[-population:]
    if not table:
        raise RuntimeError("no sub-network satisfied the constraints")
    scored = [r for r in table if not np.isnan(r[1])]
    if not scored:
        raise RuntimeError("every sub-network scored NaN")
    best = max(scored, key=lambda r: r[1])
    return SubnetResult(best[0], best[1], best[2], table)

