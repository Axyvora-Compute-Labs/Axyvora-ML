"""Federated learning and split learning (simulation with real message passing semantics).

**Federated averaging** (McMahan et al. 2017) — clients train locally, a server aggregates::

    fl = federated.FederatedServer(model_fn, aggregator="fedavg")          # or "fedprox", "median", "trimmed_mean"
    clients = [federated.Client(i, (x_i, y_i)) for i, (x_i, y_i) in enumerate(partitions)]
    history = fl.fit(clients, rounds=20, local_epochs=2, lr=0.05, fraction=0.5,
                     secure_aggregation=True, dp_clip=1.0, dp_noise=0.5)

* **FedProx** (Li et al. 2020) adds ``mu/2 * ||w - w_global||^2`` to local objectives for
  heterogeneous (non-IID) clients.
* **Robust aggregation** — coordinate-wise ``median`` or ``trimmed_mean`` (Yin et al. 2018) bound
  the influence of malicious or broken clients. ``trimmed_mean`` leaves out the ``int(trim_fraction * n)``
  largest and smallest values of ``n`` clients: at the default of 0.2, nobody with fewer than 5 clients.
* **Secure aggregation** (simplified Bonawitz et al. 2017): every pair of clients derives a shared
  random mask; one adds it, the other subtracts it. The server only ever sees masked updates,
  whose sum equals the true sum. Updates are sent as 64-bit fixed-point numbers and the masks are
  uniform over all 64-bit integers, so they cancel exactly and a single message is random: it says
  nothing about its client. This is a simulation: the masks
  come from the client ids and the round, which a real server knows too, so a deployment has to give
  every pair of clients a secret of its own (see :func:`pairwise_masks`). Dropout recovery is not
  implemented: all selected clients must report.
* **Differential privacy** (DP-FedAvg, McMahan et al. 2018): client updates are clipped to
  ``dp_clip`` (L2) and the aggregate gets Gaussian noise of std ``dp_noise * dp_clip * share``,
  where ``share`` is the weight of the largest client in the average (``1 / n`` for ``n`` clients of
  equal size), so ``dp_noise`` is the noise multiplier for any mix of sizes. Only for ``fedavg`` and
  ``fedprox``. Account for the privacy budget with :mod:`axyvora.privacy`.

Clients without data do not take part.

Updates travel as serialised arrays (``bytes_sent`` is recorded per round), so communication
cost is measured, not estimated.

**Split learning** (Gupta & Raskar 2018) — the client runs the first layers and sends only the
cut-layer activations; the server finishes the forward pass, computes the loss and returns the
gradient of the activations::

    client = federated.SplitClient(bottom_model, opt_c)
    server = federated.SplitServer(top_model, opt_s, loss_fn)
    for x, y in loader:
        act = client.forward(x)                 # message 1: activations (bytes)
        grad, loss = server.step(act, y)        # message 2: activation gradients (bytes)
        client.backward(grad)

Gradients are identical to training the stacked model centrally (tested).
"""

from __future__ import annotations

import hashlib
import io
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

from ._state import no_grad
from ._tensor import Tensor, _make

__all__ = ["Client", "FederatedServer", "SplitClient", "SplitServer", "pack", "unpack", "pairwise_masks"]


def pack(arrays: dict[str, np.ndarray]) -> bytes:
    """Serialise named arrays (the wire format: ``.npz`` without pickle)."""
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def unpack(data: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _state(model: Any) -> dict[str, np.ndarray]:
    return {k: np.asarray(v.numpy() if isinstance(v, Tensor) else v) for k, v in model.state_dict().items()}


def pairwise_masks(client_ids: Sequence[int], shapes: dict[str, tuple], round_seed: int,
                   scale: Optional[float] = 1.0) -> dict[int, dict[str, np.ndarray]]:
    """Masks that cancel in the sum: client ``i`` adds ``m_ij`` for ``j > i`` and subtracts ``m_ji`` for ``j < i``.

    With ``scale=None`` they are uniform 64-bit integers (``uint64``, sums wrap around), which cancel exactly and hide
    their client completely: what :meth:`FederatedServer.fit` uses. Otherwise they are normal with that standard
    deviation, and cancel up to rounding.

    ``m_ij`` is derived from a seed both ``i`` and ``j`` can compute. Here it is a hash of the round and the
    two ids, which is enough to simulate the protocol but hides nothing from someone who knows them. In a
    deployment the pair derives it from a key that only the two share (Diffie-Hellman).
    """
    out = {c: {k: np.zeros(s, np.float64 if scale is not None else np.uint64) for k, s in shapes.items()}
           for c in client_ids}
    ids = sorted(client_ids)
    for a_i, a in enumerate(ids):
        for b in ids[a_i + 1:]:
            seed = int.from_bytes(hashlib.sha256(f"{round_seed}:{a}:{b}".encode()).digest()[:8], "little")
            rng = np.random.default_rng(seed)
            for k, s in shapes.items():
                m = rng.normal(0.0, scale, s) if scale is not None else \
                    np.asarray(rng.integers(0, 2 ** 64, s, dtype=np.uint64))
                out[a][k] += m
                out[b][k] -= m
    return out


#: secure aggregation sends multiples of 2**-44: finer than float32 weights, for averages up to 2**19
_FIXED_POINT = 2.0 ** 44


def _encode(update: np.ndarray, share: float, client_id: int) -> np.ndarray:
    """``update * share`` as a fixed-point number, in two's complement."""
    v = update.astype(np.float64) * share
    if not (np.abs(v) < 2.0 ** 18).all():  # also refuses NaN
        raise ValueError(f"client {client_id}'s update is not finite or too large for secure aggregation: training "
                         "diverged, or the features need scaling (dp_clip bounds the updates)")
    return np.asarray(np.rint(v * _FIXED_POINT)).astype(np.int64).view(np.uint64)


@dataclass
class Client:
    """A data holder. ``data`` is an ``(x, y)`` tuple of arrays; ``byzantine`` clients send garbage (for tests)."""

    client_id: int
    data: tuple
    byzantine: bool = False

    @property
    def num_samples(self) -> int:
        return len(self.data[0])

    def local_update(self, model: Any, global_state: dict, epochs: int, lr: float, batch_size: int,
                     loss_fn: Callable, mu: float, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Train from the global weights; return the weight *update* (local - global)."""
        from .optim import SGD

        model.load_state_dict({k: _make(v.copy()) for k, v in global_state.items()})
        model.train()
        params = dict(model.named_parameters())
        anchors = {k: _make(global_state[k]) for k in params} if mu > 0 else {}
        opt = SGD(model.parameters(), lr=lr)
        x, y = (np.asarray(a) for a in self.data)
        n = len(x)
        for _ in range(epochs):
            order = rng.permutation(n)
            for s in range(0, n, batch_size):
                i = order[s:s + batch_size]
                loss = loss_fn(model(_make(x[i])), _make(y[i]))
                if mu > 0:
                    loss = loss + sum(((p - anchors[k]) ** 2).sum() for k, p in params.items()) * (mu / 2)
                opt.zero_grad()
                loss.backward()
                opt.step()
        update = {k: v - global_state[k] for k, v in _state(model).items()}
        if self.byzantine:  # simulate a malicious / broken client
            update = {k: rng.normal(0, 100.0, v.shape).astype(v.dtype) for k, v in update.items()}
        return update


class FederatedServer:
    def __init__(self, model_fn: Callable[[], Any], aggregator: str = "fedavg", mu: float = 0.01,
                 trim_fraction: float = 0.2, loss_fn: Optional[Callable] = None, seed: int = 0) -> None:
        if aggregator not in ("fedavg", "fedprox", "median", "trimmed_mean"):
            raise ValueError("aggregator must be fedavg, fedprox, median or trimmed_mean")
        if not 0 <= trim_fraction < 1:
            raise ValueError(f"trim_fraction must be at least 0 and less than 1, got {trim_fraction}")
        from .nn import functional as F

        self.model = model_fn()
        self._worker = model_fn()  # reused for every local update
        self.aggregator, self.mu, self.trim = aggregator, (mu if aggregator == "fedprox" else 0.0), trim_fraction
        self.loss_fn = loss_fn or F.cross_entropy
        self.rng = np.random.default_rng(seed)
        self.history: list[dict] = []

    @property
    def global_state(self) -> dict[str, np.ndarray]:
        """A copy of the global weights (later rounds do not change it)."""
        return {k: v.copy() for k, v in _state(self.model).items()}

    def _aggregate(self, updates: list[dict], weights: np.ndarray) -> dict[str, np.ndarray]:
        keys = updates[0].keys()
        out = {}
        for k in keys:
            stack = np.stack([u[k] for u in updates])
            if self.aggregator in ("fedavg", "fedprox"):
                out[k] = np.tensordot(weights / weights.sum(), stack, axes=1)
            elif self.aggregator == "median":
                out[k] = np.median(stack, axis=0)
            else:
                t = int(self.trim * len(updates))
                srt = np.sort(stack, axis=0)
                out[k] = srt[t:len(updates) - t].mean(axis=0) if len(updates) > 2 * t else np.median(stack, axis=0)
        return out

    def fit(self, clients: Sequence[Client], rounds: int = 10, local_epochs: int = 1, lr: float = 0.05,
            batch_size: int = 32, fraction: float = 1.0, secure_aggregation: bool = False,
            dp_clip: Optional[float] = None, dp_noise: float = 0.0, eval_data: Optional[tuple] = None,
            eval_fn: Optional[Callable] = None) -> list[dict]:
        """Run ``rounds`` of federated training; returns per-round metrics (also in ``self.history``)."""
        if secure_aggregation and self.aggregator in ("median", "trimmed_mean"):
            raise ValueError("secure aggregation only reveals the sum: use fedavg / fedprox with it")
        if dp_noise > 0 and dp_clip is None:
            raise ValueError("dp_noise needs dp_clip: without a bound on the updates, noise gives no privacy")
        if dp_noise > 0 and self.aggregator in ("median", "trimmed_mean"):
            raise ValueError("dp_noise is calibrated for an average: use fedavg / fedprox with it")
        if secure_aggregation and len({c.client_id for c in clients}) != len(clients):
            raise ValueError("two clients have the same client_id: their masks would not cancel")
        clients = [c for c in clients if c.num_samples > 0]
        if not clients:
            raise ValueError("there are no clients with data")
        k = max(1, int(round(fraction * len(clients))))
        if self.aggregator == "trimmed_mean" and self.trim > 0 and int(self.trim * k) == 0:
            warnings.warn(f"trim_fraction={self.trim} of {k} clients leaves out none of them, so one corrupt client "
                          f"can spoil the average: use at least 1/{k} or aggregator='median'", stacklevel=2)
        for r in range(rounds):
            chosen = [clients[i] for i in sorted(self.rng.choice(len(clients), size=k, replace=False))]
            g = self.global_state
            down = len(pack(g)) * len(chosen)
            updates, sizes, up = [], [], 0
            total = sum(c.num_samples for c in chosen)
            masks = pairwise_masks([c.client_id for c in chosen], {kk: v.shape for kk, v in g.items()},
                                   round_seed=len(self.history), scale=None) if secure_aggregation else None
            for c in chosen:
                u = c.local_update(self._worker, g, local_epochs, lr, batch_size, self.loss_fn, self.mu, self.rng)
                if dp_clip is not None:  # clip the client's update to L2 norm dp_clip
                    norm = float(np.sqrt(sum(float((v.astype(np.float64) ** 2).sum()) for v in u.values())))
                    u = {kk: v * min(1.0, dp_clip / max(norm, 1e-12)) for kk, v in u.items()}
                if masks is not None:  # FedAvg weights are applied before masking so masks still cancel
                    share = c.num_samples / total
                    u = {kk: np.add(_encode(v, share, c.client_id), masks[c.client_id][kk]) for kk, v in u.items()}
                msg = pack({kk: np.asarray(v) for kk, v in u.items()})
                up += len(msg)
                updates.append(unpack(msg))
                sizes.append(c.num_samples)
            weights = np.asarray(sizes, dtype=np.float64)
            if masks is not None:
                agg = {kk: np.add.reduce([u[kk] for u in updates], axis=0).astype(np.int64) / _FIXED_POINT
                       for kk in updates[0]}
            else:
                agg = self._aggregate(updates, weights)
            if dp_clip is not None and dp_noise > 0:
                std = dp_noise * dp_clip * weights.max() / weights.sum()
                agg = {kk: v + self.rng.normal(0, std, v.shape) for kk, v in agg.items()}
            new = {kk: (np.rint(g[kk] + agg[kk]) if g[kk].dtype.kind in "iu" else g[kk] + agg[kk]).astype(g[kk].dtype)
                   for kk in g}
            self.model.load_state_dict({kk: _make(v) for kk, v in new.items()})
            row = {"round": r, "clients": [c.client_id for c in chosen], "bytes_up": up, "bytes_down": down}
            if eval_data is not None:
                row.update((eval_fn or _accuracy)(self.model, eval_data))
            self.history.append(row)
        return self.history


def _accuracy(model: Any, data: tuple) -> dict:
    x, y = data
    model.eval()
    with no_grad():
        acc = float((model(_make(x)).numpy().argmax(1) == np.asarray(y)).mean())
    model.train()
    return {"accuracy": acc}


class SplitClient:
    """The data owner's half of a split model: computes and sends cut-layer activations."""

    def __init__(self, model: Any, optimizer: Any) -> None:
        self.model, self.optimizer = model, optimizer
        self._act: Optional[Tensor] = None
        self.bytes_sent = self.bytes_received = 0

    def forward(self, x: Any) -> bytes:
        self.optimizer.zero_grad()
        self._act = self.model(x if isinstance(x, Tensor) else _make(np.asarray(x)))
        msg = pack({"activations": self._act.numpy()})
        self.bytes_sent += len(msg)
        return msg

    def backward(self, grad_msg: bytes) -> None:
        self.bytes_received += len(grad_msg)
        g = unpack(grad_msg)["grad"]
        self._act.backward(_make(g.astype(self._act.dtype)))
        self.optimizer.step()
        self._act = None


class SplitServer:
    """The server's half: finishes the forward pass, computes the loss, returns the activation gradient."""

    def __init__(self, model: Any, optimizer: Any, loss_fn: Callable) -> None:
        self.model, self.optimizer, self.loss_fn = model, optimizer, loss_fn

    def step(self, act_msg: bytes, y: Any) -> tuple[bytes, float]:
        a = _make(unpack(act_msg)["activations"])
        a.requires_grad_(True)
        self.optimizer.zero_grad()
        loss = self.loss_fn(self.model(a), y if isinstance(y, Tensor) else _make(np.asarray(y)))
        loss.backward()
        self.optimizer.step()
        return pack({"grad": a.grad.numpy()}), float(loss.item())

