"""Distributed data-parallel training on one machine (multi-process, ring all-reduce).

Launches 4 worker processes. Each rank reads its shard of the data with
``DistributedSampler``, computes gradients on it, and ``DistributedDataParallel``
averages the gradients with one ring all-reduce per step, so every rank holds the same
weights. Rank 0 writes the checkpoint (``save_on_rank0``). The result is compared with
single-process training on the full batch: they agree to floating-point precision.
Run: python examples/27_distributed_training.py

Expected output (Apple M-series laptop, ~10 s):
    4 ranks, 1200 training samples (300 per rank)
    rank 0 final loss 0.039  rank 1 final loss 0.029  ...  (identical weights on every rank: True)
    max |distributed - single-process| weight difference: 7.2e-07
    test accuracy 0.900 (checkpoint written by rank 0: ...)
"""

import os
import tempfile

import numpy as np

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora import distributed as dist
from axyvora.data import datasets

EPOCHS, BATCH, WORLD = 5, 64, 4


def data():
    x, y = datasets.make_spirals(1500, n_classes=3, noise=0.15, seed=0)
    return x[:1200].astype(np.float32), y[:1200], x[1200:].astype(np.float32), y[1200:]


def make_model():
    ax.manual_seed(0)
    return nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 3))


def train_rank(ckpt_path):
    x, y, _, _ = data()
    rank, world = dist.get_rank(), dist.get_world_size()
    model = make_model()
    ddp = dist.DistributedDataParallel(model)
    opt = ax.optim.SGD(model.parameters(), lr=0.2, momentum=0.9)
    sampler = dist.DistributedSampler(len(x), shuffle=True, seed=0)
    per_rank_batch = BATCH // world
    for epoch in range(EPOCHS):
        sampler.set_epoch(epoch)
        idx = np.fromiter(sampler, dtype=np.int64)
        for i in range(0, len(idx), per_rank_batch):
            b = idx[i:i + per_rank_batch]
            loss = F.cross_entropy(ddp(ax.tensor(x[b])), ax.tensor(y[b]))
            opt.zero_grad()
            loss.backward()
            ddp.sync_gradients()
            opt.step()
    dist.save_on_rank0(ckpt_path, {"model": model.state_dict()})
    return rank, float(loss.item()), [p.numpy() for p in model.parameters()]


def single_process_reference():
    """The same global batches (union of the ranks' shards) in one process."""
    x, y, _, _ = data()
    model = make_model()
    opt = ax.optim.SGD(model.parameters(), lr=0.2, momentum=0.9)
    per_rank_batch = BATCH // WORLD
    for epoch in range(EPOCHS):
        shards = []
        for r in range(WORLD):
            s = dist.DistributedSampler(len(x), rank=r, world_size=WORLD, shuffle=True, seed=0)
            s.set_epoch(epoch)
            shards.append(np.fromiter(s, dtype=np.int64))
        for i in range(0, len(shards[0]), per_rank_batch):
            parts = [sh[i:i + per_rank_batch] for sh in shards]
            # DDP averages per-rank mean losses: weight each shard equally
            loss = sum(F.cross_entropy(model(ax.tensor(x[p])), ax.tensor(y[p])) for p in parts) * (1 / WORLD)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def main():
    ckpt = os.path.join(tempfile.mkdtemp(), "ddp.axs")
    x, _, x_te, y_te = data()
    print(f"{WORLD} ranks, {len(x)} training samples ({len(x) // WORLD} per rank)")
    results = dist.launch(train_rank, WORLD, args=(ckpt,), timeout=120)
    same = all(np.array_equal(a, b) for r in results[1:] for a, b in zip(results[0][2], r[2]))
    print("  ".join(f"rank {r} final loss {loss:.3f}" for r, loss, _ in results)
          + f"  (identical weights on every rank: {same})")
    ref = single_process_reference()
    diff = max(float(np.abs(a - b.numpy()).max()) for a, b in zip(results[0][2], ref.parameters()))
    print(f"max |distributed - single-process| weight difference: {diff:.1e}")
    model = make_model()
    model.load_state_dict(ax.load(ckpt)["model"])
    with ax.no_grad():
        acc = float((model(ax.tensor(x_te)).numpy().argmax(1) == y_te).mean())
    print(f"test accuracy {acc:.3f} (checkpoint written by rank 0: {ckpt})")
    assert same and diff < 1e-4 and acc > 0.8


if __name__ == "__main__":  # required: workers are separate processes
    main()
