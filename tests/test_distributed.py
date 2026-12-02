"""Multi-process collectives, data-parallel training equivalence, sampler and failure handling."""

import os

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora import distributed as dist


# ---- worker functions (module level: picklable for spawned processes) ---- #
def _collectives():
    r, w = dist.get_rank(), dist.get_world_size()
    out = {}
    x = np.arange(11, dtype=np.float64) * (r + 1)  # 11 elements: uneven ring chunks
    out["sum"] = dist.all_reduce(x, "sum")
    out["mean"] = dist.all_reduce(x.astype(np.float32), "mean")
    out["max"] = dist.all_reduce(np.array([r, -r], np.int64), "max")
    out["min"] = dist.all_reduce(np.array([[r]], np.int32), "min")
    t = ax.tensor(np.full((2, 3), float(r)))
    dist.all_reduce(t, "sum")
    out["tensor"] = t.numpy()
    out["bcast"] = [dist.broadcast(np.array([r * 10.0]), src=s) for s in range(w)]
    out["gather"] = dist.all_gather(np.full(r + 1, r))
    dist.barrier()
    return out


def _ddp_train(full_x, full_y, steps):
    r, w = dist.get_rank(), dist.get_world_size()
    ax.manual_seed(100 + r)  # different init per rank: DDP must broadcast rank 0's weights
    model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 3))
    ddp = dist.DistributedDataParallel(model)
    opt = ax.optim.SGD(model.parameters(), lr=0.1)
    shard = slice(r * len(full_x) // w, (r + 1) * len(full_x) // w)
    for _ in range(steps):
        loss = F.cross_entropy(ddp(ax.tensor(full_x[shard])), ax.tensor(full_y[shard]))
        opt.zero_grad()
        loss.backward()
        ddp.sync_gradients()
        opt.step()
    return [p.numpy() for p in model.parameters()]


def _fails_on_rank_1():
    if dist.get_rank() == 1:
        raise ValueError("boom on rank 1")
    dist.barrier()
    return "ok"


def _dies_mid_collective():
    if dist.get_rank() == 1:
        os._exit(7)
    dist.all_reduce(np.ones(4))
    return "unreachable"


def _flaky(marker):
    if dist.get_rank() == 0 and not os.path.exists(marker):
        open(marker, "w").close()
        raise RuntimeError("transient failure")
    return dist.all_reduce(np.ones(1))[0]


# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("world", [1, 2, 3, 4])
def test_collectives(world):
    results = dist.launch(_collectives, world, timeout=30)
    base = np.arange(11, dtype=np.float64)
    tot = sum(range(1, world + 1))
    for r, out in enumerate(results):
        np.testing.assert_allclose(out["sum"], base * tot)
        np.testing.assert_allclose(out["mean"], (base * tot / world).astype(np.float32), rtol=1e-6)
        assert out["mean"].dtype == np.float32
        np.testing.assert_array_equal(out["max"], [world - 1, 0])
        np.testing.assert_array_equal(out["min"], [[0]])
        np.testing.assert_allclose(out["tensor"], np.full((2, 3), float(sum(range(world)))))
        assert [float(b[0]) for b in out["bcast"]] == [s * 10.0 for s in range(world)]
        assert [g.tolist() for g in out["gather"]] == [[q] * (q + 1) for q in range(world)]


def test_ddp_matches_single_process_large_batch():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((24, 4)).astype(np.float32)
    y = rng.integers(0, 3, 24)
    per_rank = dist.launch(_ddp_train, 3, args=(x, y, 5), timeout=60)
    for params in per_rank[1:]:  # all ranks hold identical weights
        for a, b in zip(per_rank[0], params):
            np.testing.assert_array_equal(a, b)
    ax.manual_seed(100)  # rank 0's initialisation, full batch in one process
    model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 3))
    opt = ax.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(5):
        loss = F.cross_entropy(model(ax.tensor(x)), ax.tensor(y))
        opt.zero_grad()
        loss.backward()
        opt.step()
    for a, b in zip(per_rank[0], model.parameters()):  # equal shards: mean of shard means = full mean
        np.testing.assert_allclose(a, b.numpy(), rtol=1e-5, atol=1e-6)


def test_distributed_sampler_partitions():
    shards = [list(dist.DistributedSampler(10, rank=r, world_size=3, seed=1)) for r in range(3)]
    assert all(len(s) == 4 for s in shards) and set(sum(shards, [])) == set(range(10))
    exact = [list(dist.DistributedSampler(10, rank=r, world_size=3, drop_last=True)) for r in range(3)]
    flat = sum(exact, [])
    assert len(flat) == 9 and len(set(flat)) == 9
    s = dist.DistributedSampler(10, rank=0, world_size=2, seed=1)
    e0 = list(s)
    s.set_epoch(1)
    assert list(s) != e0 and len(s) == 5


def test_worker_exception_propagates():
    with pytest.raises(dist.DistributedError, match="boom on rank 1"):
        dist.launch(_fails_on_rank_1, 3, timeout=10)


def test_peer_death_times_out_instead_of_hanging():
    with pytest.raises(dist.DistributedError, match="rank 1 exited|timed out|closed"):
        dist.launch(_dies_mid_collective, 3, timeout=5)


def test_restart_after_transient_failure(tmp_path):
    marker = str(tmp_path / "failed_once")
    assert dist.launch(_flaky, 2, args=(marker,), max_restarts=1, timeout=20) == [2.0, 2.0]
    os.remove(marker)
    with pytest.raises(dist.DistributedError, match="transient"):
        dist.launch(_flaky, 2, args=(marker,), max_restarts=0, timeout=20)


def test_single_process_api_without_group():
    assert dist.get_rank() == 0 and dist.get_world_size() == 1 and not dist.is_initialized()
    with pytest.raises(dist.DistributedError, match="init_process_group"):
        dist.all_reduce(np.ones(2))
