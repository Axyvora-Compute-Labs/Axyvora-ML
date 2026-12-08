"""Sharded checkpoints: save from N ranks, load on M ranks (or one process), optimizer state included."""

import json
import os

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora import distributed as dist
from axyvora.distributed import tensor_parallel as tp


def _mlp():
    ax.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 3))


def _batch():
    rng = np.random.default_rng(1)
    return ax.tensor(rng.normal(size=(16, 6)).astype(np.float32)), ax.tensor(rng.integers(0, 3, 16))


def _train(model, steps=3):
    opt = ax.optim.Adam(model.parameters(), lr=0.05)
    x, y = _batch()
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(model(x), y).backward()
        opt.step()
    return opt


# ---- workers (module level so spawned processes can import them) ---------- #
def _save_tensor_parallel(path):
    model = tp.parallelize_mlp(_mlp(), [("0", "2")])
    opt = _train(model)
    dist.save_sharded(path, model, opt, extra={"step": 3})
    x, _ = _batch()
    return model(x).numpy(), model[0].weight.numpy()


def _load_tensor_parallel(path):
    model = tp.parallelize_mlp(_mlp(), [("0", "2")])
    for p in model.parameters():
        p.data[...] = 0
    opt = ax.optim.Adam(model.parameters(), lr=0.05)
    extra = dist.load_sharded(path, model, opt)
    x, _ = _batch()
    moments = opt.state[model[0].weight]["exp_avg"] if "exp_avg" in opt.state[model[0].weight] else None
    return model(x).numpy(), model[0].weight.numpy(), extra, None if moments is None else np.asarray(moments)


# ---- tests ---------------------------------------------------------------- #
def test_save_on_two_ranks_load_in_one_process_and_on_four(tmp_path):
    path = str(tmp_path / "step-3")
    saved = dist.launch(_save_tensor_parallel, 2, args=(path,), timeout=60)
    out2, w0_rank0 = saved[0]
    np.testing.assert_allclose(saved[1][0], out2, rtol=1e-6)  # tensor-parallel output is the same on every rank

    files = sorted(os.listdir(path))
    assert files == ["manifest.json", "rank-00000-of-00002.safetensors", "rank-00001-of-00002.safetensors"]
    manifest = json.load(open(os.path.join(path, "manifest.json")))
    assert manifest["tensors"]["0.weight"]["axis"] == 0 and manifest["tensors"]["2.weight"]["axis"] == 1
    assert manifest["tensors"]["2.bias"]["axis"] is None and len(manifest["tensors"]["2.bias"]["pieces"]) == 1
    assert manifest["extra"] == {"step": 3}

    # one process, plain (unsharded) model: the shards are stitched back together
    full = dist.load_sharded(path)
    assert full["0.weight"].shape == (8, 6) and full["2.weight"].shape == (3, 8)
    np.testing.assert_array_equal(full["0.weight"].numpy()[:4], w0_rank0)
    plain = _mlp()
    extra = dist.load_sharded(path, plain)
    assert extra == {"step": 3}
    x, _ = _batch()
    np.testing.assert_allclose(plain(x).numpy(), out2, rtol=1e-5, atol=1e-6)

    # four ranks: every rank reads its own quarter, outputs match the 2-rank run
    loaded = dist.launch(_load_tensor_parallel, 4, args=(path,), timeout=60)
    for out, w0, extra, moments in loaded:
        np.testing.assert_allclose(out, out2, rtol=1e-5, atol=1e-6)
        assert w0.shape == (2, 6) and extra == {"step": 3}
        assert moments is not None and moments.shape == (2, 6)  # Adam moments resharded with their weight
    np.testing.assert_array_equal(np.concatenate([w for _, w, _, _ in loaded]), full["0.weight"].numpy())


def test_single_process_round_trip_with_optimizer(tmp_path):
    model = _mlp()
    opt = _train(model)
    path = str(tmp_path / "ckpt-7")
    dist.save_sharded(path, model, opt, state={"ema": ax.ones(3)}, extra={"epoch": 7})

    fresh = _mlp()
    for p in fresh.parameters():
        p.data[...] = 0
    opt2 = ax.optim.Adam(fresh.parameters(), lr=0.123)
    assert dist.load_sharded(path, fresh, opt2) == {"epoch": 7}
    for a, b in zip(model.parameters(), fresh.parameters()):
        np.testing.assert_array_equal(a.numpy(), b.numpy())
    assert opt2.param_groups[0]["lr"] == 0.05
    for p, q in zip(model.parameters(), fresh.parameters()):
        for k, v in opt.state[p].items():
            np.testing.assert_array_equal(np.asarray(v), np.asarray(opt2.state[q][k]))
    # training continues identically from the restored state
    _continue = [_train(m, steps=2) for m in (model, fresh)]
    del _continue
    for a, b in zip(model.parameters(), fresh.parameters()):
        np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=1e-6)
    assert dist.load_sharded(path)["ema"].numpy().tolist() == [1.0, 1.0, 1.0]


def test_incomplete_checkpoint_is_rejected_and_latest_skips_it(tmp_path):
    model = _mlp()
    dist.save_sharded(str(tmp_path / "step-10"), model)
    dist.save_sharded(str(tmp_path / "step-20"), model)
    os.remove(tmp_path / "step-20" / "manifest.json")  # as if the run died while saving
    with pytest.raises(FileNotFoundError, match="not a complete"):
        dist.load_sharded(str(tmp_path / "step-20"), model)
    assert dist.latest_checkpoint(str(tmp_path)) == str(tmp_path / "step-10")
    assert dist.latest_checkpoint(str(tmp_path / "missing")) is None


def test_shape_mismatch_and_missing_keys_fail_loudly(tmp_path):
    dist.save_sharded(str(tmp_path / "c"), _mlp())
    wrong = nn.Sequential(nn.Linear(6, 9), nn.Tanh(), nn.Linear(9, 3))
    with pytest.raises(ValueError, match="shape"):
        dist.load_sharded(str(tmp_path / "c"), wrong)
    bigger = nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 3), nn.Linear(3, 3))
    with pytest.raises(KeyError):
        dist.load_sharded(str(tmp_path / "c"), bigger)
    assert dist.load_sharded(str(tmp_path / "c"), bigger, strict=False) == {}


def test_sharding_spec_finds_tensor_parallel_layers():
    model = tp.parallelize_mlp(_mlp(), [("0", "2")])
    assert dist.sharding_spec(model) == {"0.weight": 0, "0.bias": 0, "2.weight": 1}
