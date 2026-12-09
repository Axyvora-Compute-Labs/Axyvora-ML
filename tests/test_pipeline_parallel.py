"""Pipeline parallelism: partitioning, the GPipe and 1F1B schedules over real processes, equality with
single-process training, inference, global gradient clipping and failure handling."""

import itertools
import socket

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora import distributed as dist
from axyvora.distributed import pipeline_parallel as pp


def _model():
    ax.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 12), nn.Tanh(),
                         nn.Linear(12, 4))


def _data(n=10):
    rng = np.random.default_rng(1)
    return rng.normal(size=(n, 6)).astype(np.float32), rng.integers(0, 4, n)


def _reference_grads(model, x, y):
    loss = F.cross_entropy(model(ax.tensor(x)), ax.tensor(y))
    loss.backward()
    return float(loss.item()), {k: p.grad.numpy() for k, p in model.named_parameters()}


def _merge(per_rank):
    """Union of the stages' {name: array}; the stages must hold disjoint parameters."""
    out = {}
    for part in per_rank:
        assert not set(out) & set(part)
        out.update(part)
    return out


# ---- worker functions (module level: picklable for spawned processes) ---- #
def _grads(schedule, balance, micro_batches):
    x, y = _data()
    pipe = pp.parallelize(_model(), micro_batches=micro_batches, loss_fn=F.cross_entropy, schedule=schedule,
                          balance=balance, example_input=x[:3])
    loss = pipe.train_step(x, y)
    return loss, {k: p.grad.numpy() for k, p in pipe.named_parameters()}, pipe.last_stats


def _train(schedule, steps):
    x, y = _data()
    pipe = pp.parallelize(_model(), micro_batches=4, loss_fn=F.cross_entropy, schedule=schedule)
    opt = ax.optim.SGD(pipe.parameters(), lr=0.5)
    losses = [pipe.train_step(x, y, optimizer=opt) for _ in range(steps)]
    return losses, {k: p.numpy() for k, p in pipe.named_parameters()}


def _predict():
    x, _ = _data()
    out = pp.parallelize(_model(), micro_batches=3).predict(x)
    return None if out is None else out.numpy()


def _clipped(max_norm):
    x, y = _data()
    pipe = pp.parallelize(_model(), micro_batches=2, loss_fn=F.cross_entropy)
    pipe.train_step(x, y)
    norm = pipe.clip_grad_norm_(max_norm)
    return norm, {k: p.grad.numpy() for k, p in pipe.named_parameters()}


def _embedding_model():
    ax.manual_seed(0)
    return nn.Sequential(nn.Embedding(20, 8), nn.Flatten(), nn.Linear(24, 16), nn.ReLU(), nn.Linear(16, 3))


def _embedding_ids():
    return np.random.default_rng(2).integers(0, 20, (6, 3)), np.arange(6) % 3


def _embedding_grads():
    ids, y = _embedding_ids()
    pipe = pp.parallelize(_embedding_model(), micro_batches=3, loss_fn=F.cross_entropy, balance=[2, 3])
    return pipe.train_step(ids, y), {k: p.grad.numpy() for k, p in pipe.named_parameters()}


def _fails_in_the_loss():
    def loss_fn(out, target):
        raise ValueError("boom in the loss")

    x, y = _data()
    pp.parallelize(_model(), micro_batches=2, loss_fn=loss_fn).train_step(x, y)


def _different_models():
    ax.manual_seed(0)
    width = 16 if dist.get_rank() == 0 else 17
    pp.parallelize(nn.Sequential(nn.Linear(6, width), nn.Tanh(), nn.Linear(width, 4)), micro_batches=2)


# --------------------------------------------------------------------------- #
def test_arrays_cross_a_socket_intact():
    a, b = socket.socketpair()
    try:
        sender = pp._Sender(a, "test")
        arrays = [np.arange(12, dtype=np.float32).reshape(3, 4), np.arange(10, dtype=np.int64)[::2],
                  np.array([True, False]), np.float64(2.5) * np.ones(()), np.zeros((0, 3), np.float32),
                  np.asfortranarray(np.arange(6.0).reshape(2, 3))]
        for arr in arrays:
            sender.put(arr)
        for arr in arrays:
            got = pp._recv_array(b)
            assert got.dtype == arr.dtype and got.shape == arr.shape
            np.testing.assert_array_equal(got, arr)
        sender.flush()
        assert sender.sent_bytes == sum(x.nbytes for x in arrays)
        sender.close()
    finally:
        a.close()
        b.close()


def test_partition_by_parameters_time_or_layer_counts():
    model = _model()
    x = ax.tensor(_data()[0])
    for balance in ("params", "time", [3, 2, 2]):
        stages = pp.partition(model, 3, balance, example_input=x)
        assert len(stages) == 3 and sum(len(s) for s in stages) == len(model)
        out = x
        for s in stages:
            out = s(out)
        np.testing.assert_array_equal(out.numpy(), model(x).numpy())
        names = [k for s in stages for k, _ in s.named_parameters()]
        assert names == [k for k, _ in model.named_parameters()]  # the model's own names, in order
    sizes = [len(s) for s in pp.partition(model, 3, [3, 2, 2])]
    assert sizes == [3, 2, 2]
    with pytest.raises(TypeError, match="nn.Sequential"):
        pp.partition(nn.Linear(2, 2), 2)
    with pytest.raises(ValueError, match="cannot split 7 layers into 8"):
        pp.partition(model, 8)
    with pytest.raises(ValueError, match="positive layer counts"):
        pp.partition(model, 3, [4, 4, 0])
    with pytest.raises(ValueError, match="example_input"):
        pp.partition(model, 2, "time")
    with pytest.raises(ValueError, match="balance must be"):
        pp.partition(model, 2, "flops")


def test_balanced_sizes_minimise_the_largest_stage():
    rng = np.random.default_rng(0)
    for _ in range(30):
        costs = rng.integers(0, 10, rng.integers(2, 9)).tolist()
        n = int(rng.integers(1, len(costs) + 1))
        sizes = pp._balanced_sizes(costs, n)
        assert len(sizes) == n and sum(sizes) == len(costs) and min(sizes) >= 1

        def worst(sz):
            bounds = np.cumsum([0] + list(sz))
            return max(sum(costs[a:b]) for a, b in zip(bounds[:-1], bounds[1:]))

        best = min(worst(c) for c in itertools.product(range(1, len(costs) + 1), repeat=n) if sum(c) == len(costs))
        assert worst(sizes) == best


@pytest.mark.parametrize("schedule", ["1f1b", "gpipe"])
def test_one_process_accumulates_micro_batches_like_a_full_batch(schedule):
    x, y = _data()
    ref_loss, ref = _reference_grads(_model(), x, y)
    pipe = pp.PipelineParallel(_model(), micro_batches=4, loss_fn=F.cross_entropy, schedule=schedule)
    assert pipe.num_stages == 1 and pipe.stage_id == 0
    loss = pipe.train_step(x, y)  # 10 rows in 4 micro-batches: 3, 3, 2, 2
    assert loss == pytest.approx(ref_loss, rel=1e-6)
    for k, p in pipe.named_parameters():
        np.testing.assert_allclose(p.grad.numpy(), ref[k], rtol=1e-5, atol=1e-7)
    assert pipe.last_stats["peak_live_micro_batches"] == (1 if schedule == "1f1b" else 4)
    out = pipe.predict(x)
    # float32 in micro-batches of 3, 3, 2, 2 rows: BLAS picks kernels by size, so sums can round differently
    np.testing.assert_allclose(out.numpy(), _model()(ax.tensor(x)).numpy(), rtol=1e-5, atol=1e-7)


def test_bad_arguments_fail_clearly():
    x, y = _data()
    with pytest.raises(ValueError, match="schedule"):
        pp.PipelineParallel(_model(), micro_batches=2, schedule="interleaved")
    with pytest.raises(ValueError, match="at least 1"):
        pp.PipelineParallel(_model(), micro_batches=0)
    with pytest.raises(ValueError, match="cannot be split into 16 micro-batches"):
        pp.PipelineParallel(_model(), micro_batches=16, loss_fn=F.cross_entropy).train_step(x, y)
    with pytest.raises(ValueError, match="pass loss_fn"):
        pp.PipelineParallel(_model(), micro_batches=2).train_step(x, y)
    with pytest.raises(ValueError, match="needs the targets"):
        pp.PipelineParallel(_model(), micro_batches=2, loss_fn=F.cross_entropy).train_step(x)
    with pytest.raises(ValueError, match="same length"):
        pp.PipelineParallel(_model(), micro_batches=2, loss_fn=F.cross_entropy).train_step(x[:9], y[:8])


def test_a_stage_loads_its_part_of_a_whole_model_state_dict():
    full = _model().state_dict()
    ax.manual_seed(5)
    other = nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 12), nn.Tanh(),
                          nn.Linear(12, 4))
    stage = pp.PipelineParallel(pp.partition(other, 2, [4, 3])[1], micro_batches=2)
    stage.load_state_dict(full)  # keys of the other stage are skipped
    for k, v in stage.state_dict().items():
        np.testing.assert_array_equal(v.numpy() if hasattr(v, "numpy") else v, full[k].numpy())
    with pytest.raises(Exception, match="4.weight|Missing"):
        stage.load_state_dict({k: v for k, v in full.items() if k != "4.weight"})


@pytest.mark.parametrize("world,schedule,balance", [(2, "1f1b", "params"), (3, "gpipe", "time"),
                                                    (4, "1f1b", [2, 2, 2, 1])])
def test_pipeline_gradients_equal_one_full_batch_step(world, schedule, balance):
    results = dist.launch(_grads, world, args=(schedule, balance, 4), timeout=60)
    x, y = _data()
    ref_loss, ref = _reference_grads(_model(), x, y)
    for loss, _, _ in results:
        assert loss == pytest.approx(ref_loss, rel=1e-5)  # the batch loss on every rank
    got = _merge([grads for _, grads, _ in results])
    assert set(got) == set(ref)
    for k in ref:
        np.testing.assert_allclose(got[k], ref[k], rtol=1e-4, atol=1e-6)
    peaks = [stats["peak_live_micro_batches"] for _, _, stats in results]
    assert peaks == ([world - s for s in range(world)] if schedule == "1f1b" else [4] * world)
    assert results[0][2]["bubble_fraction_theory"] == pytest.approx((world - 1) / (4 + world - 1))


@pytest.mark.parametrize("schedule", ["1f1b", "gpipe"])
def test_pipeline_training_follows_single_process_training(schedule):
    results = dist.launch(_train, 3, args=(schedule, 3), timeout=60)
    x, y = _data()
    model = _model()
    opt = ax.optim.SGD(model.parameters(), lr=0.5)
    ref_losses = []
    for _ in range(3):
        loss = F.cross_entropy(model(ax.tensor(x)), ax.tensor(y))
        opt.zero_grad()
        loss.backward()
        opt.step()
        ref_losses.append(float(loss.item()))
    for losses, _ in results:
        np.testing.assert_allclose(losses, ref_losses, rtol=1e-5)
    assert ref_losses[-1] < ref_losses[0]
    params = _merge([p for _, p in results])
    for k, p in model.named_parameters():
        np.testing.assert_allclose(params[k], p.numpy(), rtol=1e-4, atol=1e-6)


def test_predict_returns_the_outputs_on_the_last_stage():
    outs = dist.launch(_predict, 3, timeout=60)
    assert outs[0] is None and outs[1] is None
    x, _ = _data()
    with ax.no_grad():
        np.testing.assert_allclose(outs[2], _model()(ax.tensor(x)).numpy(), rtol=1e-5, atol=1e-7)  # as above


def test_clip_grad_norm_uses_the_norm_over_all_stages():
    results = dist.launch(_clipped, 3, args=(0.05,), timeout=60)
    x, y = _data()
    model = _model()
    _reference_grads(model, x, y)
    ref_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 0.05).item())
    for norm, _ in results:
        assert norm == pytest.approx(ref_norm, rel=1e-5) and norm > 0.05
    got = _merge([g for _, g in results])
    for k, p in model.named_parameters():
        np.testing.assert_allclose(got[k], p.grad.numpy(), rtol=1e-4, atol=1e-7)


def test_a_first_stage_takes_integer_ids():
    results = dist.launch(_embedding_grads, 2, timeout=60)
    ids, y = _embedding_ids()
    ref_loss, ref = _reference_grads(_embedding_model(), ids, y)
    assert results[0][0] == pytest.approx(ref_loss, rel=1e-5)
    got = _merge([g for _, g in results])
    for k in ref:
        np.testing.assert_allclose(got[k], ref[k], rtol=1e-4, atol=1e-7)


def test_a_failing_stage_fails_the_job_instead_of_hanging():
    with pytest.raises(dist.DistributedError, match="boom in the loss"):
        dist.launch(_fails_in_the_loss, 2, timeout=10)


def test_ranks_must_build_the_same_model():
    with pytest.raises(dist.DistributedError, match="different models"):
        dist.launch(_different_models, 2, timeout=10)
