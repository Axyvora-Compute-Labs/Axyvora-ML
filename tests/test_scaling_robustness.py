"""Failures at the edges of distributed training, tuning, architecture search and pruning."""

import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora import distributed as dist
from axyvora import nas, prune, tune

F64 = np.float64


# -- distributed --------------------------------------------------------------------------------------- #
def _slow_job():
    time.sleep(3)
    return dist.all_reduce(np.ones(2)).tolist()


def _mismatch(kind):
    r = dist.get_rank()
    try:
        if kind == "shape":
            dist.all_reduce(np.ones((4,) if r else (2, 2)))
        elif kind == "dtype":
            dist.all_reduce(np.ones(4, np.float32 if r else F64))
        elif kind == "op":
            dist.all_reduce(np.ones(4), op="max" if r else "sum")
        else:
            dist.all_reduce(np.ones(4)) if r else dist.all_gather(np.ones(4))
    except dist.DistributedError as e:
        first = str(e)
        with pytest.raises(dist.DistributedError, match="cannot be used after a failure"):
            dist.barrier()
        return first
    return None


def _means():
    return (dist.all_reduce(np.array([100], np.int8), op="mean").tolist(),
            dist.all_reduce(np.array([60000.0], np.float16), op="mean").tolist(),
            [a.shape for a in dist.all_gather(np.zeros((0, 3)))])


def _unused_parameter():
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    ddp = dist.DistributedDataParallel(model)
    model[0](ax.ones((1, 2))).sum().backward()
    ddp.sync_gradients()
    return model[0].weight.grad is not None, model[1].weight.grad is None


def _different_models():
    dist.DistributedDataParallel(nn.Linear(2, 2 + dist.get_rank()))


def _raise_on_one():
    if dist.get_rank() == 1:
        raise ValueError("the data are missing")
    dist.barrier()


def test_a_job_may_run_much_longer_than_the_timeout_of_its_collectives():
    assert dist.launch(_slow_job, 2, timeout=2.5) == [[2.0, 2.0]] * 2


@pytest.mark.parametrize("kind", ["shape", "dtype", "op", "call"])
def test_ranks_that_disagree_get_an_error_not_mixed_data(kind):
    messages = dist.launch(_mismatch, 2, args=(kind,), timeout=20)
    assert None not in messages and any("every rank must make the same collective calls" in m for m in messages)


def test_means_do_not_overflow_and_empty_arrays_travel():
    for i8, f16, shapes in dist.launch(_means, 2, timeout=60):
        assert i8 == [100.0] and f16 == [60000.0] and shapes == [(0, 3), (0, 3)]


def test_ddp_unused_parameters_and_different_models():
    assert dist.launch(_unused_parameter, 2, timeout=60) == [(True, True)] * 2
    with pytest.raises(dist.DistributedError, match="different models"):
        dist.launch(_different_models, 2, timeout=60)


def test_the_error_names_the_rank_that_failed_first():
    with pytest.raises(dist.DistributedError, match="rank 1 failed") as e:
        dist.launch(_raise_on_one, 3, timeout=60)
    assert "the data are missing" in str(e.value)
    with pytest.raises(ValueError, match="nprocs"):
        dist.launch(_slow_job, 0)


_PARENT = """
import os, sys, time
from axyvora import distributed as dist
def job(folder):
    open(os.path.join(folder, f"{os.getpid()}.pid"), "w").close()
    time.sleep(120)
if __name__ == "__main__":
    dist.launch(job, 2, args=(sys.argv[1],))
"""


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_workers_end_when_the_launching_process_is_killed(tmp_path):
    script = tmp_path / "parent.py"
    script.write_text(_PARENT)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    parent = subprocess.Popen([sys.executable, str(script), str(tmp_path)], env=env)
    try:
        deadline = time.time() + 90
        while len(list(tmp_path.glob("*.pid"))) < 2:
            assert time.time() < deadline and parent.poll() is None
            time.sleep(0.1)
    finally:
        parent.send_signal(signal.SIGKILL)
        parent.wait()
    pids = [int(p.stem) for p in tmp_path.glob("*.pid")]

    def running(pid):
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        return bool(state) and not state.startswith("Z")

    deadline = time.time() + 30
    while any(running(p) for p in pids):
        assert time.time() < deadline, "workers outlived the process that launched them"
        time.sleep(0.2)


# -- sharded checkpoints ------------------------------------------------------------------------------- #
def _bn():
    return nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4))


def test_batchnorm_models_round_trip(tmp_path):
    a, b = _bn(), _bn()
    a(ax.randn(8, 3))
    path = dist.save_sharded(str(tmp_path / "ck"), a)
    dist.load_sharded(path, b)
    for k, v in a.state_dict().items():
        assert b.state_dict()[k].shape == v.shape
        np.testing.assert_array_equal(b.state_dict()[k].numpy(), v.numpy())


def test_an_interrupted_save_keeps_the_old_checkpoint(tmp_path, monkeypatch):
    from axyvora.distributed import checkpoint

    path, model = str(tmp_path / "ck"), _bn()
    dist.save_sharded(path, model, extra={"step": 1})
    old = model[0].weight.numpy().copy()
    model[0].weight.data[...] = 7
    with monkeypatch.context() as m:
        m.setattr(checkpoint, "_write_text", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):
            dist.save_sharded(path, model, extra={"step": 2})
    other = _bn()
    assert dist.load_sharded(path, other) == {"step": 1}
    np.testing.assert_array_equal(other[0].weight.numpy(), old)
    dist.save_sharded(path, model, extra={"step": 3})
    assert dist.load_sharded(path, other) == {"step": 3} and other[0].weight.numpy()[0, 0] == 7
    assert len(os.listdir(path)) == 2  # the manifest and one shard: nothing left behind


# -- tune and nas -------------------------------------------------------------------------------------- #
def test_values_stay_inside_their_range():
    for low, high in ((1e-4, 0.1), (1e-5, 1.0), (0.003, 0.7)):
        d = tune.loguniform(low, high)
        assert all(low <= d.from_internal(u) <= high for u in d.bounds)


def test_schedulers_survive_a_nan_and_a_second_search():
    stopping = tune.MedianStopping(min_trials=2)

    def objective(trial):
        trial.report(float("nan") if trial.number == 0 else 1.0 / trial.number, 0)
        return 1.0 / trial.number

    study = tune.run(objective, {"x": tune.uniform(0, 1)}, num_samples=6, scheduler=stopping, verbose=0)
    assert len(study.completed) == 5
    asha = tune.ASHA(reduction_factor=2)

    def constant(value):
        def f(trial):
            trial.report(value, 0)
            return value
        return f

    tune.run(constant(0.0), {"x": tune.uniform(0, 1)}, num_samples=4, scheduler=asha, verbose=0)
    second = tune.run(constant(5.0), {"x": tune.uniform(0, 1)}, num_samples=4, scheduler=asha, verbose=0)
    assert len(second.completed) == 4


@pytest.mark.parametrize("sampler", ["tpe", tune.EvolutionSampler(population=4)])
def test_choices_may_be_arrays_equal_or_true_and_one(sampler):
    space = {"a": tune.choice([np.zeros(2), np.ones(2)]), "b": tune.choice([3, 3]), "c": tune.choice([True, 1])}
    study = tune.run(lambda t: float(np.sum(t.params["a"])), space, num_samples=30, sampler=sampler, seed=0, verbose=0)
    assert study.best_value == 0


def test_bad_searches_are_refused_and_metrics_kept():
    with pytest.raises(ValueError, match="flat"):
        tune.run(lambda t: 0.0, {"opt": {"lr": tune.uniform(0, 1)}}, verbose=0)
    with pytest.raises(ValueError, match="num_samples"):
        tune.run(lambda t: 0.0, {"x": [1]}, num_samples=0)

    def objective(t):
        return {"objective": t.number, "acc": np.array(t.number), "ms": ax.tensor([float("nan") if t.number else 1.0])}

    study = tune.run(objective, {"x": tune.uniform(0, 1)}, num_samples=3, verbose=0)
    assert [t.metrics["acc"] for t in study.trials] == [0, 1, 2]
    assert [t.number for t in study.pareto_front({"acc": "max", "ms": "min"})] == [0]
    with pytest.raises(ValueError, match="directions"):
        study.pareto_front({"acc": "maximize"})


def test_an_interrupt_stops_parallel_trials():
    started = []
    lock = threading.Lock()

    def objective(trial):
        with lock:
            started.append(trial.number)
        time.sleep(0.05)
        if trial.number == 0:
            raise KeyboardInterrupt
        return 0.0

    with pytest.raises(KeyboardInterrupt):
        tune.run(objective, {"x": tune.uniform(0, 1)}, num_samples=200, n_jobs=2, verbose=0)
    assert len(started) < 50


def test_latency_keeps_every_module_mode_and_nan_never_wins():
    model = _bn()
    model[1].eval()
    nas.measure_latency(model, np.zeros((2, 3), np.float32), repeat=1)
    assert model[0].training and not model[1].training
    net = nas.ElasticMLP(4, 2, max_depth=2, width_choices=(4, 8))
    scores = iter([float("nan")] + [1.0] * 50)
    assert nas.search_subnets(net, lambda f: next(scores), num_samples=8, population=2).score == 1.0
    for bad in ({"depth": 3, "widths": [4, 4, 4]}, {"depth": 2, "widths": [4]}, {"depth": 1, "widths": [257]}):
        for use in (net.subnet_parameters, net.extract, lambda c: net(ax.zeros((1, 4)), c)):
            with pytest.raises(ValueError, match="no such sub-network"):
                use(bad)


# -- prune --------------------------------------------------------------------------------------------- #
def test_global_pruning_is_exact_with_ties_and_skipped_layers_are_named():
    model = nn.Sequential(nn.Linear(6, 5), nn.Linear(5, 4))
    for m in model:
        m.weight.data[...] = 1.0
    assert prune.magnitude(model, 0.5, scope="global").sparsity == pytest.approx(0.5)
    with pytest.warns(UserWarning, match="0.weight stays dense"):
        masks = prune.n_m_sparsity(nn.Sequential(nn.Linear(6, 4), nn.Linear(4, 4)))
    assert list(masks.masks) == ["1.weight"]
