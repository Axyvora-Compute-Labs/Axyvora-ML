"""Research / production features: weight averaging (EMA, SWA), Mixture-of-Experts, hyperparameter
search (axyvora.tune), Trainer resume / lr_find / callbacks, and editor autocompletion of the
lazily imported top-level names."""

import ast
import csv
import importlib
import os
import subprocess
import sys

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora import tune
from axyvora.optim.swa_utils import (
    SWALR,
    AveragedModel,
    get_ema_avg_fn,
    get_ema_multi_avg_fn,
    get_swa_avg_fn,
    update_bn,
)
from axyvora.train import Trainer, TrainingCheckpoint, WeightAveraging

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _regression(n=128, d=4, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, d)).astype(np.float32)
    w = rng.standard_normal((d, 1)).astype(np.float32)
    y = (x @ w + 0.05 * rng.standard_normal((n, 1))).astype(np.float32)
    return x, y


def _params(m):
    return [p.data.copy() for p in m.parameters()]


# --------------------------------------------------------------------------- #
# weight averaging
# --------------------------------------------------------------------------- #
def test_ema_follows_the_formula():
    ax.manual_seed(0)
    model = nn.Linear(3, 2)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.9))
    expected = None
    for i in range(5):
        for p in model.parameters():
            p.data[...] = p.data + (i + 1)
        ema.update_parameters(model)
        cur = _params(model)
        expected = cur if expected is None else [0.9 * e + 0.1 * c for e, c in zip(expected, cur)]
    for a, e in zip(_params(ema.module), expected):
        np.testing.assert_allclose(a, e, rtol=1e-6)
    assert int(ema.n_averaged.data) == 5


def test_avg_fn_and_multi_avg_fn_agree():
    ax.manual_seed(0)
    model = nn.Linear(3, 2)
    one = AveragedModel(model, avg_fn=get_ema_avg_fn(0.8))
    multi = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.8))
    for _ in range(4):
        for p in model.parameters():
            p.data[...] = p.data * 1.3 + 0.1
        one.update_parameters(model)
        multi.update_parameters(model)
    for a, b in zip(_params(one.module), _params(multi.module)):
        np.testing.assert_allclose(a, b, rtol=1e-6)


def test_swa_is_the_mean_and_copy_to_writes_it():
    ax.manual_seed(0)
    model = nn.Linear(3, 2)
    swa = AveragedModel(model)
    snaps = []
    for i in range(4):
        for p in model.parameters():
            p.data[...] = np.random.default_rng(i).standard_normal(p.data.shape)
        snaps.append(_params(model))
        swa.update_parameters(model)
    mean = [np.mean([s[j] for s in snaps], axis=0) for j in range(len(snaps[0]))]
    for a, m in zip(_params(swa.module), mean):
        np.testing.assert_allclose(a, m, rtol=1e-5, atol=1e-6)
    x = ax.tensor(np.ones((2, 3), np.float32))
    np.testing.assert_allclose(swa(x).numpy(), swa.module(x).numpy())
    swa.copy_to(model)
    for a, m in zip(_params(model), mean):
        np.testing.assert_allclose(a, m, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(get_swa_avg_fn()(np.array(2.0), np.array(4.0), 1), 3.0)
    with pytest.raises(ValueError):
        get_ema_avg_fn(1.5)


def test_update_bn_recomputes_statistics():
    ax.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8))
    x = (np.random.default_rng(0).standard_normal((64, 4)) * 3 + 5).astype(np.float32)
    bn = model[1]
    momentum = bn.momentum
    model.eval()
    update_bn([x[:32], (x[32:], None)], model)
    with ax.no_grad():
        h = model[0](ax.tensor(x)).numpy()
    np.testing.assert_allclose(bn.running_mean.numpy(), h.mean(0), rtol=1e-4, atol=1e-4)
    assert bn.momentum == momentum and not model.training


def test_swalr_anneals_then_holds():
    p = nn.Parameter(np.zeros(2, np.float32))
    opt = ax.optim.SGD([p], lr=1.0)
    sched = SWALR(opt, swa_lr=0.1, anneal_epochs=4, anneal_strategy="linear")
    lrs = [opt.param_groups[0]["lr"]]
    for _ in range(6):
        opt.step()
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    np.testing.assert_allclose(lrs, [1.0, 0.775, 0.55, 0.325, 0.1, 0.1, 0.1], rtol=1e-6)
    with pytest.raises(ValueError):
        SWALR(opt, 0.1, anneal_strategy="exp")


# --------------------------------------------------------------------------- #
# Mixture of Experts
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kw", [{}, {"gated": True, "activation": "silu"}, {"capacity_factor": 0.5, "top_k": 1},
                                {"bias": False, "normalize_gates": False}])
def test_moe_sparse_and_dense_dispatch_agree(kw):
    ax.manual_seed(0)
    moe = nn.MoE(8, 16, num_experts=4, top_k=kw.pop("top_k", 2), **kw)
    x = np.random.default_rng(1).standard_normal((3, 5, 8)).astype(np.float32)
    outs, grads = [], []
    for mode in ("sparse", "dense"):
        moe.dispatch = mode
        moe.zero_grad()
        xt = ax.tensor(x, requires_grad=True)
        y = moe(xt)
        (y.sum() + moe.aux_loss).backward()
        outs.append(y.numpy())
        grads.append([xt.grad.numpy()] + [p.grad.numpy() for p in moe.parameters()])
    assert outs[0].shape == (3, 5, 8)
    np.testing.assert_allclose(outs[0], outs[1], rtol=1e-5, atol=1e-6)
    for a, b in zip(*grads):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)


def test_moe_capacity_drops_tokens_and_reports_load():
    ax.manual_seed(0)
    moe = nn.MoE(4, 8, num_experts=4, top_k=1, capacity_factor=0.5)
    x = ax.tensor(np.random.default_rng(0).standard_normal((32, 4)).astype(np.float32))
    moe(x)
    assert moe.capacity(32) == 4
    assert moe.dropped >= 32 - 4 * 4
    np.testing.assert_allclose(moe.load.sum(), 1.0)
    unlimited = nn.MoE(4, 8, num_experts=4, top_k=1)
    unlimited(x)
    assert unlimited.dropped == 0 and unlimited.capacity(32) is None


def test_moe_aux_loss_values():
    ax.manual_seed(0)
    moe = nn.MoE(4, 8, num_experts=4, top_k=2, aux_loss_coef=1.0, z_loss_coef=0.0)
    with ax.no_grad():
        moe.router.weight.data[...] = 0  # uniform router: balance loss is exactly 1
    moe(ax.tensor(np.random.default_rng(0).standard_normal((16, 4)).astype(np.float32)))
    np.testing.assert_allclose(moe.aux_loss.item(), 1.0, rtol=1e-5)
    model = nn.Sequential(moe, nn.MoE(4, 8, num_experts=2, top_k=1, aux_loss_coef=0.0, z_loss_coef=1.0))
    model(ax.tensor(np.ones((2, 4), np.float32)))
    np.testing.assert_allclose(nn.moe_aux_loss(model).item(), moe.aux_loss.item() + model[1].aux_loss.item(),
                               rtol=1e-6)
    assert nn.moe_aux_loss(nn.Linear(2, 2)).item() == 0.0
    with pytest.raises(ValueError):
        nn.MoE(4, 8, num_experts=2, top_k=3)


def test_moe_trains_and_balances():
    ax.manual_seed(0)
    x, y = _regression(256, 4)
    model = nn.Sequential(nn.MoE(4, 16, num_experts=4, top_k=2), nn.Linear(4, 1))
    opt = ax.optim.Adam(model.parameters(), lr=1e-2)
    first = None
    for _ in range(60):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(ax.tensor(x)), ax.tensor(y))
        (loss + nn.moe_aux_loss(model)).backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.5 * first
    assert model[0].load.min() > 0.05  # no expert collapsed


def test_moe_exports_to_axm_and_onnx(tmp_path):
    ax.manual_seed(0)
    model = nn.Sequential(nn.Linear(6, 8), nn.MoE(8, 16, num_experts=4, top_k=2, gated=True), nn.Linear(8, 3)).eval()
    x = np.random.default_rng(0).standard_normal((5, 6)).astype(np.float32)
    with ax.no_grad():
        expected = model(ax.tensor(x)).numpy()
    path = str(tmp_path / "moe.axm")
    ax.export(model, ax.tensor(x[:2]), dynamic_batch=True).save(path)
    out = ax.load_model(path).run(x)
    out = out[0] if isinstance(out, (list, tuple)) else out
    np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-5)
    onnx_bytes = ax.onnx.export(path)
    assert len(onnx_bytes) > 0
    ort = pytest.importorskip("onnxruntime")
    sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    got = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------------- #
# hyperparameter search
# --------------------------------------------------------------------------- #
def _quadratic(trial):
    p = trial.params
    return (np.log10(p["lr"]) + 2) ** 2 + (p["x"] - 0.3) ** 2 + (0 if p["act"] == "gelu" else 0.5)


SPACE = {"lr": tune.loguniform(1e-5, 1.0), "x": tune.uniform(-1, 1), "act": tune.choice(["relu", "gelu"]),
         "const": 7}


def test_domains_sample_in_range():
    rng = np.random.default_rng(0)
    for _ in range(200):
        assert 1e-3 <= tune.loguniform(1e-3, 1e-1).sample(rng) <= 1e-1
        assert -1 <= tune.uniform(-1, 1).sample(rng) <= 1
        v = tune.randint(2, 5).sample(rng)
        assert isinstance(v, (int, np.integer)) and 2 <= v < 5
        assert tune.choice("abc").sample(rng) in "abc"


def test_random_and_tpe_runs_and_constants():
    for sampler in ("random", "tpe"):
        study = tune.run(_quadratic, SPACE, num_samples=15, sampler=sampler, seed=0, verbose=0)
        assert len(study.completed) == 15
        assert all(t.params["const"] == 7 for t in study.trials)
        assert study.best_value == min(t.value for t in study.trials)
        assert study.best_params == study.best_trial.params


def test_tpe_beats_random_on_average():
    tpe, rnd = [], []
    for seed in range(8):
        tpe.append(tune.run(_quadratic, SPACE, num_samples=40, sampler="tpe", seed=seed, verbose=0).best_value)
        rnd.append(tune.run(_quadratic, SPACE, num_samples=40, sampler="random", seed=seed, verbose=0).best_value)
    assert np.mean(tpe) < np.mean(rnd)


def test_grid_search_is_exhaustive_and_rejects_continuous():
    seen = []
    study = tune.run(lambda t: seen.append(t.params) or t.params["a"] * t.params["b"],
                     {"a": tune.grid([1, 2, 3]), "b": [10, 20]}, num_samples=100, sampler="grid", verbose=0)
    assert len(study.trials) == 6 and len({(p["a"], p["b"]) for p in seen}) == 6
    assert study.best_params == {"a": 1, "b": 10}
    with pytest.raises(ValueError, match="categorical"):
        tune.run(_quadratic, SPACE, sampler="grid", verbose=0)


def test_seeded_search_is_reproducible():
    def objective(trial):
        return float(ax.randn(3).numpy().sum()) + trial.params["x"]

    a = tune.run(objective, {"x": tune.uniform(0, 1)}, num_samples=12, seed=3, verbose=0)
    b = tune.run(objective, {"x": tune.uniform(0, 1)}, num_samples=12, seed=3, verbose=0)
    assert [t.params for t in a.trials] == [t.params for t in b.trials]
    assert [t.value for t in a.trials] == [t.value for t in b.trials]


def _curve(trial):
    # loss curve whose final value is ordered by "q"; reports every step
    q = trial.params["q"]
    for step in range(27):
        trial.report(q + 1.0 / (step + 1), step)
    return q


@pytest.mark.parametrize("scheduler", [tune.ASHA(min_steps=1, reduction_factor=3),
                                       tune.MedianStopping(warmup_steps=2, min_trials=2)])
def test_schedulers_prune_and_save_work(scheduler):
    study = tune.run(_curve, {"q": tune.uniform(0, 1)}, num_samples=30, sampler="random", scheduler=scheduler,
                     seed=0, verbose=0)
    steps = sum(len(t.intermediate) for t in study.trials)
    assert study.pruned and steps < 0.6 * 30 * 27
    full = tune.run(_curve, {"q": tune.uniform(0, 1)}, num_samples=30, sampler="random", seed=0, verbose=0)
    assert study.best_value <= sorted(t.value for t in full.completed)[2]  # the best trials survive


def test_failures_are_recorded_and_all_failed_raises():
    def flaky(trial):
        if trial.number % 2:
            raise RuntimeError("boom")
        return trial.params["x"]

    study = tune.run(flaky, {"x": tune.uniform(0, 1)}, num_samples=6, seed=0, verbose=0)
    assert len(study.failed) == 3 and "boom" in study.failed[0].error and len(study.completed) == 3
    assert "3 failed" in study.summary()
    with pytest.raises(RuntimeError, match="no trial completed"):
        tune.run(lambda t: 1 / 0, {"x": [1]}, num_samples=2, verbose=0)
    nan = tune.run(lambda t: float("nan") if t.number == 0 else 1.0, {"x": [1]}, num_samples=2, verbose=0)
    assert nan.trials[0].state == "FAILED" and nan.best_value == 1.0


def test_max_mode_dict_results_csv_and_tracker(tmp_path):
    tracker = ax.tracking.Tracker(str(tmp_path / "exp"))

    def objective(trial):
        trial.report(trial.params["x"], 0)
        return {"acc": trial.params["x"], "other": 0}

    study = tune.run(objective, {"x": tune.uniform(0, 1)}, num_samples=5, mode="max", metric="acc",
                     tracker=tracker, experiment="search", seed=1, verbose=0)
    assert study.best_value == max(t.value for t in study.trials)
    runs = tracker.list_runs("search")
    assert len(runs) == 5 and all("final_acc" in r["metrics"] and "acc" in r["metrics"] for r in runs)
    assert {r["params"]["x"] for r in runs} == {t.params["x"] for t in study.trials}
    path = study.to_csv(str(tmp_path / "s.csv"))
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert len(rows) == 5 and "param_x" in rows[0] and rows[0]["state"] == "COMPLETE"


# --------------------------------------------------------------------------- #
# Trainer: resume, lr_find, weight averaging
# --------------------------------------------------------------------------- #
def _trainer(callbacks=()):
    ax.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Dropout(0.1), nn.Linear(16, 1))
    opt = ax.optim.Adam(model.parameters(), lr=1e-2)
    sched = ax.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
    return Trainer(model, opt, nn.MSELoss(), scheduler=sched, callbacks=callbacks, verbose=0)


def test_resume_matches_an_uninterrupted_run(tmp_path):
    data = _regression()
    full = _trainer()
    full.fit(data, epochs=4, batch_size=16)

    ckpt = str(tmp_path / "state.axc")
    first = _trainer([TrainingCheckpoint(ckpt)])
    first.fit(data, epochs=2, batch_size=16)
    assert os.path.exists(ckpt)
    ax.manual_seed(123)  # a fresh process would start from another RNG state
    resumed = _trainer()
    resumed.fit(data, epochs=4, batch_size=16, resume_from=ckpt)
    for a, b in zip(_params(full.model), _params(resumed.model)):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)
    assert resumed.history.history["loss"] == pytest.approx(full.history.history["loss"])
    assert resumed.global_step == full.global_step and resumed.epoch == 3
    assert resumed.optimizer.param_groups[0]["lr"] == full.optimizer.param_groups[0]["lr"]


def test_resume_from_missing_file_starts_fresh(tmp_path):
    t = _trainer()
    t.fit(_regression(), epochs=1, resume_from=str(tmp_path / "nope.axc"))
    assert t.epoch == 0


def test_lr_find_restores_state_and_suggests_a_working_lr():
    data = _regression(256)
    t = _trainer()
    before = _params(t.model)
    lr0 = t.optimizer.param_groups[0]["lr"]
    rng = ax.random.get_rng_state() if hasattr(ax.random, "get_rng_state") else None
    res = t.lr_find(data, min_lr=1e-5, max_lr=10.0, num_steps=60)
    for a, b in zip(before, _params(t.model)):
        np.testing.assert_array_equal(a, b)
    assert t.optimizer.param_groups[0]["lr"] == lr0 and not t.optimizer.state_dict()["state"]
    if rng is not None:
        assert str(ax.random.get_rng_state()) == str(rng)
    lrs = res["lrs"]
    assert len(lrs) == len(res["losses"]) and all(b > a for a, b in zip(lrs, lrs[1:]))
    assert 1e-5 <= res["suggestion"] <= 10.0
    assert res["suggestion"] > 1e-4  # the loss does not move at the smallest rates


@pytest.mark.parametrize("mode", ["ema", "swa"])
def test_weight_averaging_callback(mode):
    data = _regression()
    cb = WeightAveraging(mode=mode, decay=0.9, start_epoch=1)
    t = _trainer([cb])
    before = t.evaluate(data)["loss"]
    t.fit(data, epochs=3, batch_size=32)
    n_expected = 2 * 4 if mode == "ema" else 2  # 128 samples / 32 = 4 steps per epoch, epochs 1 and 2
    assert int(cb.averaged.n_averaged.data) == n_expected
    for a, b in zip(_params(cb.averaged.module), _params(t.model)):
        np.testing.assert_array_equal(a, b)  # applied at the end
    assert t.evaluate(data)["loss"] < 0.8 * before
    with pytest.raises(ValueError):
        WeightAveraging(mode="polyak")


def test_weight_averaging_with_batchnorm_data():
    ax.manual_seed(0)
    x, y = _regression()
    model = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 1))
    cb = WeightAveraging(mode="swa", bn_data=(x, y))
    t = Trainer(model, ax.optim.SGD(model.parameters(), lr=0.05), nn.MSELoss(), callbacks=[cb], verbose=0)
    t.fit((x, y), epochs=2)
    with ax.no_grad():
        h = model[0](ax.tensor(x)).numpy()
    np.testing.assert_allclose(model[1].running_mean.numpy(), h.mean(0), rtol=1e-3, atol=1e-4)


# --------------------------------------------------------------------------- #
# editor autocompletion
# --------------------------------------------------------------------------- #
def _type_checking_names():
    tree = ast.parse(open(os.path.join(ROOT, "src", "axyvora", "__init__.py"), encoding="utf-8").read())
    block = next(n for n in tree.body if isinstance(n, ast.If) and getattr(n.test, "id", "") == "TYPE_CHECKING")
    return {a.asname or a.name for n in ast.walk(block) if isinstance(n, ast.ImportFrom) for a in n.names}


def test_top_level_nn_names_match_nn_all():
    public = {n for n in nn.__all__ if n[0].isupper()} - {"Parameter"}
    assert set(ax._NN_NAMES) == public
    for name in ax._NN_NAMES:
        assert getattr(ax, name) is getattr(nn, name)


def test_type_checking_block_lists_every_lazy_name():
    lazy = set(ax._LAZY_SUBPACKAGES) | set(ax._TRAIN_NAMES) | set(ax._NN_NAMES) | {"compile"}
    assert _type_checking_names() == lazy


def test_dir_includes_lazy_names():
    names = dir(ax)
    for n in ("nn", "tune", "viewer", "Linear", "MoE", "Trainer", "WeightAveraging", "compile", "tensor"):
        assert n in names
    assert names == sorted(names)


def test_import_stays_lazy():
    code = ("import sys, axyvora as ax; dir(ax); "
            "print(sorted(m for m in ('axyvora.nn', 'axyvora.tune', 'axyvora.train') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                         env={**os.environ, "PYTHONPATH": os.path.join(ROOT, "src")})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"
    assert importlib.import_module("axyvora.tune") is tune
