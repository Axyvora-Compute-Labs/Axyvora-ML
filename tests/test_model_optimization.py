"""Milestone 4: knowledge distillation, pruning / structured sparsity, neural architecture search and
parallel hyperparameter trials."""

import threading

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora import distill, nas, prune, tune
from axyvora.data import datasets


@pytest.fixture(scope="module")
def digits():
    x, y = datasets.make_digits(2000, seed=0)
    return x.reshape(len(x), -1).astype(np.float32), y.astype(np.int64)


def _acc(m, x, y):
    m.eval()
    with ax.no_grad():
        return float((m(ax.tensor(x)).numpy().argmax(1) == y).mean())


# --------------------------------------------------------------------------- #
# distillation
# --------------------------------------------------------------------------- #
def test_kd_loss_matches_definition_and_torch():
    rng = np.random.default_rng(0)
    s, t = rng.standard_normal((6, 5)), rng.standard_normal((6, 5))
    T = 3.0

    def softmax(z):
        e = np.exp(z - z.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)

    p, q = softmax(t / T), softmax(s / T)
    ref = (p * (np.log(p) - np.log(q))).sum(-1).mean() * T * T
    np.testing.assert_allclose(distill.kd_loss(ax.tensor(s), ax.tensor(t), T).item(), ref, rtol=1e-10)
    torch = pytest.importorskip("torch")
    tl = torch.nn.functional.kl_div(torch.log_softmax(torch.tensor(s) / T, -1),
                                    torch.log_softmax(torch.tensor(t) / T, -1),
                                    reduction="batchmean", log_target=True) * T * T
    np.testing.assert_allclose(ref, tl.item(), rtol=1e-10)
    assert distill.kd_loss(ax.tensor(t), ax.tensor(t)).item() == pytest.approx(0.0, abs=1e-12)


def test_distillation_trains_student_and_freezes_teacher(digits):
    x, y = digits
    ax.manual_seed(0)
    teacher = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
    ax.Trainer(teacher, ax.optim.AdamW(teacher.parameters(), lr=1e-3), nn.CrossEntropyLoss(),
               verbose=0).fit((x[:1500], y[:1500]), epochs=8)
    t_before = [p.numpy().copy() for p in teacher.parameters()]
    ax.manual_seed(1)
    student = nn.Sequential(nn.Linear(256, 32), nn.ReLU(), nn.Linear(32, 10))
    kd = distill.Distiller(student, teacher, temperature=4.0, alpha=0.0,
                           features=[("1", "1", nn.Linear(32, 256))], feature_weight=0.1)
    trainer = distill.DistillationTrainer(kd, ax.optim.AdamW(kd.parameters(), lr=2e-3), verbose=0)
    trainer.fit((x[:1500], np.zeros(1500, np.int64)), epochs=10)  # labels unused with alpha=0
    assert _acc(student, x[1500:], y[1500:]) > 0.6  # learned from the teacher alone
    assert {"kd", "feat:1"} <= set(kd.last)
    for a, p in zip(t_before, teacher.parameters()):
        np.testing.assert_array_equal(a, p.numpy())
    assert all(not n.startswith("teacher") for n, _ in kd.named_parameters())
    with pytest.raises(ValueError, match="labels"):
        distill.Distiller(student, teacher, alpha=0.5).loss([ax.tensor(x[:2])], None)


# --------------------------------------------------------------------------- #
# pruning
# --------------------------------------------------------------------------- #
def test_magnitude_pruning_layer_and_global():
    ax.manual_seed(0)
    m = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    masks = prune.magnitude(m, 0.75)
    for _, p in prune.prunable_parameters(m):
        assert (p.numpy() == 0).mean() == pytest.approx(0.75, abs=0.01)
    ax.manual_seed(0)
    g = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    g[2].weight.data *= 100  # global scope prunes the small layer first
    prune.magnitude(g, 0.5, scope="global")
    rep = prune.sparsity_report(g)
    assert rep["overall"] == pytest.approx(0.5, abs=0.01) and rep["0.weight"] > rep["2.weight"]
    # masks survive optimizer steps when re-applied
    opt = ax.optim.SGD(m.parameters(), lr=0.1)
    m(ax.ones((2, 16))).sum().backward()
    opt.step()
    masks.apply()
    assert prune.sparsity_report(m)["overall"] >= 0.74


def test_n_m_sparsity_pattern():
    ax.manual_seed(0)
    m = nn.Sequential(nn.Linear(16, 8), nn.Conv2d(3, 4, 2))
    prune.n_m_sparsity(m, 2, 4)
    w = m[0].weight.numpy().reshape(8, -1, 4)
    assert ((w != 0).sum(-1) == 2).all()
    w2 = m[1].weight.numpy().reshape(4, -1, 4)
    assert ((w2 != 0).sum(-1) <= 2).all()


def test_gradual_pruning_reaches_target(digits):
    x, y = digits
    ax.manual_seed(0)
    m = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 10))
    cb = prune.GradualPruning(0.9, start_epoch=0, end_epoch=4, every_n_steps=10)
    ax.Trainer(m, ax.optim.AdamW(m.parameters(), lr=2e-3), nn.CrossEntropyLoss(), callbacks=[cb],
               verbose=0).fit((x[:1500], y[:1500]), epochs=5)
    assert prune.sparsity_report(m)["overall"] == pytest.approx(0.9, abs=0.01)
    assert [s for _, s in cb.history] == sorted(s for _, s in cb.history)  # monotone schedule
    assert _acc(m, x[1500:], y[1500:]) > 0.6
    assert cb.amount(2.0) == pytest.approx(0.9 * (1 - 0.5 ** 3))


def test_structured_channel_pruning_is_smaller_faster_and_exact_on_kept_channels(digits):
    x, y = digits
    xi = x.reshape(-1, 1, 16, 16)
    ax.manual_seed(0)
    cnn = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Flatten(), nn.Linear(64 * 16, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 10)).eval()
    small = prune.prune_channels(cnn, 0.5, example_input=xi[:1]).eval()
    assert small[0].weight.shape[0] == 16 and small[4].weight.shape == (32, 16, 3, 3)
    assert small[9].weight.shape == (64, 32 * 16) and small[12].weight.shape == (10, 64)
    assert nas.count_parameters(small) < 0.3 * nas.count_parameters(cnn)
    with ax.no_grad():
        assert small(ax.tensor(xi[:4])).shape == (4, 10)
    # with amount=0 the pruned copy is the same function
    same = prune.prune_channels(cnn, 0.0, example_input=xi[:1]).eval()
    with ax.no_grad():
        np.testing.assert_allclose(same(ax.tensor(xi[:8])).numpy(), cnn(ax.tensor(xi[:8])).numpy(),
                                   rtol=1e-5, atol=1e-5)
    lat = [nas.measure_latency(m, xi[:128], repeat=5) for m in (cnn, small)]
    assert lat[1] < lat[0]
    with pytest.raises(ValueError, match="example_input"):
        prune.prune_channels(cnn, 0.5)


# --------------------------------------------------------------------------- #
# NAS
# --------------------------------------------------------------------------- #
def _build(p):
    layers, d = [], 256
    for _ in range(p["depth"]):
        layers += [nn.Linear(d, p["width"]), nn.ReLU()]
        d = p["width"]
    return nn.Sequential(*layers, nn.Linear(d, 10))


def test_standalone_search_with_constraints_and_pareto(digits):
    x, y = digits

    def train_eval(model, trial):
        ax.Trainer(model, ax.optim.AdamW(model.parameters(), lr=2e-3), nn.CrossEntropyLoss(),
                   verbose=0).fit((x[:1500], y[:1500]), epochs=2)
        return _acc(model, x[1500:], y[1500:])

    space = {"depth": tune.randint(1, 4), "width": tune.choice([8, 32, 128])}
    res = nas.search(_build, space, train_eval, num_samples=12, example_input=x[:1], max_params=30_000)
    done = res.study.completed
    assert done and all(t.metrics["params"] <= 30_000 for t in done)
    rejected = [t for t in res.study.pruned if t.error and "max_params" in t.error]
    assert all(nas.count_parameters(_build(t.params)) > 30_000 for t in rejected)
    front = res.pareto(("accuracy", "max"), ("latency_ms", "min"))
    assert front and res.study.best_trial in front
    for a in front:  # nothing on the front is dominated
        assert not any(b.value >= a.value and b.metrics["latency_ms"] < a.metrics["latency_ms"] and b is not a and
                       b.value > a.value for b in done)


def test_one_shot_supernet_subnets_are_exact_and_searchable(digits):
    x, y = digits
    ax.manual_seed(0)
    sup = nas.ElasticMLP(256, 10, max_width=64, max_depth=3)
    hist = nas.train_supernet(sup, (x[:1500], y[:1500]), epochs=4)
    assert hist[-1] < hist[0]

    def evaluate(forward):
        return float((forward(x[1500:]).numpy().argmax(1) == y[1500:]).mean())

    res = nas.search_subnets(sup, evaluate, num_samples=25, max_params=10_000)
    assert res.params <= 10_000 and all(n <= 10_000 for _, _, n in res.table)
    sub = sup.extract(res.config)
    assert nas.count_parameters(sub) == sup.subnet_parameters(res.config)
    with ax.no_grad():
        np.testing.assert_allclose(sub(ax.tensor(x[:16])).numpy(), sup(ax.tensor(x[:16]), res.config).numpy(),
                                   rtol=1e-6, atol=1e-6)
    assert evaluate(lambda xx: sup(ax.tensor(xx), sup.largest())) > 0.5


# --------------------------------------------------------------------------- #
# hyperparameter search additions
# --------------------------------------------------------------------------- #
def test_evolution_sampler_improves_over_its_random_start():
    def f(t):
        return (t.params["a"] - 0.3) ** 2 + (t.params["b"] - 7) ** 2 / 50 + (0 if t.params["c"] == "x" else 0.5)

    space = {"a": tune.uniform(-1, 1), "b": tune.randint(0, 20), "c": ["x", "y", "z"]}
    evo = [tune.run(f, space, num_samples=60, sampler=tune.EvolutionSampler(population=12), seed=s,
                    verbose=0).best_value for s in range(6)]
    rnd = [tune.run(f, space, num_samples=60, sampler="random", seed=s, verbose=0).best_value for s in range(6)]
    assert np.mean(evo) < np.mean(rnd)


def test_parallel_trials_overlap_and_record_metrics():
    # Every trial waits at a barrier that opens only when n_jobs trials are inside the objective at once,
    # so the overlap is observed directly. A wall-clock bound (8 sleeps of 50 ms under 0.28 s) failed on a
    # busy macOS runner at 0.283 s, while the same run takes 107-112 ms on a quiet machine.
    n_jobs = 4
    together = threading.Barrier(n_jobs, timeout=30)

    def slow(trial):
        together.wait()
        return {"objective": trial.params["x"], "aux": 2 * trial.params["x"]}

    study = tune.run(slow, {"x": tune.uniform(0, 1)}, num_samples=8, sampler="random", n_jobs=n_jobs, seed=0,
                     verbose=0)
    assert len(study.completed) == 8 and not study.failed
    assert [t.number for t in study.trials] == list(range(8))
    assert all(t.metrics["aux"] == pytest.approx(2 * t.value) for t in study.trials)
    assert "metric_aux" in study.to_rows()[0]
