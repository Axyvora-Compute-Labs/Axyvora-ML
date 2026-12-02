"""Optimizers, schedulers and functional optimizers."""

import math

import numpy as np
import pytest

import axyvora as ax
import axyvora.optim.functional as axo
from axyvora import optim


def quad_problem(seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((6, 3))
    b = rng.standard_normal(6)
    w = ax.Parameter(np.zeros(3))
    return A, b, w


ALL = [
    (optim.SGD, dict(lr=0.05)),
    (optim.SGD, dict(lr=0.05, momentum=0.9, nesterov=True)),
    (optim.Adam, dict(lr=0.05)),
    (optim.Adam, dict(lr=0.05, amsgrad=True, weight_decay=1e-4)),
    (optim.AdamW, dict(lr=0.05)),
    (optim.Adamax, dict(lr=0.05)),
    (optim.NAdam, dict(lr=0.05)),
    (optim.RAdam, dict(lr=0.05)),
    (optim.RMSprop, dict(lr=0.01, momentum=0.5, centered=True)),
    (optim.Adagrad, dict(lr=0.3)),
    (optim.Adadelta, dict(lr=5.0)),
    (optim.Lion, dict(lr=0.01)),
]


@pytest.mark.parametrize("cls,kw", ALL, ids=[f"{c.__name__}{i}" for i, (c, _) in enumerate(ALL)])
def test_optimizers_reduce_loss(cls, kw):
    A, b, w = quad_problem()
    At, bt = ax.tensor(A), ax.tensor(b)
    opt = cls([w], **kw)
    first = None
    for _ in range(300):
        loss = ((At @ w - bt) ** 2).mean()
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.6 * first


def test_sgd_and_adam_first_steps_match_formulas():
    w = ax.Parameter(np.array([1.0, -2.0]))
    g = np.array([0.5, -1.5])
    opt = optim.SGD([w], lr=0.1, momentum=0.9)
    for step in range(2):
        w.grad = ax.tensor(g)
        opt.step()
    # buf1 = g, buf2 = 0.9 g + g
    np.testing.assert_allclose(w.numpy(), np.array([1.0, -2.0]) - 0.1 * g - 0.1 * 1.9 * g)
    w2 = ax.Parameter(np.array([1.0, -2.0]))
    adam = optim.Adam([w2], lr=0.01)
    w2.grad = ax.tensor(g)
    adam.step()
    # first Adam step moves each coordinate by ~lr * sign(g)
    np.testing.assert_allclose(w2.numpy(), np.array([1.0, -2.0]) - 0.01 * np.sign(g), rtol=1e-6)


def test_optimizer_state_dict_resume_is_exact():
    A, b, w1 = quad_problem(1)
    w2 = ax.Parameter(w1.numpy().copy())
    At, bt = ax.tensor(A), ax.tensor(b)
    o1 = optim.Adam([w1], lr=0.01)
    o2 = optim.Adam([w2], lr=0.01)

    def step(w, o):
        loss = ((At @ w - bt) ** 2).mean()
        o.zero_grad()
        loss.backward()
        o.step()

    for _ in range(5):
        step(w1, o1)
        step(w2, o2)
    sd = o1.state_dict()
    o3 = optim.Adam([w2], lr=0.5)
    o3.load_state_dict(sd)
    assert o3.param_groups[0]["lr"] == 0.01
    for _ in range(3):
        step(w1, o1)
        step(w2, o3)
    np.testing.assert_allclose(w1.numpy(), w2.numpy())


def test_param_groups_and_errors():
    a, b = ax.Parameter(ax.ones(2)), ax.Parameter(ax.ones(2))
    opt = optim.SGD([{"params": [a]}, {"params": [b], "lr": 1.0}], lr=0.1)
    a.grad, b.grad = ax.ones(2), ax.ones(2)
    opt.step()
    np.testing.assert_allclose(a.numpy(), [0.9, 0.9])
    np.testing.assert_allclose(b.numpy(), [0.0, 0.0])
    with pytest.raises(ValueError):
        optim.SGD([], lr=0.1)
    with pytest.raises(ValueError):
        optim.SGD([a], lr=-1)


def test_lbfgs_rosenbrock():
    xy = ax.Parameter(np.array([-1.5, 2.0]))
    opt = optim.LBFGS([xy], lr=1.0, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        x, y = xy[0], xy[1]
        loss = (1 - x) ** 2 + 100 * (y - x * x) ** 2
        loss.backward()
        return loss

    for _ in range(5):
        opt.step(closure)
    np.testing.assert_allclose(xy.numpy(), [1.0, 1.0], atol=1e-4)


def test_lbfgs_without_line_search_least_squares():
    A, b, w = quad_problem(2)
    At, bt = ax.tensor(A), ax.tensor(b)
    opt = optim.LBFGS([w], lr=0.5, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = ((At @ w - bt) ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    np.testing.assert_allclose(w.numpy(), np.linalg.lstsq(A, b, rcond=None)[0], atol=1e-3)


def test_schedulers():
    p = ax.Parameter(ax.ones(1))
    mk = lambda: optim.SGD([p], lr=1.0)
    s = optim.lr_scheduler.StepLR(mk(), step_size=2, gamma=0.5)
    lrs = []
    for _ in range(5):
        lrs.append(s.get_last_lr()[0])
        s.step()
    assert lrs == [1.0, 1.0, 0.5, 0.5, 0.25]
    o = mk()
    c = optim.lr_scheduler.CosineAnnealingLR(o, T_max=10, eta_min=0.0)
    for _ in range(10):
        c.step()
    assert o.param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-12)
    o = mk()
    w = optim.lr_scheduler.WarmupCosineLR(o, warmup_steps=4, total_steps=12)
    vals = []
    for _ in range(12):
        vals.append(o.param_groups[0]["lr"])
        w.step()
    assert vals[0] == 0.25 and vals[3] == 1.0 and vals[-1] < 0.1
    o = mk()
    oc = optim.lr_scheduler.OneCycleLR(o, max_lr=1.0, total_steps=10)
    peak = 0
    for _ in range(9):
        oc.step()
        peak = max(peak, o.param_groups[0]["lr"])
    assert peak == pytest.approx(1.0, rel=1e-6) and o.param_groups[0]["lr"] < 1e-3
    o = mk()
    r = optim.lr_scheduler.ReduceLROnPlateau(o, patience=1, factor=0.5)
    for v in [1.0, 1.0, 1.0, 1.0]:
        r.step(v)
    assert o.param_groups[0]["lr"] == 0.5
    o = mk()
    lam = optim.lr_scheduler.LambdaLR(o, lambda e: 1.0 / (e + 1))
    lam.step()
    assert o.param_groups[0]["lr"] == 0.5
    sd = lam.state_dict()
    assert "lr_lambdas" not in sd and sd["last_epoch"] == 1


def test_functional_adam_matches_stateful_adam():
    A, b, w = quad_problem(3)
    At, bt = ax.tensor(A), ax.tensor(b)
    params = {"w": ax.tensor(np.zeros(3))}
    tx = axo.adam(0.05)
    state = tx.init(params)
    opt = optim.Adam([w], lr=0.05)
    loss_fn = lambda p: ((At @ p["w"] - bt) ** 2).mean()
    for _ in range(20):
        g = ax.grad(loss_fn)(params)
        updates, state = tx.update(g, state, params)
        params = axo.apply_updates(params, updates)
        loss = ((At @ w - bt) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    np.testing.assert_allclose(params["w"].numpy(), w.numpy(), rtol=1e-6, atol=1e-8)


def test_functional_chain_and_schedules():
    params = {"w": ax.ones(3), "b": ax.zeros(1)}
    sched = axo.warmup_cosine_decay_schedule(0.0, 0.1, 5, 50)
    tx = axo.chain(axo.clip_by_global_norm(1.0), axo.adamw(sched, weight_decay=1e-2))
    state = tx.init(params)
    grads = {"w": ax.ones(3) * 100, "b": ax.ones(1)}
    updates, state = tx.update(grads, state, params)
    assert set(updates) == {"w", "b"}
    assert float(axo.global_norm(updates).item()) < 1.0
    assert math.isclose(float(sched(ax.tensor(5)).item()), 0.1, rel_tol=1e-6)
    sgd = axo.sgd(0.1, momentum=0.9)
    st = sgd.init(params)
    u, st = sgd.update(grads, st)
    np.testing.assert_allclose(u["b"].numpy(), [-0.1])
