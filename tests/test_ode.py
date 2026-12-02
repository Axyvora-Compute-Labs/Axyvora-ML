"""ODE solvers: accuracy vs exact solutions and SciPy, convergence order, gradients, adjoint method."""

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora import ode

try:
    from scipy.integrate import solve_ivp
except ImportError:  # pragma: no cover
    solve_ivp = None
needs_scipy = pytest.mark.skipif(solve_ivp is None, reason="needs scipy (reference solver)")

T = np.linspace(0, 2, 9)


@pytest.mark.parametrize("method", ["dopri5", "rk4", "midpoint", "euler"])
def test_exponential_decay_and_batched_states(method):
    k = np.array([[0.5], [1.5], [3.0]])
    y0 = np.ones((3, 2))
    out = ode.odeint(lambda t, y: -ax.tensor(k) * y, y0, T, method=method, step_size=0.01).numpy()
    exact = np.exp(-k[None] * T[:, None, None]) * y0
    tol = {"dopri5": 1e-6, "rk4": 1e-8, "midpoint": 1e-4, "euler": 3e-2}[method]
    assert out.shape == (9, 3, 2)
    np.testing.assert_allclose(out, exact, atol=tol)


@needs_scipy
@pytest.mark.parametrize("system", ["lotka_volterra", "van_der_pol", "oscillator"])
def test_dopri5_matches_scipy(system):
    if system == "lotka_volterra":
        def f(t, y):
            return np.array([1.1 * y[0] - 0.4 * y[0] * y[1], 0.1 * y[0] * y[1] - 0.4 * y[1]])
        y0, ts = np.array([10.0, 5.0]), np.linspace(0, 15, 31)
    elif system == "van_der_pol":
        def f(t, y):
            return np.array([y[1], (1 - y[0] ** 2) * y[1] - y[0]])
        y0, ts = np.array([2.0, 0.0]), np.linspace(0, 10, 21)
    else:
        def f(t, y):
            return np.array([y[1], -4.0 * y[0] - 0.1 * y[1] + np.sin(t)])
        y0, ts = np.array([1.0, 0.0]), np.linspace(0, 8, 17)

    def fa(t, y):
        return ax.tensor(f(t, y.numpy()))

    ours = ode.odeint(fa, y0, ts, rtol=1e-9, atol=1e-11).numpy()
    ref = solve_ivp(f, (ts[0], ts[-1]), y0, t_eval=ts, method="DOP853", rtol=1e-12, atol=1e-12).y.T
    np.testing.assert_allclose(ours, ref, rtol=1e-6, atol=1e-7)


def test_fixed_step_convergence_orders():
    exact = np.exp(-2.0)

    def err(method, h):
        y = ode.odeint(lambda t, y: -y, np.array([1.0]), [0.0, 2.0], method=method, step_size=h).numpy()[-1, 0]
        return abs(y - exact)

    for method, order in (("euler", 1), ("midpoint", 2), ("rk4", 4)):
        ratio = err(method, 0.02) / err(method, 0.01)
        assert abs(np.log2(ratio) - order) < 0.15, (method, ratio)


def test_tolerances_control_the_error():
    errs = []
    for rtol in (1e-3, 1e-6, 1e-9):
        y = ode.odeint(lambda t, y: ax.cos(t * y), np.array([1.0]), [0.0, 10.0], rtol=rtol, atol=rtol * 1e-2)
        ref = ode.odeint(lambda t, y: ax.cos(t * y), np.array([1.0]), [0.0, 10.0], rtol=1e-12, atol=1e-14)
        errs.append(abs(y.numpy()[-1, 0] - ref.numpy()[-1, 0]))
    assert errs[0] > errs[1] > errs[2] and errs[2] < 1e-7


def test_backward_integration_and_errors():
    y = ode.odeint(lambda t, y: -y, np.array([np.exp(-2.0)]), [2.0, 0.0]).numpy()
    np.testing.assert_allclose(y[-1], [1.0], rtol=1e-6)
    with pytest.raises(ValueError, match="monotonic"):
        ode.odeint(lambda t, y: y, [1.0], [0.0, 1.0, 0.5])
    with pytest.raises(ValueError, match="method"):
        ode.odeint(lambda t, y: y, [1.0], [0.0, 1.0], method="lsoda")
    with pytest.raises(ValueError, match="shape"):
        ode.odeint(lambda t, y: ax.tensor([1.0, 2.0]), [1.0], [0.0, 1.0])
    with pytest.raises(RuntimeError, match="max_steps"):
        ode.odeint(lambda t, y: -y, [1.0], [0.0, 100.0], max_steps=5)


@pytest.mark.parametrize("method", ["dopri5", "rk4"])
def test_gradients_match_analytic_sensitivities(method):
    k = ax.tensor(np.array([0.7]), requires_grad=True)
    y0 = ax.tensor(np.array([2.0]), requires_grad=True)
    yT = ode.odeint(lambda t, y: -k * y, y0, [0.0, 1.5], method=method, step_size=0.01, rtol=1e-10,
                    atol=1e-12)[-1]
    yT.sum().backward()
    # y(T) = y0 exp(-kT):  dy/dk = -T y0 exp(-kT),  dy/dy0 = exp(-kT)
    np.testing.assert_allclose(k.grad.numpy(), [-1.5 * 2.0 * np.exp(-1.05)], rtol=1e-6)
    np.testing.assert_allclose(y0.grad.numpy(), [np.exp(-1.05)], rtol=1e-6)


def test_adjoint_gradients_match_backpropagation():
    ax.manual_seed(0)
    net = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 2))
    for p in net.parameters():
        p.data = p.data.astype(np.float64)

    def f(t, y):
        return net(y)

    y0 = np.random.default_rng(0).standard_normal((4, 2))
    ts = np.linspace(0, 1, 5)
    target = np.random.default_rng(1).standard_normal((5, 4, 2))
    opts = {"rtol": 1e-10, "atol": 1e-12}

    y0a = ax.tensor(y0, requires_grad=True)
    loss = ((ode.odeint(f, y0a, ts, **opts) - ax.tensor(target)) ** 2).sum()
    loss.backward()
    direct = [p.grad.numpy().copy() for p in net.parameters()] + [y0a.grad.numpy().copy()]
    net.zero_grad()
    y0b = ax.tensor(y0, requires_grad=True)
    sol = ode.odeint_adjoint(f, y0b, ts, params=list(net.parameters()), **opts)
    np.testing.assert_allclose(sol.numpy(), ode.odeint(f, y0, ts, **opts).numpy(), rtol=1e-12)
    ((sol - ax.tensor(target)) ** 2).sum().backward()
    adjoint = [p.grad.numpy() for p in net.parameters()] + [y0b.grad.numpy()]
    for d, a in zip(direct, adjoint):
        np.testing.assert_allclose(a, d, rtol=1e-5, atol=1e-7)


def test_parameter_estimation_of_a_damped_oscillator():
    """Recover damping and stiffness of x'' + c x' + k x = 0 from noisy observations."""
    true_c, true_k = 0.3, 2.0
    ts = np.linspace(0, 6, 25)
    obs = ode.odeint(lambda t, y: ax.tensor([[0.0, 1.0], [-true_k, -true_c]]) @ y, np.array([1.0, 0.0]), ts,
                     rtol=1e-9).numpy()
    obs = obs + np.random.default_rng(0).normal(0, 0.01, obs.shape)
    c = ax.tensor(np.array(1.0), requires_grad=True)
    k = ax.tensor(np.array(1.0), requires_grad=True)
    opt = ax.optim.Adam([c, k], lr=0.05)

    def f(t, y):
        return ax.stack([y[1], -k * y[0] - c * y[1]])

    for _ in range(150):
        loss = ((ode.odeint(f, np.array([1.0, 0.0]), ts, method="rk4", step_size=0.05) - ax.tensor(obs)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert abs(float(c.item()) - true_c) < 0.05 and abs(float(k.item()) - true_k) < 0.05
