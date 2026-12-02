"""Scientific ML: differentiable ODE solvers, the adjoint method and batched derivatives.

1. system identification: recover the damping and stiffness of an oscillator
   x'' + c x' + k x = 0 from noisy observations by gradient descent through ``ax.ode.odeint``;
2. neural ODE: learn unknown dynamics (a damped spiral) with ``odeint_adjoint`` (constant memory);
3. PINN-style derivatives: du/dx for 1000 collocation points in one call with
   ``ax.vmap(ax.grad(u))`` (batched, not a Python loop).
Run: python examples/24_scientific_ml.py

Expected output (Apple M-series laptop, ~25 s):
    identified c=0.30 (true 0.30), k=2.00 (true 2.00)
    neural ODE trajectory error: 2.418 -> 0.122
    vmap derivatives match finite differences: max error 8.3e-06; batched vmap 208x faster than a loop
"""

import time

import numpy as np

import axyvora as ax
import axyvora.nn as nn
from axyvora import ode

rng = np.random.default_rng(0)

# 1. system identification ---------------------------------------------------- #
true_c, true_k = 0.3, 2.0
ts = np.linspace(0, 6, 30)
A = np.array([[0.0, 1.0], [-true_k, -true_c]])
obs = ode.odeint(lambda t, y: ax.tensor(A) @ y, np.array([1.0, 0.0]), ts, rtol=1e-9).numpy()
obs += rng.normal(0, 0.01, obs.shape)
c = ax.tensor(np.array(1.0), requires_grad=True)
k = ax.tensor(np.array(1.0), requires_grad=True)
opt = ax.optim.Adam([c, k], lr=0.05)
for _ in range(200):
    pred = ode.odeint(lambda t, y: ax.stack([y[1], -k * y[0] - c * y[1]]), np.array([1.0, 0.0]), ts,
                      method="rk4", step_size=0.05)
    loss = ((pred - ax.tensor(obs)) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
print(f"identified c={float(c.item()):.2f} (true {true_c}), k={float(k.item()):.2f} (true {true_k})")
assert abs(float(c.item()) - true_c) < 0.05 and abs(float(k.item()) - true_k) < 0.05

# 2. neural ODE with the adjoint method --------------------------------------- #
true_A = np.array([[-0.1, 2.0], [-2.0, -0.1]])
t_obs = np.linspace(0, 2, 20)
target = ode.odeint(lambda t, y: y @ ax.tensor(true_A.T), np.array([[2.0, 0.0]]), t_obs, rtol=1e-8).numpy()
ax.manual_seed(0)
net = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 2))
for p in net.parameters():
    p.data = p.data.astype(np.float64)
opt = ax.optim.Adam(net.parameters(), lr=1e-2)


def f(t, y):
    return net(y)


errors = []
for _ in range(150):
    sol = ode.odeint_adjoint(f, np.array([[2.0, 0.0]]), t_obs, params=list(net.parameters()), rtol=1e-5,
                             atol=1e-7)
    loss = ((sol - ax.tensor(target)) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    errors.append(float(loss.item()) ** 0.5)
print(f"neural ODE trajectory error: {errors[0]:.3f} -> {errors[-1]:.3f}")
assert errors[-1] < 0.3 * errors[0]

# 3. batched derivatives for physics-informed training ------------------------ #
ax.manual_seed(1)
u_net = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 1))


def u(x):
    return u_net(x[None])[0, 0]


xs = ax.tensor(np.linspace(-1, 1, 1000, dtype=np.float32)[:, None])
du = ax.vmap(ax.grad(u))(xs)
t0 = time.perf_counter()
du = ax.vmap(ax.grad(u))(xs)
t_batched = time.perf_counter() - t0
t0 = time.perf_counter()
ax.vmap(ax.grad(u), method="loop")(xs)
t_loop = time.perf_counter() - t0
eps = 1e-2
with ax.no_grad():
    fd = (u_net(xs + eps) - u_net(xs - eps)).numpy() / (2 * eps)
err = float(np.abs(du.numpy() - fd).max())
print(f"vmap derivatives match finite differences: max error {err:.1e}; "
      f"batched vmap {t_loop / t_batched:.0f}x faster than a loop")
assert err < 1e-3
