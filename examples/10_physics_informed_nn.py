"""Physics-informed neural network (PINN) solving a boundary-value problem.

Solve  u''(x) = -pi^2 sin(pi x)  on [0, 1]  with  u(0) = u(1) = 0
(exact solution: u(x) = sin(pi x)).  The loss penalises the differential
equation residual at collocation points, which requires *second derivatives
of the network with respect to its input* inside the training loss — i.e.
differentiating through a gradient (``create_graph=True``).
Run: python examples/10_physics_informed_nn.py
"""

import math

import numpy as np

import axyvora as ax
import axyvora.nn as nn

ax.manual_seed(0)
ax.set_default_dtype(ax.float64)  # PINNs benefit from double precision

net = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
x_col = ax.linspace(0.0, 1.0, 64).reshape(-1, 1)
x_bc = ax.tensor([[0.0], [1.0]])
forcing = -(math.pi ** 2) * ax.sin(math.pi * x_col)


def pde_loss():
    x = x_col.detach().requires_grad_()
    u = net(x)
    (du,) = ax.autograd.grad(u.sum(), x, create_graph=True)      # u'(x) for every point
    (d2u,) = ax.autograd.grad(du.sum(), x, create_graph=True)    # u''(x)
    residual = d2u - forcing
    return (residual ** 2).mean() + 10.0 * (net(x_bc) ** 2).mean()


opt = ax.optim.Adam(net.parameters(), lr=1e-2)
for step in range(1500):
    loss = pde_loss()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 300 == 0:
        print(f"adam  step {step:4d}  loss {loss.item():.3e}")

# polish with L-BFGS (common practice for PINNs)
lbfgs = ax.optim.LBFGS(net.parameters(), lr=1.0, max_iter=200, line_search_fn="strong_wolfe")


def closure():
    lbfgs.zero_grad()
    loss = pde_loss()
    loss.backward()
    return loss


lbfgs.step(closure)
print(f"lbfgs final loss {pde_loss().item():.3e}")

x_test = np.linspace(0, 1, 201)[:, None]
with ax.no_grad():
    u_pred = net(ax.tensor(x_test)).numpy()
err = np.abs(u_pred - np.sin(np.pi * x_test)).max()
print(f"max |u_pred - sin(pi x)| on [0, 1]: {err:.2e}")
ax.set_default_dtype(ax.float32)
assert err < 1e-2
