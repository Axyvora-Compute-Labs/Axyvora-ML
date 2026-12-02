"""JAX-style functional programming: grad, vmap, jit, hessian and pure optimizers.

* parameters are an explicit pytree (a dict of tensors), no ``nn.Module`` needed;
* ``ax.vmap(ax.grad(...))`` computes per-example gradients;
* the whole training step (forward, backward, Adam update) is compiled with
  ``ax.jit`` and replayed from a captured graph;
* ``ax.hessian`` gives exact second derivatives.
Run: python examples/09_jax_style_functional.py
"""

import time

import numpy as np

import axyvora as ax
import axyvora.optim.functional as axo
from axyvora.data import datasets

key = ax.random.key(0)
x_np, y_np = datasets.make_moons(512, noise=0.1, seed=0)
X, Y = ax.tensor(x_np), ax.tensor(y_np)


def init_params(key, sizes=(2, 64, 64, 2)):
    params = []
    for k, (m, n) in zip(ax.random.split(key, len(sizes) - 1), zip(sizes[:-1], sizes[1:])):
        params.append({"w": ax.random.normal(k, (m, n)) * np.sqrt(2.0 / m), "b": ax.zeros(n)})
    return params


def forward(params, x):
    for layer in params[:-1]:
        x = ax.tanh(x @ layer["w"] + layer["b"])
    return x @ params[-1]["w"] + params[-1]["b"]


def loss_fn(params, x, y):
    return ax.nn.functional.cross_entropy(forward(params, x), y)


params = init_params(key)
tx = axo.chain(axo.clip_by_global_norm(1.0), axo.adam(1e-2))
opt_state = tx.init(params)


def train_step(params, opt_state, x, y):
    loss, grads = ax.value_and_grad(loss_fn)(params, x, y)
    updates, opt_state = tx.update(grads, opt_state, params)
    return axo.apply_updates(params, updates), opt_state, loss


fast_step = ax.jit(train_step)

# eager vs compiled timing on identical work
p_e, s_e = params, opt_state
t0 = time.perf_counter()
for _ in range(50):
    p_e, s_e, _ = train_step(p_e, s_e, X, Y)
eager_ms = (time.perf_counter() - t0) / 50 * 1e3
p_j, s_j = params, opt_state
fast_step(p_j, s_j, X, Y)  # first call traces
t0 = time.perf_counter()
for _ in range(50):
    p_j, s_j, loss = fast_step(p_j, s_j, X, Y)
jit_ms = (time.perf_counter() - t0) / 50 * 1e3
print(f"train step: eager {eager_ms:.2f} ms, jit {jit_ms:.2f} ms ({eager_ms / jit_ms:.1f}x faster)")
np.testing.assert_allclose(p_j[0]["w"].numpy(), p_e[0]["w"].numpy(), rtol=1e-4, atol=1e-5)

params, opt_state = p_j, s_j
for _ in range(250):
    params, opt_state, loss = fast_step(params, opt_state, X, Y)
acc = (forward(params, X).argmax(-1).numpy() == y_np).mean()
print(f"after training: loss {loss.item():.4f}, accuracy {acc:.3f}")

# per-example gradients with vmap(grad(...))
per_example = ax.vmap(ax.grad(lambda p, x, y: loss_fn(p, x[None], y[None])), in_axes=(None, 0, 0))
g = per_example(params, X[:8], Y[:8])
print("per-example gradient of first layer:", g[0]["w"].shape)  # (8, 2, 64)

# exact Hessian of the loss w.r.t. the output-layer bias
H = ax.hessian(lambda b: loss_fn(params[:-1] + [{"w": params[-1]["w"], "b": b}], X, Y))(params[-1]["b"])
print("Hessian w.r.t. output bias:\n", H.numpy().round(4))
eig = np.linalg.eigvalsh(H.numpy())
assert eig.min() > -1e-6  # cross-entropy is convex in the logits' bias
assert acc > 0.97
