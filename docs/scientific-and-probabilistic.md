# Probabilistic modelling, ODE solvers and `vmap`

## `ax.distributions`

`Normal`, `LogNormal`, `Uniform`, `Exponential`, `Laplace`, `Bernoulli`, `Categorical`, `MultivariateNormal`
and `Independent`, with `sample`, `rsample` (reparameterised, differentiable), `log_prob`, `prob`, `entropy`,
`mean`, `variance`, `cdf` (where defined) and `kl_divergence` for every matching pair (extend with
`register_kl`). Shapes follow `torch.distributions` (`batch_shape`, `event_shape`); sampling takes an optional
functional PRNG key (`sample((8,), key=ax.random.key(0))`).

```python
from axyvora import distributions as D

q = D.Normal(mu, ax.exp(0.5 * logvar))
z = q.rsample()                                              # gradients flow to mu and logvar
elbo = D.Bernoulli(logits=decoder(z)).log_prob(x).sum(-1) - D.kl_divergence(q, D.Normal(0.0, 1.0)).sum(-1)
```

All densities, entropies, CDFs, moments and KL divergences are tested against `torch.distributions` (relative
error ≤ 1e-8 in float64), as are the gradients of `log_prob`. Examples: VAE (`examples/23_vae.py`), policy
gradients (`tests/test_distributions.py`). Not implemented: Gamma, Beta, Dirichlet, Poisson, mixture models and
normalising-flow transforms.

## `ax.ode`: differentiable ODE solvers

```python
from axyvora import ode

ys = ode.odeint(func, y0, t)                           # dopri5 (adaptive), rk4, midpoint, euler
ys = ode.odeint_adjoint(func, y0, t, params=list(net.parameters()))   # constant-memory gradients
```

* `dopri5`: Dormand–Prince 5(4), error control with `rtol`/`atol`, Hairer's initial step, exact stops at the
  requested times; agrees with SciPy's `solve_ivp(DOP853)` to 1e-6 on Lotka–Volterra, van der Pol and a
  forced oscillator. Fixed-step methods show their theoretical orders (1, 2, 4) in the tests.
* `odeint` gradients come from back-propagating through the solver steps; `odeint_adjoint` integrates the
  adjoint ODE backwards (Chen et al., 2018) and matches direct back-propagation to 1e-5.
* Limitations: explicit methods only — stiff problems need tiny steps (a `RuntimeError` reports step-size
  underflow / `max_steps`); no event detection; no second-order gradients through the adjoint.

## Batched `vmap`

`ax.vmap(f, in_axes, out_axes)` traces `f` on one example and replays the graph on the whole batch with
batching rules (element-wise ops, reductions, softmax, `MatMul`/`Linear`, shape ops, indexing, gathers and
scatters, convolutions and pooling). An op without a rule runs once per example inside the otherwise batched
graph. If `f` cannot be traced — Python control flow on tensor values, non-tensor outputs — or `vmap` is used
inside `jit`, it falls back to a loop over examples (`method="loop"` forces it). Results equal the loop's and
are differentiable.

Measured on an Apple M-series laptop, per-example gradients `vmap(grad(loss), (None, 0, 0))`: MLP
32→64→10, batch 128: 1.4 ms batched vs 40.1 ms loop (28×); small CNN, batch 64: 3.9 ms vs 25.4 ms (6.4×).
Per-example derivatives of a PINN's network over 1000 collocation points: 208× faster than the loop
(`examples/24_scientific_ml.py`).
