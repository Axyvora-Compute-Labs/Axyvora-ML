# Function transforms (JAX style)

Transforms take functions and return functions. They accept **pytrees** (nested lists, tuples, dicts and
namedtuples of tensors) and compose freely.

## Gradients

```python
import axyvora as ax

def loss(params, x, y):
    pred = x @ params["w"] + params["b"]
    return ((pred - y) ** 2).mean()

grads = ax.grad(loss)(params, x, y)                       # same structure as params
(value, aux), grads = ax.value_and_grad(f, has_aux=True)(params)
g_params, g_x = ax.grad(loss, argnums=(0, 1))(params, x, y)
d2 = ax.grad(ax.grad(lambda t: ax.sin(t)))(1.0)           # nested: -sin(1)
```

`grad` requires a scalar output and floating-point inputs. Use `create_graph=True` when the gradient must stay
differentiable with respect to *other* tensors (e.g. a WGAN-GP penalty back-propagated into parameters).

## Jacobians, Hessians, JVPs and VJPs

```python
J = ax.jacrev(f)(x)            # shape out.shape + x.shape
H = ax.hessian(scalar_f)(x)    # shape x.shape + x.shape
out, tangent = ax.jvp(f, (x,), (v,))        # forward-mode product J @ v
out, vjp_fn = ax.vjp(f, x); (ct,) = vjp_fn(u)   # u @ J
```

`jvp` is computed with the "double-VJP" trick on top of reverse mode, and `jacfwd` currently shares
`jacrev`'s implementation (identical results).

## vmap

```python
per_example_grads = ax.vmap(ax.grad(loss), in_axes=(None, 0, 0))(params, xs, ys)
```

`in_axes` gives the mapped axis per argument (`None` = broadcast), `out_axes` where to stack results.
`vmap` traces the function on one example and replays the graph on the whole batch with batching rules. A
function it cannot trace runs in a loop over the examples, with the same results.
[Batched `vmap`](scientific-and-probabilistic.md#batched-vmap) lists the rules and measures the difference.

## jit

```python
@ax.jit
def train_step(params, opt_state, x, y): ...
```

The first call for a given **signature** (pytree structure, shapes and dtypes of tensors, values of
non-tensor arguments, and train/eval mode for modules) traces the function into a graph of primitive ops;
subsequent calls replay the graph without Python-level model code or autograd bookkeeping.

Rules, enforced with clear errors:

* **Python control flow on traced values** (`if x.sum() > 0:`, `while err > tol:`) works through guards:
  every value Python reads while tracing is recorded, and the graph replays only while those values
  repeat. Each new outcome traces its own graph; after `max_specializations` (8) of them the call runs
  eagerly, with a warning. `ax.where` keeps a single graph. `ax.export` cannot fall back on Python, so it
  raises `ConcretizationError` for such code.
* **No side effects**: in-place updates, `.backward()` and `optimizer.step()` raise `TracingError`.
  Use `ax.value_and_grad` and `axyvora.optim.functional` inside compiled functions.
* Tensors captured from closures or modules (e.g. parameters) are read **live** on every call, so
  weight updates are picked up without re-tracing.
* Randomness inside the function (dropout, `ax.random.*`) is re-sampled on every replay.
* If grad mode is on and captured parameters require grad, the call falls back to eager execution (with a
  warning) so `loss.backward()` keeps working. Wrap inference in `ax.no_grad()` to use the compiled path.

Use `static_argnums` to treat arguments as compile-time constants, `.get_graph(*args)` to inspect the
captured graph and `.clear_cache()` to drop compiled versions.

`jit` helps most when per-op Python overhead dominates (small tensors). For large matrix multiplies the
NumPy kernels dominate and the gain is modest. For a 12-layer d=64 Transformer encoder (batch 16x32,
dropout 0.1), a training step through `ax.jit(ax.func.value_and_grad(loss))` took 34 ms against 41 ms
with eager autograd (1.21-1.22x), after a first call of 123-132 ms that traces the graph
(`python benchmarks/features.py --only jit`; an arm64 Mac in Low Power Mode).

## Pytrees

```python
from axyvora.tree import tree_map, tree_flatten, tree_unflatten, register_pytree_node

doubled = tree_map(lambda t: t * 2, {"w": w, "layers": [w1, w2]})
leaves, treedef = tree_flatten(params)
register_pytree_node(MyClass, flatten_fn, unflatten_fn)
```

## Random numbers

Stateful: `ax.manual_seed(0); ax.randn(3)`. Functional (reproducible, jit-safe):

```python
key = ax.random.key(0)
key, sub = ax.random.split(key)
w = ax.random.normal(sub, (3, 4))
idx = ax.random.categorical(key, logits)
```

## Functional optimizers

`axyvora.optim.functional` provides Optax-style pure gradient transformations:

```python
import axyvora.optim.functional as axo

tx = axo.chain(axo.clip_by_global_norm(1.0),
               axo.adamw(axo.warmup_cosine_decay_schedule(0.0, 1e-3, 100, 10_000), weight_decay=1e-4))
state = tx.init(params)
updates, state = tx.update(grads, state, params)
params = axo.apply_updates(params, updates)
```

Available: `sgd`, `adam`, `adamw`, `rmsprop`, `lion`, `clip_by_global_norm`, `add_decayed_weights`, `scale`,
`scale_by_schedule`, `chain`, and schedules (`constant_schedule`, `exponential_decay`,
`cosine_decay_schedule`, `warmup_cosine_decay_schedule`).

## Modules in functional code

```python
params = dict(model.named_parameters())
loss = lambda p: F.cross_entropy(ax.func.functional_call(model, p, (x,)), y)
grads = ax.grad(loss)(params)
```

## Gradient checkpointing

`ax.checkpoint(block, x)` runs `block` without storing activations and recomputes them during backward
(random state is restored, so dropout masks match). Parameter gradients inside `block` are accumulated into
`.grad`, so use it with `loss.backward()`.
