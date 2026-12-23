# Coming from PyTorch or JAX

Most PyTorch code ports by replacing `torch` with `axyvora as ax` (and `torch.nn` with `ax.nn`). Modules,
optimizers, schedulers, losses and `state_dict`s are compatible. These are the differences worth knowing:

| Topic | PyTorch | Axyvora ML |
|---|---|---|
| Max/min along an axis | `x.max(dim=1)` returns `(values, indices)` | returns **values** (NumPy/JAX); use `x.argmax(1)` or `ax.topk` |
| `repeat` | tiles the tensor | NumPy semantics (`repeat_interleave`); use `x.tile(...)` to tile |
| `transpose(a, b)` | swaps two dims | same for two axes; with `ndim` axes it is a NumPy permutation |
| Keyword names | `dim`, `keepdim` | `axis`, `keepdims` — `dim` / `keepdim` accepted as aliases |
| In-place ops on graph tensors | supported via version tracking | not supported on non-leaf tensors; use `x.at[idx].set(v)` or out-of-place ops |
| Default dtype of Python floats | `float32` | `float32`; NumPy arrays keep their dtype (`float64` stays `float64`) |
| Python scalars | | weakly typed: `float32 * 2.0` stays `float32` |
| Devices | CUDA first-class | CPU; experimental CuPy backend via `.to("cuda")` |
| `torch.no_grad`, `torch.inference_mode` | | `ax.no_grad`, `ax.inference_mode` |
| `torch.func.grad`, `vmap`, `functional_call` | | `ax.grad`, `ax.vmap`, `ax.func.functional_call` |
| `torch.compile` / TorchScript | | `ax.jit` (tracing) and `ax.export` (portable graph) |
| `torch.save` (pickle) | | `ax.save` / `ax.load` (no pickle) and `ax.save_safetensors` |
| `nn.MultiheadAttention` default | `batch_first=False` | same default (PyTorch-compatible) |

Loading PyTorch weights: save the PyTorch `state_dict` with safetensors and call
`model.load_state_dict(ax.load_safetensors(path))` — see [Neural networks](neural-networks.md).

## Coming from JAX

* `jax.grad`, `value_and_grad`, `vjp`, `jvp`, `jacrev`, `jacfwd`, `hessian`, `vmap`, `jit`,
  `lax.stop_gradient`, `random.PRNGKey` / `split` / `fold_in` map to `ax.grad` … `ax.random.key` / `split` /
  `fold_in` with the same calling conventions.
* Arrays are mutable tensors with an eager autograd tape, so you can also write PyTorch-style code.
* `jit` traces Python like JAX, but a branch on a traced value is allowed: each outcome gets its own guarded
  graph ([Function transforms](function-transforms.md#jit)). Non-tensor arguments are static automatically
  (they are part of the cache key).
* Optax-style optimizers live in `axyvora.optim.functional`.
* PRNG streams differ from JAX's threefry generator (keys are split with NumPy's `SeedSequence`).
