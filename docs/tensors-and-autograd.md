# Tensors and autograd

## Data types

Axyvora uses NumPy dtypes (`ax.float32 is numpy.float32`).

| Input | Resulting dtype |
|---|---|
| Python float / list of floats | default float dtype (`float32`, change with `ax.set_default_dtype`) |
| Python int / list of ints | `int64` |
| NumPy array | its own dtype (`ax.tensor(np.zeros(3))` is `float64`) |

Python scalars are **weakly typed** (as in JAX / NumPy 2): `float32_tensor * 2.0` stays `float32`;
`int_tensor * 0.5` becomes the default float dtype. Transcendental functions (`exp`, `log`, `sigmoid` …)
promote integer inputs to the default float dtype. Gradients always have the dtype of their tensor.

## Indexing

Basic slicing, `None`, `...`, integer arrays, boolean masks and combinations are supported and differentiable:

```python
x = ax.randn(4, 5, requires_grad=True)
y = x[1:, [0, 2, 2]] * 2      # duplicates accumulate gradient correctly
y.sum().backward()
```

Assignment `x[idx] = v` mutates data in place and is only allowed for tensors outside the autograd graph.
Inside differentiable code use JAX-style functional updates:

```python
y = x.at[0, 1:].set(0.0)       # new tensor; gradients flow to x (except the overwritten part) and to v
z = x.at[[0, 0]].add(1.0)      # scatter-add
```

## In-place operations and safety

In-place methods (`add_`, `mul_`, `zero_`, `copy_`, `fill_`, `clamp_`, `uniform_`, `normal_`) bump a
**version counter**. If a tensor saved for backward is modified afterwards, `backward()` raises instead of
silently computing wrong gradients. In-place ops on leaves that require grad must run under `ax.no_grad()`
(this is what optimizers and initialisers do).

## The autograd graph

* `requires_grad=True` marks a leaf; results of differentiable ops on it record a graph node (`grad_fn`).
* `loss.backward()` accumulates into `.grad` of leaves; non-leaf tensors keep `.grad` after `retain_grad()`.
* The graph is freed after `backward()` unless `retain_graph=True`.
* `ax.autograd.grad(outputs, inputs, create_graph=False)` returns gradients without touching `.grad`.
* `t.register_hook(fn)` lets you inspect or replace a gradient (`fn(grad) -> grad | None`).
* `x.detach()` / `ax.stop_gradient(x)` cut the graph.

## Higher-order derivatives

Every backward rule is written with differentiable tensor operations. With `create_graph=True` (or
automatically inside nested `ax.grad`) gradients are themselves differentiable:

```python
x = ax.tensor(1.5, requires_grad=True)
(g,) = ax.autograd.grad(x ** 4, x, create_graph=True)   # 4x^3
(h,) = ax.autograd.grad(g, x)                            # 12x^2 = 27.0
```

This powers Hessians, physics-informed networks, gradient penalties (WGAN-GP), MAML-style meta-learning and
`ax.jvp`.

## Custom differentiable operations

```python
import numpy as np
import axyvora as ax

class Swish(ax.autograd.Function):
    @staticmethod
    def forward(ctx, x):             # NumPy arrays in, NumPy array out
        return x / (1.0 + np.exp(-x))

    @staticmethod
    def backward(ctx, g):            # Tensors in, one gradient per input out
        (x,) = ctx.inputs
        s = x.sigmoid()
        return (g * (s + x * s * (1 - s)),)

y = Swish.apply(ax.randn(3, requires_grad=True))
```

Rules: `forward` receives arrays and keyword *attributes* (JSON-serialisable values: ints, floats, strings,
tuples, dtypes) and must not depend on hidden state; `backward` must use tensor operations (so it is
differentiable and traceable). Custom ops registered this way are exportable; the module that defines them
must be importable when the exported model is loaded.

## Checking gradients

```python
from axyvora.autograd import gradcheck, gradgradcheck

x = ax.randn(3, 4, dtype=ax.float64, requires_grad=True)
gradcheck(Swish.apply, [x])        # compares with central finite differences
gradgradcheck(Swish.apply, [x])    # checks second derivatives
```

## Linear algebra

`ax.linalg` follows `numpy.linalg` / `torch.linalg` naming. Two groups behave differently under autograd:

| Functions | Gradients |
|---|---|
| `inv`, `det`, `slogdet` (log-determinant), `solve`, `norm`, `vector_norm`, `matrix_norm` (Frobenius), `matrix_power`, `cholesky` | differentiable, traceable by `ax.jit` / `ax.export` |
| `svd`, `qr`, `eigh`, `eigvalsh`, `pinv`, `lstsq`, `matrix_rank` | *eager*: computed on concrete values and returned as constants (no gradient, not traceable) |

```python
A = ax.tensor([[4.0, 1.0], [1.0, 3.0]], requires_grad=True)
x = ax.linalg.solve(A, ax.tensor([1.0, 2.0]))
(x.sum() + ax.linalg.slogdet(A)[1]).backward()   # gradients reach A through solve and slogdet

w, v = ax.linalg.eigh(A.detach())                # eager decomposition: constants, w.requires_grad is False
```

Do not put an eager decomposition on the path from parameters to a loss: its output carries no
gradient, so that path contributes nothing. Detach the input, as above, to make that explicit.

## Devices

`ax.Device("cpu")` is always available. A CuPy backend is selected with `t.to("cuda")` /
`model.to("cuda")` when CuPy and an NVIDIA GPU are present (`pip install "axyvora-ml[cuda]"`).
The GPU backend is **experimental and not covered by CI**.
