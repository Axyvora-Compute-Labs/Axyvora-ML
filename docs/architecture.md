# Architecture

This page explains how Axyvora ML works internally — useful for contributors and for anyone who wants to
understand (or teach) how a deep learning framework is built.

## Source layout

```
src/axyvora/
  _state.py          thread-local grad mode + op observer, global RNG
  _tensor.py         Tensor, Parameter, Function, Context, OP_REGISTRY
  ops/               primitives (one Function subclass each) + functional API
    elementwise.py reduction.py shape.py indexing.py linalg.py nn.py creation.py
  autograd/          engine (backward / grad), gradcheck
  func.py tree.py random.py      JAX-style transforms, pytrees, PRNG keys
  nn/                Module, layers, functional, losses, init
  optim/             optimizers, LR schedulers, functional (Optax-style) optimizers
  data/              datasets, DataLoader, transforms, tokenizers
  jit/               tracer, graph IR, executor, jit
  deploy.py          export, .axm format, InferenceSession
  onnx/              ONNX export (graph lowering), import (OnnxModel), built-in protobuf codec
  quantization.py serving/ cli.py train.py metrics.py serialization.py ml/ utils/
```

## Tensors and Functions

A `Tensor` wraps an array (`.data`) plus autograd metadata (`requires_grad`, `grad`, `_ctx`, `_version`).
Every differentiable primitive is a `Function` subclass:

```python
class Mul(Function):
    @staticmethod
    def forward(ctx, a, b):          # NumPy arrays -> NumPy array
        return a * b

    @staticmethod
    def backward(ctx, g):            # Tensor -> tuple of Tensors (one per input)
        a, b = ctx.inputs
        return unbroadcast(g * b, a.shape), unbroadcast(g * a, b.shape)
```

`Function.apply(*tensors, **attrs)`:

1. determines whether the output needs a gradient (grad mode on, op differentiable, some input requires grad);
2. calls `forward` on the raw arrays;
3. wraps the result in a `Tensor` and, if needed, links it to a `Context` holding the inputs, the attributes,
   the inputs' version counters and a weak reference to the output;
4. notifies the thread's *observer* (if any) — the JIT tracer or the profiler.

Every subclass is registered by name in `OP_REGISTRY`, which is how exported graphs find their kernels.

## Backward passes are differentiable

`backward` methods use tensor operations, not raw arrays. When the engine runs with `create_graph=True`, those
operations are themselves recorded, so gradients can be differentiated again (Hessians, PINNs, `jvp` via the
double-VJP trick). Hot paths use fused backward primitives that are *also* differentiable
(e.g. `ReluBackward`, `GeluBackward`, the mutually adjoint `Conv2d` / `ConvTranspose2d` / `Conv2dWeightGrad`).

## The engine

`autograd/engine.py`:

1. iterative DFS topological sort from the roots (no recursion limit for deep graphs, e.g. long RNNs);
2. optional pruning to the sub-graph that reaches the requested inputs (`ax.autograd.grad`);
3. reverse sweep: call `backward`, check shapes, cast gradients to the input dtype, accumulate;
4. release saved references (unless `retain_graph`) so activations can be freed.

When no graph is being recorded and no tracer is active, gradients are accumulated in place into
engine-owned buffers and slice gradients are scattered straight into one buffer.

## Function transforms

`grad`/`value_and_grad` replace the differentiated arguments with fresh leaf tensors (or identity views when
an outer transform is already tracking them — that is what makes nesting work), run the function under grad
mode, and call `autograd.grad`. `vjp`, `jvp`, `jacrev` and `hessian` build on the same machinery. `vmap`
slices along the mapped axes and stacks results.

## Tracing, graphs and execution

The `Tracer` is an observer: it assigns value ids to tensors, records `(op, input ids, attrs, output id)`
for every `Function.apply`, and treats unknown tensors as captured constants. It also enforces purity:
converting a traced value to Python raises `ConcretizationError`; in-place updates, `.backward()` and
`optimizer.step()` raise `TracingError`. Because backward rules are tensor ops, tracing
`value_and_grad(loss)` captures forward *and* backward in one flat graph.

`Graph` holds nodes, inputs, outputs and constants; passes implement identity elimination, dead-code
elimination and (at export) constant folding. The `Executor` turns a graph into a plan of
`(forward_fn, input ids, attrs, output id, values to free)` and runs it on raw arrays.

`ax.jit` caches one graph per input signature; captured parameters are read live at every call.
`ax.export` additionally snapshots constants into named weights, infers symbolic dimensions by re-tracing
with different sizes, and serialises everything into `.axm`.

## Adding a new primitive

1. Implement a `Function` subclass in the relevant `ops/*.py` file:
   * `forward(ctx, *arrays, **attrs)` — pure, shape-generic array code (derive sizes from the input arrays,
     not from attributes, so exported graphs work with dynamic shapes);
   * `backward(ctx, g)` — tensor operations only, one gradient (or `None`) per input;
   * set `differentiable = False` for ops without gradients.
2. Add a functional wrapper in `ops/__init__.py` (and a `Tensor` method if appropriate).
3. Add tests to `tests/test_autograd_ops.py`: `gradcheck` and, if the op is twice differentiable,
   `gradgradcheck`. If PyTorch has the same op, add a parity test to `tests/test_torch_parity.py`.
4. If the op uses randomness, add its name to `RANDOM_OPS` in `jit/tracer.py` so it is never constant-folded.

## ONNX export and import

`axyvora/onnx` is a layer on top of the exported graph, not a second tracer:

* **Export** (`onnx/export.py`) starts from the same optimised `ExportedProgram` that `.axm` files contain.
  It first replays the graph once on probe inputs (`ExportedProgram.example_dims` gives realistic sizes) to
  learn every value's dtype and rank, then lowers each node with a per-op translator. Translators insert
  `Cast`s wherever NumPy would promote types, and turn symbolic sizes (`Sym`) into run-time `Shape`
  arithmetic. New lowerings are added with `register_op`.
* **Import** (`onnx/importer.py`) builds an `OnnxModel` (an `nn.Module`) whose forward pass evaluates ONNX
  nodes with Axyvora primitives. Nodes whose inputs are all static (constants and values derived from
  shapes) run eagerly in NumPy *outside* the tracer, so shape arithmetic reaches primitives as plain integer
  attributes. That is what lets `ax.export` re-trace an imported model with several sizes and recover dynamic
  dimensions symbolically — `load_session` is literally `InferenceSession(ax.export(OnnxModel(...)))`.
* **Serialisation** (`onnx/_proto.py`) is a schema-driven protobuf wire-format codec covering the ONNX
  messages Axyvora reads and writes, so neither direction needs the `onnx` or `protobuf` packages.
