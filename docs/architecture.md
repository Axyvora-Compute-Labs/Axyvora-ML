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

```mermaid
flowchart LR
    call(["Mul.apply(a, b)"]) --> need{"grad mode on and<br/>an input requires grad?"}
    need --> fwd["forward(ctx, a.data, b.data)<br/>NumPy arrays in, array out"]
    fwd --> wrap["wrap in a Tensor"]
    wrap --> link{"needs a<br/>gradient?"}
    link -- yes --> ctx["attach a Context:<br/>inputs, attrs, versions,<br/>weak ref to the output"]
    link -- no --> obs
    ctx --> obs["notify the observer<br/>(Tracer or Profiler), if any"]
    obs --> out(["Tensor"])
```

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

```mermaid
flowchart LR
    roots(["loss.backward()"]) --> topo["iterative DFS<br/>topological order"]
    topo --> prune["prune to the sub-graph<br/>that reaches the inputs"]
    prune --> sweep["reverse sweep: backward(ctx, g)<br/>check shapes, cast dtypes"]
    sweep --> acc["accumulate into .grad"]
    sweep --> free["free saved tensors<br/>unless retain_graph"]
    sweep -- "create_graph=True" --> rec["backward ops are recorded:<br/>gradients of gradients"]
```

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
in-place updates, `.backward()` and `optimizer.step()` raise `TracingError`. When Python reads a traced
value (`if x.sum() > 0`), `ax.jit` records the value as a *guard* and keeps tracing; `ax.export` raises
`ConcretizationError` instead, because an exported file has no Python to fall back on. Because backward rules are tensor ops, tracing
`value_and_grad(loss)` captures forward *and* backward in one flat graph.

`Graph` holds nodes, inputs, outputs and constants; passes implement identity elimination, dead-code
elimination and (at export) constant folding. The `Executor` turns a graph into a plan of
`(forward_fn, input ids, attrs, output id, values to free)` and runs it on raw arrays.

`ax.jit` caches graphs per input signature, each with the guards recorded while tracing; a call replays
the first graph whose guards hold, traces a new specialisation when none does, and after
`max_specializations` runs the function eagerly. Captured parameters are read live at every call.

```mermaid
stateDiagram-v2
    [*] --> Lookup: call with arguments
    Lookup --> Trace: new input signature
    Lookup --> CheckGuards: signature cached
    CheckGuards --> Replay: a specialisation's guards hold
    CheckGuards --> Trace: no guard set matches
    Trace --> Replay: graph and guards cached
    CheckGuards --> Eager: max_specializations reached
    Replay --> [*]
    Eager --> [*]
```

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

## Rules the tests hold the code to

These keep the framework fast to start and safe to upgrade; each is checked on every change.

* **Start-up loads only NumPy.** `import axyvora` imports NumPy and the standard library, nothing else
  (0.15 s with the default install on an Apple M2 in Low Power Mode, 0.03 s of it Python itself), and
  importing any of the 64 facets adds no optional package. SciPy, Numba, JAX, Dask, pandas, ONNX
  Runtime and the others are imported by the code that needs them, the first time it runs: inside the
  function, or through a cached loader such as `ops/elementwise.py`'s `_get_scipy_erf` (PEP 562
  `__getattr__` keeps a module attribute like `axyvora.sparse._sp` working). Facets themselves load on
  first attribute access (`_facets.py`). Test: `tests/test_facets.py`.
* **Models exported by earlier releases keep working.** Each release's reference models load and give
  that release's outputs, plain and optimized, and after being saved again. Test:
  `tests/test_compat_models.py`; data from `tools/make_compat_fixtures.py`.
* **Code written against earlier releases keeps working.** Every public name of each release stays
  public, with compatible parameters; removals go through a deprecation and the test's `REMOVED`.
  Test: `tests/test_api_compat.py`; data from `tools/api_snapshot.py`.
* **Fast backward passes stay exact.** A primitive may keep arrays from its forward pass for a quicker
  backward (`Gelu`, `MaxPool2d`): only while `ctx.requires_grad` is set during the forward, used only
  when `first_order_backward()` is true and the kept values are still the ones the forward produced,
  and otherwise falling back to the differentiable path. Tests compare both paths bit for bit.
