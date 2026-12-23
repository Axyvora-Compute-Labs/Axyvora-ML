# Architecture

A map of Axyvora ML for contributors. [docs/architecture.md](docs/architecture.md) goes deeper into the
engine: how `Function.apply` records graphs, why backward passes are differentiable, and how tracing
handles dynamic shapes.

## The layers

Everything rests on one idea: a primitive is a `Function` with a NumPy `forward` and a `backward`
written in differentiable tensor ops. Layers, losses, transforms, export and ONNX all compose
primitives, so adding one op makes it available to autograd, `jit`, `.axm` and, with a translator,
ONNX.

```mermaid
flowchart TB
    subgraph user["User-facing library (lazy facets)"]
        direction LR
        nn["nn, optim, data, train"]
        research["tune, nas, distill, prune"]
        paradigms["llm, rag, gnn, rl, federated, ..."]
        ops_tools["tracking, watermark, energy"]
    end
    subgraph core["Core engine (imported by import axyvora)"]
        direction LR
        tensor["Tensor, Function<br/>OP_REGISTRY"]
        autograd["autograd engine<br/>differentiable backward"]
        func["func: grad, vmap,<br/>jvp, hessian"]
        jit["jit: Tracer, Graph IR,<br/>Executor"]
    end
    subgraph ship["Deployment"]
        direction LR
        deploy["deploy: export,<br/>.axm, InferenceSession"]
        onnx["onnx: export and import"]
        compiler["compiler: passes,<br/>fusion, autotune"]
        serving["serving, viewer, CLI"]
    end
    subgraph backends["Array backends"]
        direction LR
        numpy[("NumPy, CPU")]
        cupy[("CuPy, GPU, optional")]
    end
    user --> core
    core --> ship
    core --> backends
    ship --> backends
```

## The life of an operation

```mermaid
sequenceDiagram
    autonumber
    participant U as user code
    participant T as Tensor op (x * w)
    participant F as Function.apply
    participant O as observer (Tracer or Profiler)
    participant E as autograd engine
    U->>T: y = x * w
    T->>F: Mul.apply(x, w)
    F->>F: needs a gradient? grad mode on and an input requires grad
    F->>F: forward(ctx, a, b) on raw arrays
    F->>O: notify(op, inputs, attrs, output)
    F-->>U: Tensor y with a Context (inputs, attrs, versions)
    U->>E: loss.backward()
    E->>E: topological sort, reverse sweep
    E->>F: Mul.backward(ctx, g), written in tensor ops
    F-->>E: (g * w, g * x), recorded again if create_graph
    E-->>U: x.grad, w.grad
```

## From a model to a deployed artifact

```mermaid
flowchart LR
    model["nn.Module or a function"] --> trace["Tracer<br/>records every Function.apply"]
    trace --> ir["Graph IR<br/>nodes, constants, symbolic dims"]
    ir --> opt["passes: identity elim, DCE,<br/>constant folding, BN folding, fusion"]
    opt --> prog["ExportedProgram"]
    prog --> axm[".axm<br/>JSON graph + safetensors"]
    prog --> onnxf["model.onnx<br/>opset 17, Cast insertion, QDQ int8"]
    onnxf -- "onnx.load" --> onnxmod["OnnxModel<br/>trainable nn.Module"]
    onnxmod -- "re-traced" --> trace
    axm --> sess["InferenceSession<br/>NumPy only"]
    sess --> server["axyvora serve<br/>HTTP, gRPC, batching"]
    sess --> viewer["axyvora view"]
```

## `ax.jit`: guarded specialisation

`jit` caches compiled graphs per input signature. Python control flow that reads tensor values
(`if x.sum() > 0`, `while err > tol`) does not break tracing: each value Python reads becomes a
*guard*, and the graph replays only while every guard holds.

```mermaid
flowchart TB
    call(["f(*args)"]) --> sig{"signature<br/>seen before?"}
    sig -- no --> trace["trace eagerly,<br/>record guards"]
    sig -- yes --> guards{"guards of a cached<br/>specialisation hold?"}
    guards -- yes --> replay["replay the graph"]
    guards -- no --> limit{"fewer than<br/>max_specializations?"}
    limit -- yes --> trace
    limit -- no --> eager["run eagerly<br/>(with a warning)"]
    trace --> cache[("cache: signature to<br/>[(guards, graph)]")]
    cache --> replay
```

`ax.export` stays strict: an exported file has no Python to fall back on, so data-dependent control
flow raises `ConcretizationError` there.

## Facets: one manifest, every subpackage

Each subpackage is a *facet* declared once in [`src/axyvora/_facets.py`](src/axyvora/_facets.py): its
area, one-line summary, whether it is imported lazily, whether the inference-only wheel ships it,
its optional dependencies and its guide. Everything that used to keep its own list now reads the
manifest:

```mermaid
flowchart LR
    manifest[("_facets.py<br/>FACETS")] --> lazy["axyvora/__init__.py<br/>lazy imports, dir()"]
    manifest --> runtime["tools/build_runtime.py<br/>axyvora-runtime contents"]
    manifest --> info["axyvora info --facets<br/>capability map"]
    manifest --> contract["tests/test_facets.py<br/>contract tests"]
    newfacet["tools/new_facet.py"] -- "adds an entry and<br/>wires it in" --> manifest
    contract -- "fails with the<br/>missing piece" --> dev(["contributor"])
```

The contract tests check that every facet imports, has a docstring and `__all__`, appears in the
editor-visible imports, the API reference and the README, has tests and a guide that mentions it,
and is placed correctly in the runtime wheel. [docs/extending.md](docs/extending.md) walks through adding one.

## Extension points

```mermaid
flowchart LR
    subgraph ext["Your package"]
        op["custom_op +<br/>register_backward"]
        lowering["register_onnx"]
        cmd["configure(parser)"]
        reg["register()"]
    end
    subgraph ax["Axyvora"]
        lib["library: autograd, jit,<br/>.axm, viewer"]
        exporter["ONNX exporter"]
        loader["model loading"]
        cli["axyvora CLI"]
        plugins["plugins.load()"]
    end
    op --> lib
    lowering --> exporter
    loader -- "unknown op: entry point axyvora.ops" --> op
    cli -- "entry point axyvora.cli" --> cmd
    plugins -- "entry point axyvora.plugins" --> reg
```

## Packages

| Package | Responsibility | Depends on |
|---|---|---|
| `_tensor.py`, `_state.py` | `Tensor`, `Parameter`, `Function`, op registry, grad mode, observers | NumPy |
| `_facets.py` | the facet manifest: lazy imports, runtime wheel contents, capability map | standard library |
| `ops/` | every primitive (`forward` in array code, `backward` in tensor ops) + functional API | core |
| `autograd/` | engine, `gradcheck` | core |
| `func.py`, `tree.py`, `random.py` | JAX-style transforms, pytrees, PRNG keys | autograd |
| `nn/`, `optim/`, `data/`, `train.py`, `metrics.py`, `ml/` | user-facing library | ops |
| `jit/` | tracer, graph IR with guards, executor, `jit` | core |
| `deploy.py` | `export`, `.axm`, `InferenceSession` | jit, serialization |
| `onnx/` | ONNX export (lowering), import (`OnnxModel`), protobuf codec | deploy, nn |
| `llm/` | decoder LMs, KV cache, generation, HF checkpoints, BPE tokenizer, `LLMEngine`, speculative decoding | nn, ops.attention, finetune |
| `finetune/`, `amp.py` | LoRA adapters (multi-adapter batches), freezing, pretrained loading; autocast and loss scaling | nn, optim |
| `data/workers.py`, `data/streaming.py` | process worker pools; sharded / streaming datasets | data |
| `tracking/` | TensorBoard writer, experiment tracker, model registry, drift, monitoring, reports | train, deploy, serving |
| `distributions/`, `ode.py`, `batching.py` | distributions, ODE solvers, batched vmap execution | ops, jit tracer |
| `explain.py`, `privacy.py` | attributions, attacks; DP-SGD and RDP accounting | autograd, batching |
| `distributed/`, `recommender/` | ring all-reduce, DDP, tensor parallelism, launcher; sparse embeddings, recommender models | nn, optim |
| `compiler/` | graph passes, fused kernels, CUDA and Triton codegen, autotuning, `ax.compile`, profiling | jit, deploy |
| `gpu/`, `memory.py`, `hardware.py` | CUDA devices; caching allocator; machine inventory and measured scheduling | backend |
| `sparse.py`, `library.py` | sparse COO/CSR tensors; custom-operator SDK (`custom_op`, `opcheck`) | ops, jit, deploy, onnx |
| `tune.py`, `nas.py`, `distill.py`, `prune.py` | hyperparameter and architecture search, distillation, pruning | nn, train |
| `gnn.py`, `timeseries.py`, `online.py`, `rl.py`, `federated.py` | graphs, forecasting, streaming learning, RL agents, federated / split learning | nn, optim, sparse |
| `vectordb.py`, `rag.py`, `multimodal.py`, `synthetic.py` | vector search, retrieval-augmented generation, ViT/CLIP, synthetic data | NumPy, nn, llm (optional) |
| `watermark.py`, `energy.py` | text / weight watermarks and lineage; energy and carbon accounting | NumPy (pynvml optional) |
| `serving/`, `viewer/`, `cli.py` | HTTP + gRPC servers, model repository, auth, KServe v2; graph viewer; the `axyvora` command | deploy (onnx, grpcio lazily) |
| `plugins.py`, `scaffold.py` | entry-point plugins (ops, CLI commands, extensions); `axyvora init` project templates | standard library |
| `suite.py` | curated suites (research, production, enterprise, hft, edge, genai), doctor checks, environment files | `_facets`, standard library |
| `usecases/` | end-to-end use cases (fraud, demand, maintenance, network intrusion, benefits triage, federated agencies) with quality gates; `python -m axyvora.usecases` runs them all | nn, optim, data, train, tracking, firmware |
| `_chain.py`, `firmware.py`, `hft.py` | MLP lowering shared by both; C99 firmware generation, verification and bundles; order books, features, backtests, fast inference, risk | deploy (export, `.axm`), NumPy |
| `backend.py`, `dtypes.py` | device / array-module selection, dtypes and promotion | NumPy (CuPy optional) |

## Two wheels, one package

A release builds two wheels from this tree. Both install the same `axyvora` folder:

| Wheel | Contents | Built by |
|---|---|---|
| `axyvora-ml` | everything | `python -m build` |
| `axyvora-runtime` | the facets marked `runtime=True` in `_facets.py`: tensors, `jit`, `deploy` (`load_model`, `InferenceSession`), ONNX export, serving, the viewer and the CLI, without training modules such as `nn`, `optim`, `data` and `train`. A `_flavor.py` sets `FLAVOR = "runtime"` | `tools/build_runtime.py` |

In the runtime wheel, `axyvora/__init__.py` installs an import hook that turns `import axyvora.nn` (or any
other training module) into a `ModuleNotFoundError` naming the full wheel. Because the folder is shared,
installing both wheels into one environment leaves the full package's files beside `_flavor.py`.
`__init__.py` detects that case, works as the full package and warns once: uninstalling either wheel
would delete files the other needs. `tests/test_runtime_package.py` builds the runtime wheel and checks
both cases.

## Design rules

1. **NumPy is the only package the code needs.** Since 0.3.0 `pip install axyvora-ml` also installs
   what the CPU extras add (`scipy`, `onnx`, `onnxruntime`, `grpcio`, Numba, JAX, Dask, ...), but each
   is imported when first used and never needed for correctness, so an install with NumPy alone
   (Homebrew's, `pip install --no-deps`, the `axyvora-runtime` wheel) still runs. `cupy` stays an extra.
2. **One primitive = one `Function`.** Everything else composes primitives.
3. **Fail loudly.** Tracing, export and ONNX conversion raise explanatory errors
   (`ConcretizationError`, `ExportError`, `OnnxExportError`, `OnnxImportError`) instead of producing a
   graph that is silently wrong. A plugin that fails to load is reported, never silently skipped.
4. **Every subsystem is testable on its own** and has numerical tests (gradcheck, PyTorch parity,
   ONNX Runtime parity) in `tests/`.
5. **Every facet is declared in the manifest.** New subpackages go through `tools/new_facet.py`, and
   `tests/test_facets.py` keeps them complete.

[ROADMAP.md](ROADMAP.md) records the audits and what is being built next.
