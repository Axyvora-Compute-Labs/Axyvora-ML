# Architecture

A one-page map of Axyvora ML. The in-depth explanation (how `Function.apply` records graphs, why backward
passes are differentiable, how tracing and dynamic shapes work) is in
[docs/architecture.md](docs/architecture.md).

```
            ┌──────────────── user code ─────────────────┐
            │ ax.nn · ax.optim · ax.data · ax.train · ax.ml │
            └───────────────────────┬────────────────────┘
                                    │ Tensor ops
 ┌───────────────┐   ┌──────────────▼──────────────┐   ┌──────────────────────┐
 │ ax.func       │   │ Tensor / Function.apply      │──►│ autograd engine      │
 │ grad vmap jvp │──►│ (one Function per primitive, │   │ (reverse sweep,      │
 │ hessian ...   │   │  OP_REGISTRY)                │   │  differentiable bwd) │
 └───────────────┘   └──────────────┬──────────────┘   └──────────────────────┘
                                    │ observer
                     ┌──────────────▼──────────────┐
                     │ jit.Tracer → Graph IR        │  identity elim · DCE · constant folding
                     └──────┬───────────────┬──────┘
                 ax.jit     │               │ ax.export (dynamic dims fitted as polynomials)
              (replay)      ▼               ▼
                     ┌────────────┐  ┌───────────────────┐    ┌─────────────────────────────┐
                     │ Executor   │  │ ExportedProgram    │───►│ onnx.export → model.onnx     │
                     └────────────┘  │ (.axm: JSON graph  │    │ (opset 17, Shape arithmetic, │
                                     │  + safetensors)    │    │  Cast insertion, QDQ int8)   │
                                     └─────────┬─────────┘    └─────────────────────────────┘
                                               │                ┌─────────────────────────────┐
                                     ┌─────────▼─────────┐◄────│ onnx.load → OnnxModel        │
                                     │ InferenceSession   │     │ (nn.Module, trainable) →     │
                                     │ (NumPy only)       │     │  re-traced by ax.export      │
                                     └─────────┬─────────┘     └─────────────────────────────┘
                                               │
                                ┌──────────────▼──────────────┐
                                │ serving (HTTP, micro-batch,  │   CLI: serve inspect predict
                                │ metrics) · CLI               │        benchmark convert
                                └─────────────────────────────┘
          NumPy (CPU) · CuPy (experimental GPU) — selected per array by backend.array_module
```

## Packages

| Package | Responsibility | Depends on |
|---|---|---|
| `_tensor.py`, `_state.py` | `Tensor`, `Parameter`, `Function`, op registry, grad mode, observers | NumPy |
| `ops/` | every primitive (`forward` in array code, `backward` in tensor ops) + functional API | core |
| `autograd/` | engine, `gradcheck` | core |
| `func.py`, `tree.py`, `random.py` | JAX-style transforms, pytrees, PRNG keys | autograd |
| `nn/`, `optim/`, `data/`, `train.py`, `metrics.py`, `ml/` | user-facing library | ops |
| `jit/` | tracer, graph IR, executor, `jit` | core |
| `deploy.py` | `export`, `.axm`, `InferenceSession` | jit, serialization |
| `onnx/` | ONNX export (lowering), import (`OnnxModel`), protobuf codec | deploy, nn |
| `llm/` | decoder LMs, KV-cache, generation, HF checkpoints, BPE tokenizer | nn, ops.attention |
| `finetune/`, `amp.py` | LoRA adapters, freezing, pretrained loading; mixed precision | nn, optim |
| `data/workers.py`, `data/streaming.py` | process worker pools; sharded / streaming datasets | data |
| `tracking/` | TensorBoard writer, experiment tracker, model registry, drift, monitoring, reports | train, deploy, serving |
| `distributions/`, `ode.py`, `batching.py` | distributions, ODE solvers, batched vmap execution | ops, jit tracer |
| `explain.py`, `privacy.py` | attributions, attacks; DP-SGD and RDP accounting | autograd, batching (vmap) |
| `distributed/`, `recommender/` | ring all-reduce, DDP, launcher; sparse embeddings, feature columns, models | nn, optim |
| `compiler/` | graph passes, fused kernels, CUDA codegen, `ax.compile`, profiling | jit, deploy |
| `gpu/` | CUDA device & memory management (CuPy) | backend |
| `ops/attention.py` | fused blocked attention primitive (GQA, causal offset, fast backward) | core |
| `quantization.py` | int8 weight quantization | nn |
| `nn/modules/moe.py`, `optim/swa_utils.py` | Mixture-of-Experts layer; EMA / SWA weight averaging | nn, optim |
| `tune.py` | hyperparameter search: samplers (grid, random, TPE), schedulers (ASHA, median) | NumPy (tracking optional) |
| `serving/`, `cli.py` | HTTP + gRPC servers, versions/routing (`registry`), hot reload, auth, KServe v2, client, CLI | deploy (onnx, grpcio lazily) |
| `viewer/` | model graph viewer: `.axm`/`.onnx` → `ModelGraph`, layered layout, self-contained HTML page, local server | deploy, onnx codec (`onnx` package optional) |
| `backend.py`, `dtypes.py` | device / array-module selection, dtypes | NumPy (CuPy optional) |

## Design rules

1. **NumPy is the only required dependency.** Optional extras (`scipy`, `cupy`, `onnx`, `onnxruntime`) are
   imported lazily and never needed for correctness.
2. **One primitive = one `Function`.** Everything else (layers, losses, transforms, export, ONNX lowering)
   composes primitives, so adding an op in one place makes it available to autograd, `jit`, `.axm` and — with
   a translator — ONNX.
3. **Fail loudly.** Tracing, export and ONNX conversion raise explanatory errors (`ConcretizationError`,
   `ExportError`, `OnnxExportError`, `OnnxImportError`) instead of producing a graph that is silently wrong.
4. **Every subsystem is testable on its own** and has numerical tests (gradcheck, PyTorch parity, ONNX
   Runtime parity) in `tests/`.

See [ROADMAP.md](ROADMAP.md) for the current audit and what is being built next.
