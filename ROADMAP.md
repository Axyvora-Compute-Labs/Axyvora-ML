# Axyvora ML — Roadmap

This file is the engineering plan for evolving Axyvora ML from a complete CPU framework (0.1) into a
production-oriented ML ecosystem. It starts from an audit of the codebase as it stands, then lists work in
priority order. A feature is marked **done** only when it has an implementation, unit + integration +
numerical tests, a working example and documentation — an API that exists is not enough.

The user-facing summary of planned work lives in [docs/roadmap.md](docs/roadmap.md).

## 1. Audit (December 2026, commit `9a82452`)

### Baseline

| Check | Result |
|---|---|
| Test suite (`pytest`) | 288 passed, 2 skipped (PyTorch parity needs `torch`; network test is opt-in) |
| Examples (`examples/run_all.py`) | 16 / 16 pass (each asserts it learned something) |
| Benchmarks | `benchmarks/run_benchmarks.py --quick` runs; numbers in [BENCHMARKS.md](BENCHMARKS.md) |
| Size | ~16k lines of library code in `src/axyvora`, ~2.6k lines of tests |

### Architecture in one paragraph

Every primitive is a `Function` subclass with a NumPy `forward` and a `backward` written in differentiable
tensor ops (so higher-order gradients work). `Function.apply` records autograd contexts and notifies an
optional observer; the JIT `Tracer` is such an observer and produces a flat `Graph` of `(op, inputs, attrs)`
nodes. `ax.export` turns a graph into an `ExportedProgram` (`.axm` = JSON graph + safetensors weights) with
symbolic dynamic dimensions; `InferenceSession` replays it with NumPy only; the HTTP server and CLI sit on top.
See [docs/architecture.md](docs/architecture.md).

### Feature inventory against the master plan

Legend: ✅ implemented and tested · 🟡 partial · ❌ missing.

| Area | Status | What exists | What is missing |
|---|---|---|---|
| **A. Serving** | 🟡 | HTTP server, micro-batching, Prometheus `/metrics`, health/readiness, multi-model, CLI | versioning, hot reload, A/B traffic split, gRPC, auth hooks |
| **B. ONNX / edge** | 🟡 → ✅ (ONNX) | `.axm` export with dynamic dims; int8 *weight* quantization (de-quantised to float before compute) | ONNX export/import *(done in 0.2, see below)*; runtime-only wheel; true int8 arithmetic |
| **C. LLM inference** | 🟡 | Transformer layers, MHA, BPE tokenizer, safetensors reader/writer incl. bf16, greedy decoding in example 04 | KV-cache, streaming generation, top-k/top-p, HF config/weights loading, fused attention |
| **D. Fine-tuning** | 🟡 | `requires_grad_` freezing works, safetensors loading | LoRA/adapters, mixed precision + loss scaling, examples |
| **E. Distributed** | ❌ | — | multi-process DDP, all-reduce, gradient sync |
| **F. JIT** | 🟡 | tracing JIT, identity elimination, DCE, constant folding, op-level profiler | element-wise fusion, BN folding, CSE, kernel-level optimisation |
| **G. GPU** | 🟡 | CuPy backend selected via `device="cuda"` | not CI-tested; no fp16/bf16 compute path; no memory pool controls; no CPU/GPU parity suite |
| **H. Data** | 🟡 | `DataLoader` with **thread** prefetch, samplers, transforms, MNIST/Fashion-MNIST, synthetic sets | multi-process workers, streaming/sharded datasets, CIFAR-10, IMDB |
| **I. MLOps** | 🟡 | `Trainer` with CSV logging, checkpoints, early stopping | TensorBoard event writer, model registry, run metadata, drift detection |
| **J. Scientific / probabilistic** | 🟡 | `vmap` (Python loop over slices), PINN example, `hessian`, `jacfwd` | `ax.distributions`, ODE solvers, batched `vmap` rules, VAE/Bayesian examples |
| **K. Explainability / privacy** | 🟡 | per-example grads via `vmap(grad)` | saliency, integrated gradients, FGSM/PGD, DP-SGD + accountant |
| **L. Recommenders** | 🟡 | `Embedding`, matrix-factorisation example | sparse embedding gradients, feature columns, models |
| **Developer experience** | 🟡 | PyTorch-style `ax.nn`, `ax.optim`, `axyvora.train.Trainer` | top-level aliases `ax.Sequential`, `ax.Linear`, `ax.Trainer`; `Module.save()/load()` |

### Technical debt and limitations found

1. **`vmap` is a Python loop** over slices (`func.py`), correct but O(batch) Python overhead; batching rules
   are needed for DP per-sample gradients to be fast.
2. **Single-threaded execution model**: every op is one NumPy call; there is no fusion, so
   element-wise chains allocate a temporary per op (e.g. LayerNorm = 8 kernels).
3. **Quantization is storage-only**: `Dequantize` materialises float32 weights; no int8 GEMM.
   *(Int8 arithmetic added later, see §12; NumPy still has no int8 GEMM kernel.)*
4. **GPU backend is untested in CI**; there are no CPU/GPU consistency tests and no reduced-precision paths.
5. **Export is trace-based**: Python control flow that depends on a *dynamic* dimension cannot be exported
   (by design, with a clear error) — this also bounds what ONNX export can express.
6. **Linear-algebra ops** (`Inv`, `Solve`, `Cholesky`) have no standard ONNX equivalent.
7. **Top-level API gaps** versus the requested developer experience (see table above).
8. No `ARCHITECTURE.md` / `API_REFERENCE.md` / `BENCHMARKS.md` at the repository root yet.

## 2. Priorities

Order follows the master plan, adjusted only where a dependency forces it.

| # | Feature | Status | Notes |
|---|---|---|---|
| 1 | **ONNX export and interoperability** | ✅ done (0.2.0-dev) | see §3 |
| 2 | LLM inference: KV-cache, streaming, top-k/top-p, HF loading | ✅ done | `axyvora.llm`, see §4 |
| 3 | LoRA / adapters, freezing helpers, mixed precision | ✅ done | `axyvora.finetune`, `axyvora.amp`, see §4 |
| 4 | Serving: versioning, hot reload, A/B split, auth hooks, gRPC | ✅ done | see §5 |
| 5 | JIT passes: element-wise fusion, BN folding, CSE, profiling | ✅ done | see §6 |
| 6 | Batched `vmap` rules; DP-SGD (clipping, noise, RDP accountant) | ✅ done | §8, §9 |
| 7 | `ax.distributions`, VAE / Bayesian / RL examples | ✅ done | see §8 |
| 8 | GPU backend stabilisation, fp16/bf16, CPU/GPU parity suite | 🟡 implemented, hardware-gated | see §6: GPU tests not yet run on real hardware |
| 9 | Distributed data parallel (multi-process all-reduce) | ✅ done | see §10 |
| 10 | ODE solvers, recommender utilities (sparse embeddings, feature columns) | ✅ done | §8, §10 |
| — | DX: `ax.Sequential`/`ax.Trainer` aliases, `Module.save/load` | planned (small) | can land alongside any item |
| — | Data: multi-process loader, streaming/sharded datasets, CIFAR-10, IMDB | ✅ done | see §7 |
| — | MLOps: TensorBoard writer, registry, drift detection | ✅ done | see §7 |
| — | Explainability: saliency, integrated gradients, FGSM/PGD | ✅ done | see §9 |

## 3. Completed: ONNX export and interoperability

* `ax.onnx.export(model_or_program, example_inputs, path)` — writes ONNX (opset 17, IR 8) with **no
  dependency on the `onnx` package**: a ~340-line protobuf encoder/decoder is built in.
* Dynamic dimensions become ONNX `dim_param`s; shape-dependent attributes (e.g. `Reshape(batch*seq, ...)`)
  are computed at run time from `Shape` ops.
* int8-quantized models export as `DequantizeLinear` (weights stay int8 in the file).
* `ax.onnx.load(path)` imports an ONNX model as an `nn.Module` (differentiable, fine-tunable);
  `ax.onnx.load_session(path)` / `ax.load_model("model.onnx")` give an `InferenceSession`, so `axyvora
  serve|inspect|predict|benchmark` accept `.onnx` files.
* Validated against `onnx.checker` (full check with shape inference) and ONNX Runtime outputs in the test
  suite when those packages are installed (`pip install "axyvora-ml[onnx]"`); the pure-Python round trip
  is tested without them.
* Limitations: see [docs/onnx.md](docs/onnx.md#limitations).

## 4. Completed: LLM inference, KV-cache, LoRA (milestone 2)

* `axyvora.llm`: GPT-2 / LLaMA / Mistral / Qwen2 decoder models, Hugging Face safetensors loading and saving
  (verified logit-exact and greedy-generation-identical against `transformers` 5.25 for every architecture
  and RoPE variant), pre-allocated growing KV-cache, streaming generation with HF-compatible logits
  processors, left-padded batch generation, byte-level BPE tokenizer.
* Fused attention primitive (blocked, grouped-query aware, ONNX-exportable) now backs
  `F.scaled_dot_product_attention` and `MultiheadAttention(need_weights=False)`.
* `axyvora.finetune`: LoRA (multi-adapter, merge/unmerge, save/load), freezing, pretrained loading;
  `axyvora.amp`: loss scaling and fp16 training with fp32 master weights.
* Limitations: see [docs/llm.md](docs/llm.md#limitations) (SentencePiece tokenizers, sliding-window attention,
  beam search, bf16 compute on NumPy).

## 5. Completed: serving, versioning, gRPC (milestone 3)

* Versioned endpoints with default version, weighted traffic split (A/B, canary) and sticky routing keys;
  draining version removal; admin REST API; Python management API (`add_version`, `set_traffic`, ...).
* `ModelRepository` hot reload (Triton/TF-Serving layout), zero-downtime swaps verified under concurrent load,
  failed loads keep the previous version serving.
* Authentication hooks with roles (`predict`, `admin`), `APIKeyAuth`, auth-failure metric, JSON access logs.
* KServe v2 / Open Inference Protocol over REST (JSON + binary tensor extension) and gRPC (hand-written
  protobuf schemas on the built-in codec), validated with NVIDIA's `tritonclient` HTTP and gRPC clients.
* Limitations: no TLS termination, rate limiting, `BYTES` tensors, streaming gRPC (`ModelStreamInfer`) or
  model-control (load/unload) gRPC extension; traffic splits are per server process (not shared across
  replicas).

## 6. Completed: compiler, JIT optimisation, GPU tooling (milestone 4)

* `axyvora.compiler`: CSE, affine/BatchNorm folding, LayerNorm/RMSNorm/attention fusion, element-wise fusion,
  `ax.compile`, optimised `InferenceSession`s, per-op `ExecutionProfile`. Measured CPU gains are modest for
  compute-bound models (3–9%) and larger for overhead-bound ones (12–24%); see BENCHMARKS.md.
* `axyvora.gpu`: device/memory management and CUDA-event timing; CUDA C generation for fused element-wise
  chains; float16 verified on CPU for every core op; bfloat16 precision simulation (bit-exact vs PyTorch).
* **Open:** the CPU/GPU consistency suite, GPU memory API and generated CUDA kernels are implemented and wired
  into a self-hosted GPU workflow but have **not been executed on NVIDIA hardware yet**. bfloat16 compute is
  impossible with NumPy/CuPy array types.

## 7. Completed: data pipelines and MLOps (milestone 5)

* Process-based DataLoader workers (persistent pools, ordered results, seeding, error/crash handling),
  sharded and streaming datasets with rank × worker splitting, CIFAR-10 / IMDB loaders, new transforms.
* `axyvora.tracking`: TensorBoard event writer (validated with TensorBoard's reader), experiment tracker,
  model registry (servable as a repository), drift detection (validated against SciPy), live inference
  monitoring through the model server, evaluation reports.
* Limitations: process workers re-start per epoch unless `persistent_workers=True`; tracking is file-based
  (single machine or shared file system; no tracking server / UI beyond TensorBoard); drift detection is
  univariate (per feature).

## 8. Completed: distributions, ODE solvers, batched vmap (milestone 6)

* `ax.distributions` (validated against `torch.distributions`), `ax.ode` (validated against SciPy, analytic
  sensitivities; adjoint = backprop to 1e-5), batched `vmap` (28× / 6.4× faster per-example gradients for an
  MLP / CNN), examples 23 (VAE) and 24 (system identification, neural ODE, PINN derivatives).
* Limitations: no Gamma/Beta/Dirichlet/Poisson or flows; explicit ODE methods only (no stiff solver, no
  events); vmap falls back to a loop for untraceable functions.

## 9. Completed: explainability and privacy (milestone 7)

* `ax.explain`: attributions (saliency, input×gradient, integrated gradients with completeness gap, SmoothGrad,
  heatmaps) and attacks (FGSM, PGD L∞/L2, robustness curves); example 25 incl. adversarial training.
* `ax.privacy`: DP-SGD with Poisson sampling and per-example clipping on batched vmap; RDP accountant matching
  Opacus (< 1e-8); example 26 (ε = 3, δ = 1e-5).
* Limitations: no layer-wise attribution (Grad-CAM, DeepLIFT); no certified defences; DP accounting covers DP-SGD
  only (no private hyper-parameter tuning, no PRV/GDP accountants).

## 10. Completed: distributed training and recommenders (milestone 8)

* `ax.distributed`: ring all-reduce over TCP, DDP (equals single-process training to 1e-6), sampler, launcher
  with failure propagation / restarts / timeouts; example 27.
* `ax.recommender`: sparse embeddings and lazy sparse optimizers (SparseAdam matches PyTorch), feature columns,
  MF / FM / two-tower, ranking metrics; example 28.
* Limitations: no NCCL / GPU-direct communication, no model or pipeline parallelism, no elastic resizing; no
  approximate nearest-neighbour index for large-scale retrieval (scoring is exhaustive).

## 11. Open items across the plan

* Run the hardware-gated GPU suite on an NVIDIA machine (`.github/workflows/gpu.yml`).
* Native int8 GEMM inside the NumPy runtime: int8 arithmetic is implemented and exact, and it is fast in ONNX
  Runtime. In Axyvora itself it runs on float32 BLAS and is slower than fp32 (see BENCHMARKS.md, run 3).
  Real speed needs a compiled kernel (e.g. an optional C extension or the GPU backend's int8 GEMM).
* Publish `axyvora-runtime` to PyPI alongside `axyvora-ml` (the wheel is built and tested by
  `tests/test_runtime_package.py`, not yet published).

## 12. Completed: int8 arithmetic, runtime-only wheel, API shortcuts

* `quantize(model, dtype="int8")`: int8 × int8 with exact int32 accumulation (dynamic or calibrated static
  activation scales), exported to `.axm` and to ONNX `MatMulInteger` (validated against ONNX Runtime).
* `tools/build_runtime.py` → `axyvora-runtime` wheel (NumPy only, no training code). It is tested by installing
  it in isolation and running, serving, inspecting and ONNX-exporting a quantized CNN exported by the full package.
* `ax.Sequential` / `ax.Linear` / ..., `ax.Trainer(model=, optimizer=)` with a default loss,
  `model.save("model.axm")` / `Module.load`.

## 13. Completed: model graph viewer

* `axyvora view` / `ax.viewer`: a Netron-style viewer for `.axm`, `.onnx` and live models. It provides a
  layered layout, weights in nodes, shapes on edges, node/tensor/model panels with weight statistics, search,
  SVG/PNG export and opening files. It adds a modules view, compiler-optimised graphs and per-op profiles.
* `ax.export` records module scopes, and ONNX export writes `value_info` and module-path node names.
* Not done: drawing ONNX control-flow subgraphs (`If`/`Loop` bodies are listed as attributes), and
  collapsing nested modules to a chosen depth (the modules view groups by the innermost module).

## 14. Completed: research tools

* `nn.MoE`: top-k routing, balance and z-losses, capacity, sparse and dense (exportable) dispatch.
* `ax.tune`: grid, random and TPE samplers; ASHA and median early stopping; tracker integration.
* EMA / SWA (`optim.swa_utils`, the `WeightAveraging` callback), `Trainer.lr_find`, and exact resume
  (`TrainingCheckpoint`, `fit(resume_from=)`).
* Editor autocompletion for lazily imported names.
* Not done:
  * expert parallelism across processes (MoE experts run in one process);
  * parallel or distributed trials in `tune` (trials run one after another);
  * multivariate TPE (parameters are modelled independently).
