# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org).

## [Unreleased]

### Added

- **Mixture of Experts** — `nn.MoE(d_model, d_hidden, num_experts, top_k)`: a linear router with top-k routing
  (Switch / GShard / Mixtral), renormalised gates, optional SwiGLU experts, and a capacity factor that drops
  overflow tokens (counted in `moe.dropped`). It adds a Switch load-balancing loss and an ST-MoE router
  z-loss (`moe.aux_loss`, `nn.moe_aux_loss(model)`). Sparse dispatch is used for training; dense dispatch
  gives identical results and is used automatically for export, so MoE models export to `.axm` and ONNX.
- **Hyperparameter search** — `ax.tune.run(objective, space, sampler="tpe"|"random"|"grid",
  scheduler=tune.ASHA()|tune.MedianStopping())`. Search spaces use `uniform`, `loguniform`, `randint` and
  `choice`/`grid`. The TPE sampler uses Thompson sampling for categorical parameters. Early stopping works
  through `trial.report(value, step)`. Searches are seeded and reproducible, failed trials are recorded
  with their tracebacks, trials can be logged to an experiment tracker, and results export to CSV
  (`Study.to_csv`). Not part of the runtime-only package.
- **Weight averaging** — `ax.optim.swa_utils` (`AveragedModel`, `get_ema_multi_avg_fn`, `SWALR`, `update_bn`;
  same API as `torch.optim.swa_utils`) and the `WeightAveraging("ema"|"swa")` Trainer callback.
- **Trainer** — `fit(resume_from=path)` and the `TrainingCheckpoint` callback resume an interrupted run
  exactly. The saved state includes the epoch, the history and the RNG state, so the result equals that of an
  uninterrupted run. `Trainer.lr_find()` runs the learning-rate range test, restores all state afterwards
  and suggests a learning rate.
- **Editor autocompletion** — lazily imported names (`ax.nn`, `ax.tune`, `ax.Linear`, `ax.MoE`, `ax.Trainer`,
  ...) are visible to static analysers through a `TYPE_CHECKING` import block, and to REPLs and Jupyter
  through `__dir__`. Verified with Jedi.
- `docs/research.md`, `tests/test_research_features.py` (32 tests).

- **Model graph viewer** — `axyvora view model.onnx|model.axm` (or `ax.viewer.serve(module, example_inputs=x)`)
  opens a Netron-style interactive graph in the browser. Weights are listed inside their nodes and shapes are
  labelled on the edges. Node, tensor and model panels show attributes, weight statistics, histograms and
  values. It also has search, category highlighting, a light/dark theme, SVG/PNG export, and opening or
  dropping other files. Beyond Netron it offers a **modules view** (one box per module call), `--optimize`
  (the graph after compiler fusion) and `--profile` (per-op timings overlaid). `-o page.html` writes one
  self-contained file. Pure Python/NumPy layered layout; part of the runtime-only package; tested in
  headless Chrome when available (`tests/test_viewer.py`).
- **Module scopes in exported graphs** — `ax.export` records which module ran each op (`Node.scope`,
  `ExportedProgram.modules`, stored in `.axm`; old files still load). ONNX node names carry the path
  (`/encoder/layers/0/self_attn/MatMul_12`).
- **ONNX `value_info`** — exported ONNX files record the dtype and shape of intermediate tensors (dynamic axes
  by name; value-dependent shapes left unknown), so Netron shows shapes. `ExportedProgram.value_shapes()`
  exposes the same inference. Disable with `ax.onnx.export(..., value_info=False)`.
- `tools/export_sample_models.py` — trains and exports seven sample models (MLP, CNN, int8 CNN, conv
  autoencoder, transformer classifier, Llama-style LM, GRU) to `.onnx` + `.axm` + viewer pages, checked with
  `onnx.checker` and ONNX Runtime.

- **Int8 arithmetic** — `ax.quantization.quantize(model, dtype="int8", mode="dynamic"|"static"|"weight_only")`.
  The dynamic and static modes replace `Linear` layers with `Int8QuantizedLinear` (op `Int8Linear`): int8
  activations (per-row dynamic, or calibrated static scale) × int8 weights with exact int32 accumulation, then
  rescaling. Exports to `.axm` and to ONNX `MatMulInteger`; 1.25–1.7× faster than fp32 in ONNX Runtime. In
  Axyvora's NumPy runtime it is *slower* than fp32 (no int8 GEMM in NumPy; see BENCHMARKS.md).
  `weight_only` is the previous `quantize_dynamic` behaviour.
- **Runtime-only package** — `tools/build_runtime.py` builds an `axyvora-runtime` wheel (157 kB, NumPy only)
  with `load_model` / `InferenceSession`, the graph compiler, serving (HTTP / gRPC), the CLI and ONNX export of
  `.axm` files, without the training packages. Importing an omitted module raises a clear error.
- **API shortcuts** — `ax.Sequential`, `ax.Linear`, `ax.ReLU`, ... (every `nn` class at the top level),
  `ax.Trainer`, and callbacks. `Trainer(model=, optimizer=)` without a loss picks cross-entropy for integer
  targets and MSE otherwise. `Module.save(path)` writes `.axm` / `.onnx` (input shape inferred from the
  last call) or `.safetensors` / `.axs` weights. `Module.load(path)` reads the weight formats.
- **ONNX export** — `ax.onnx.export(model_or_program_or_axm, example_inputs, path)` writes ONNX opset 17 with
  no dependency on the `onnx` package (built-in protobuf codec). 102 Axyvora ops are lowered, dynamic
  dimensions become `dim_param`s with run-time `Shape` arithmetic, NumPy dtype promotion is reproduced with
  `Cast`s, int8-quantized weights are kept via `DequantizeLinear`. Custom ops: `ax.onnx.register_op`.
- **Distributed training** (`ax.distributed`) — TCP process groups, ring all-reduce, broadcast, all-gather,
  barrier, `DistributedDataParallel`, `DistributedSampler`, `save_on_rank0`, `launch` (failure propagation with
  root cause, restarts, collective timeouts); example 27.
- **Recommenders & tabular** (`ax.recommender`) — `SparseEmbedding`, `EmbeddingBag`, `SparseSGD` /
  `SparseAdagrad` / `SparseAdam`, feature columns + `FeatureSpace` / `DenseFeatures`, `MatrixFactorization`,
  `FactorizationMachine`, `TwoTower`, ranking metrics and evaluation helpers; example 28.
- **Explainability & robustness** (`ax.explain`) — saliency, input×gradient, integrated gradients with
  completeness gap, SmoothGrad, attribution heatmaps, FGSM, PGD (L∞/L2, targeted), robustness curves; example 25.
- **Differential privacy** (`ax.privacy`) — `DPOptimizer` (DP-SGD), `PoissonSampler`, `per_sample_gradients`,
  `clip_per_sample`, `RDPAccountant` / `compute_rdp` / `rdp_to_epsilon` / `get_noise_multiplier` (validated
  against Opacus); example 26.
- **Probabilistic & scientific** — `ax.distributions` (Normal, LogNormal, Uniform, Exponential, Laplace,
  Bernoulli, Categorical, MultivariateNormal, Independent; `kl_divergence` / `register_kl`), `ax.ode`
  (`odeint` with dopri5 / rk4 / midpoint / euler, `odeint_adjoint`), batched `vmap` (trace once, batching
  rules, per-op loop for the rest, `method="loop"`); examples 23 (VAE) and 24 (scientific ML).
- **Data pipelines** — `DataLoader(worker_type="process", persistent_workers=True, worker_init_fn=...,
  multiprocessing_context=..., timeout=...)` with ordered results, per-worker seeds, worker traceback
  propagation and crash detection; `get_worker_info`; `ShardedDataset` / `StreamingDataset` / `write_shards`
  (npz/npy/jsonl/csv/txt, rank × worker splitting, per-epoch shuffling); `datasets.CIFAR10` (binary format,
  no pickle) and `datasets.IMDB`; `ColorJitter`, `Tokenize`, `PadOrTruncate`.
- **MLOps** (`axyvora.tracking`) — `SummaryWriter` (TensorBoard event files, no TF dependency), `Tracker` /
  `Run` experiment tracking with `TrackingCallback` / `TensorBoardCallback`, `ModelRegistry` (stages,
  history, checksums, serving-repository layout), `DriftDetector` (KS, PSI, chi-square, JS),
  `InferenceMonitor` with server integration (`monitors=`, drift gauges on `/metrics`,
  `/v1/models/<name>/monitoring`), `evaluate_classification` / `evaluate_regression` reports; example 22.
- **Compiler** (`axyvora.compiler`, `ax.compile`) — CSE, affine/BatchNorm folding into `Conv2d`/`Linear`,
  LayerNorm/RMSNorm fusion (`FusedLayerNorm`, `FusedRMSNorm` with differentiable backward), attention-pattern
  fusion, element-wise fusion with buffer reuse (CPU) and generated CUDA kernels (GPU); `ExecutionProfile`
  per-op profiling; `InferenceSession(..., optimize=True)` / `load_model(..., optimize=True)`.
- **GPU** (`axyvora.gpu`) — device properties, synchronisation, memory statistics/limits/cache release,
  CUDA-event timing; CPU/GPU consistency test suite (hardware-gated) and a self-hosted `GPU` CI workflow;
  float16 forward/backward test suite on CPU; `dtypes.round_to_bfloat16`; example 21.
- **Serving** — model versions with weighted traffic splitting and sticky `X-Routing-Key` routing;
  `ModelRepository` hot reload (load / reload / drain-and-unload without downtime; broken files keep the old
  version serving; `traffic.json`); admin endpoints (`/traffic`, `/default`, version unload, repository
  reload); pluggable authentication with roles and `APIKeyAuth`; KServe v2 / Open Inference Protocol over REST
  (incl. Triton's binary tensor extension) and gRPC (`grpc_port=`, `GrpcClient`), validated with
  `tritonclient`; per-version Prometheus series; JSON access logs; CLI `serve --repository/--grpc-port`, keys
  from `AXYVORA_API_KEYS` / `AXYVORA_ADMIN_KEYS`; `axyvora-ml[grpc]` extra; example 20.
- **LLM inference** (`axyvora.llm`) — `CausalLM` for GPT-2 and LLaMA-family (LLaMA, Mistral, Qwen2)
  architectures with RoPE (incl. `linear` / `llama3` scaling), grouped-query attention and a pre-allocated
  KV-cache; `generate` / `stream_generate` / `stream_text` with temperature, top-k, top-p, repetition penalty,
  EOS handling and left-padded batches; Hugging Face `from_pretrained` / `save_pretrained` (safetensors,
  sharded, bf16/fp16) verified logit-exact against `transformers`; byte-level BPE `ByteLevelBPETokenizer`.
- **Fused attention** — `F.scaled_dot_product_attention` and `nn.MultiheadAttention(need_weights=False)` run
  as one memory-efficient primitive (blocked queries, native grouped-query attention, saved probabilities for
  backward, differentiable to any order, ONNX lowering).
- **Fine-tuning** (`axyvora.finetune`) — LoRA layers with multiple named adapters, merge/unmerge,
  `merge_and_unload`, adapter save/load; `freeze` / `unfreeze` by regex; `load_pretrained` with renaming.
- **Mixed precision** (`axyvora.amp`) — `GradScaler` (dynamic loss scaling) and `MixedPrecisionOptimizer`
  (float16 model, float32 master weights).
- Examples 18 (LLM generation) and 19 (LoRA fine-tuning); `docs/llm.md`.
- **ONNX import** — `ax.onnx.load(path)` returns a trainable `nn.Module` (`OnnxModel`) covering 107 ONNX
  operators; `ax.onnx.load_session` / `ax.onnx.load_program` trace it into an `InferenceSession` /
  `ExportedProgram` with dynamic dimensions preserved.
- `ax.load_model`, the HTTP server and the CLI (`serve`, `inspect`, `predict`, `benchmark`) accept `.onnx`
  files; new `axyvora convert` command (`.axm` ↔ `.onnx`).
- `ExportedProgram.load()` / `ExportedProgram.from_bytes()` read `.axm` files back; `.axm` manifests record
  the example sizes of dynamic dimensions (`example_dims`, optional — older files still load).
- `axyvora-ml[onnx]` extra (onnx + onnxruntime) for validating and running exported files.
- Example 17 (`examples/17_onnx_interop.py`), `docs/onnx.md`, ONNX benchmarks, `ROADMAP.md`,
  `ARCHITECTURE.md`, `API_REFERENCE.md`, `BENCHMARKS.md`.

### Fixed

- Files written by `ax.export(...).save`, `ax.onnx.export(path=...)`, `ax.save` and dataset downloads were
  created with mode `0600` (owner only) because of the temporary file used for atomic writes; they now get the
  usual permissions from the umask (e.g. `0644`).
- Shape probing during ONNX export ran random ops (e.g. training-mode dropout) on the global generator and
  advanced it; the generator state is now restored. `test_imported_model_is_trainable_and_matches_gradients`
  relied on that hidden state (it fitted random targets and passed or failed depending on test order); it now
  seeds explicitly and fits a learnable target.

### Changed

- `import axyvora` no longer imports `nn`, `optim`, `data`, `train` and the other training / research
  subpackages eagerly; they load on first attribute access (`ax.nn`) or import, unchanged for users.

### Fixed

- CIFAR-10 / IMDB MD5 checksums verified against the real archives; the opt-in network test passes.
- `Trainer.fit` crashed on loaders over iterable (streaming) datasets (called `len()` on them).
- `DataLoader` ignored `transform` for iterable datasets.
- Compiler development: the affine-folding pass never reached a fixpoint on `Conv2d` + bias (caught before
  release); fixpoint loops now raise instead of hanging.
- Serving: the repository poller no longer resets a traffic split set through the API when there is no
  `traffic.json` (found by example 20 before release).
- `llm.generate`: passing `eos_token_id=None` explicitly now disables early stopping instead of falling back
  to the model's EOS token.
- `ax.export` / `InferenceSession`: constant-folded 0-d values and 0-d inputs came back with shape `(1,)`
  instead of `()`.

## [0.1.0] - 2026-12-02

First public release.

### Added

- **Core**: `Tensor` over NumPy with broadcasting, advanced indexing, weakly-typed scalars, functional index
  updates (`x.at[i].set(v)`), version-counter protection for in-place ops, hooks, `retain_grad`, pickling.
- **Autograd**: reverse-mode engine with arbitrary-order derivatives, graph pruning, in-place gradient
  accumulation, custom `Function`s, `gradcheck` / `gradgradcheck`.
- **Function transforms**: `grad`, `value_and_grad`, `vjp`, `jvp`, `jacrev`, `jacfwd`, `hessian`, `vmap`,
  `checkpoint`, `functional_call`, pytrees, splittable PRNG keys.
- **JIT & export**: tracing `jit` with per-signature caching and purity checks; `export` to `.axm` with dynamic
  dimensions, constant folding and DCE; thread-safe `InferenceSession`.
- **nn**: linear, convolution (1d/2d, transposed, groups, dilation, padding modes), pooling, normalisation
  (Batch/Layer/Group/Instance/RMS), dropout, embedding, RNN/LSTM/GRU, multi-head attention, Transformer
  encoder/decoder, 25+ activations, 16 losses, PyTorch-compatible parameter names and initialisation.
- **optim**: SGD, Adam, AdamW, Adamax, NAdam, RAdam, RMSprop, Adagrad, Adadelta, Lion, L-BFGS; 10 LR
  schedulers; Optax-style functional optimizers and schedules.
- **Training**: `Trainer` with metrics, gradient accumulation/clipping and callbacks (early stopping,
  checkpointing, CSV logging, NaN termination).
- **Data**: `Dataset`/`DataLoader` with samplers and threaded prefetch, augmentations, synthetic datasets,
  MNIST / Fashion-MNIST downloaders with checksums, char/word/byte-level BPE tokenizers.
- **Production**: int8 weight quantization, HTTP model server with micro-batching, Prometheus metrics and
  health probes, Python client, `axyvora` CLI (`info`, `serve`, `inspect`, `predict`, `benchmark`), Dockerfile.
- **I/O**: pickle-free `save`/`load`, native safetensors reader/writer (incl. bfloat16), checkpoints.
- **Classical ML**: linear models, k-NN, naive Bayes, decision trees, random forests, gradient boosting,
  k-means, DBSCAN, PCA, preprocessing, pipelines, cross-validation, grid search.
- **Tooling**: op-level profiler, model summary, metrics library.
- 16 runnable examples, benchmarks, documentation, CI.

### Known limitations

- CPU execution via NumPy; the CuPy GPU backend is experimental and not covered by CI.
- `vmap` maps with a Python loop; `jacfwd` shares `jacrev`'s implementation.
- Exported graphs cannot have dynamic dimensions that change the op structure (e.g. Python loops over time).
