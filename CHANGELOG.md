# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org).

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
