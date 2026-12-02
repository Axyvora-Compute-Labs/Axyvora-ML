<div align="center">

# Axyvora ML

**A NumPy-native deep learning framework with a PyTorch-style API, JAX-style function transforms,
graph export, ONNX interoperability and a built-in production model server.**

[![CI](https://github.com/vishwas1234567/Axyvora-ML/actions/workflows/ci.yml/badge.svg)](https://github.com/vishwas1234567/Axyvora-ML/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)

`pip install axyvora-ml` &nbsp;·&nbsp; one required dependency: **NumPy**

</div>

```python
import axyvora as ax
import axyvora.nn as nn

model = nn.Sequential(nn.Linear(784, 256), nn.GELU(), nn.Linear(256, 10))   # PyTorch-style modules
opt = ax.optim.AdamW(model.parameters(), lr=1e-3)

loss = nn.CrossEntropyLoss()(model(x), y)
loss.backward()
opt.step()

per_example_grads = ax.vmap(ax.grad(loss_fn), in_axes=(None, 0, 0))(params, xs, ys)  # JAX-style transforms
ax.export(model, x[:1], "model.axm", dynamic_batch=True)                            # portable graph
ax.onnx.export(model, x[:1], "model.onnx", dynamic_batch=True)                      # ... or ONNX
```
```bash
axyvora serve model.axm --port 8080     # HTTP server: micro-batching, /metrics, health probes (.onnx works too)
axyvora serve --repository models/ --grpc-port 8081   # versions, A/B splits, hot reload, KServe v2 REST + gRPC
```

---

## Why Axyvora ML?

Axyvora ML is a complete, readable, dependency-light ML stack in pure Python + NumPy. It is designed for:

* **Readable internals.** Every operator is a small `forward`/`backward` pair in plain NumPy; the whole
  autograd engine is under 300 lines. Ideal for learning, research prototypes and teaching.
* **Lightweight deployment.** Train, export to a single `.axm` file, and serve it from a container that needs
  nothing but NumPy — no CUDA toolkit, no 2 GB wheels, fast cold starts. Or export to **ONNX** and run the model
  in ONNX Runtime, TensorRT, OpenVINO or a browser — still without any extra dependency at export time.
* **Correctness you can verify.** Over 320 tests, including finite-difference checks of first *and second*
  derivatives for every primitive, and a parity suite that loads PyTorch weights and matches PyTorch outputs,
  gradients and optimizer trajectories to ~1e-7.

What it is **not**: a drop-in replacement for PyTorch/JAX on GPU clusters. It runs on CPU through NumPy/BLAS
(an experimental CuPy GPU backend exists but is not yet CI-tested). See [Performance](#performance) for honest
numbers.

## Features

| Area | What you get |
|---|---|
| **Tensors & autograd** | N-d tensors over NumPy, broadcasting, advanced indexing, reverse-mode autodiff with **arbitrary-order derivatives**, hooks, `retain_grad`, version-counter safety for in-place ops, custom `Function`s, `gradcheck` / `gradgradcheck` |
| **JAX-style transforms** | `grad`, `value_and_grad`, `vjp`, `jvp`, `jacrev`/`jacfwd`, `hessian`, `vmap`, `jit`, `checkpoint`, pytrees, splittable PRNG keys, `functional_call` |
| **Neural networks** | Linear, Conv1d/2d, ConvTranspose1d/2d (groups, dilation, padding modes), pooling, BatchNorm, LayerNorm, GroupNorm, RMSNorm, Dropout, Embedding, RNN/LSTM/GRU (multi-layer, bidirectional), MultiheadAttention, Transformer encoder/decoder, 20+ activations, 16 losses — **PyTorch-compatible parameter names** |
| **Optimization** | SGD, Adam, AdamW, Adamax, NAdam, RAdam, RMSprop, Adagrad, Adadelta, Lion, L-BFGS (strong Wolfe); 10 LR schedulers; Optax-style pure functional optimizers |
| **Training** | `Trainer` with metrics, gradient accumulation & clipping, early stopping, checkpointing, CSV logging; `DataLoader` with shuffling, samplers, threaded prefetch |
| **Data** | Synthetic datasets (moons, spirals, blobs, digits images, sine series, arithmetic sequences …), MNIST / Fashion-MNIST downloaders with checksum verification, augmentations, char / word / **byte-level BPE** tokenizers |
| **Production** | Tracing JIT; `export` to `.axm` with **dynamic batch / sequence dimensions**, constant folding & DCE; thread-safe `InferenceSession`; **int8 quantization** (~4× smaller; weight-only, or int8 arithmetic exported to ONNX `MatMulInteger`); runtime-only wheel; HTTP server with dynamic micro-batching, Prometheus metrics, health/readiness probes; CLI; Dockerfile |
| **Scientific & probabilistic** | `ax.distributions` (9 distributions, reparameterised sampling, KL registry; matches `torch.distributions`), differentiable ODE solvers `ax.ode` (adaptive Dormand–Prince, RK4, adjoint method), **batched `vmap`** (28× faster per-example gradients) |
| **Explainability & privacy** | saliency, input×gradient, **integrated gradients** (with completeness check), SmoothGrad, heatmaps; **FGSM / PGD** (L∞, L2, targeted) and robustness curves; **DP-SGD** (Poisson sampling, per-example clipping, Gaussian noise) with an **RDP accountant** matching Opacus |
| **Distributed & recommenders** | multi-process **data parallelism** (ring all-reduce over TCP, `DistributedDataParallel`, `DistributedSampler`, launcher with restarts and root-cause error reporting); **sparse embedding tables** with lazy sparse optimizers, **feature columns**, matrix factorisation, factorisation machines, two-tower retrieval, ranking metrics |
| **Data & MLOps** | **process-based DataLoader workers** (persistent, ordered, seeded, crash-safe), **sharded / streaming datasets** split across ranks and workers, CIFAR-10 & IMDB loaders, ColorJitter / text transforms; experiment **tracking**, **TensorBoard** event files without TensorFlow, **model registry** with stages (servable as a repository), **drift detection** (KS, PSI, χ², JS) and live **inference monitoring**, evaluation reports |
| **Compiler & GPU** | `ax.compile`: CSE, **BatchNorm/affine folding**, **LayerNorm/RMSNorm/attention fusion**, element-wise fusion with **CUDA kernel generation**; per-op execution profiles; optimised `InferenceSession`s; CuPy backend with device/memory management, float16 everywhere, bfloat16 precision simulation, hardware-gated CPU/GPU consistency suite |
| **Serving** | Versioned models with **weighted A/B / canary traffic splits** and sticky routing keys, **hot reload** from a model repository without downtime, **API-key / custom auth** with roles, **KServe v2 / Triton protocol over REST and gRPC** (Triton clients work unchanged), per-version Prometheus metrics, JSON access logs |
| **LLMs** | GPT-2 / LLaMA / Mistral / Qwen2 from Hugging Face safetensors (logit-exact vs `transformers`), pre-allocated **KV-cache**, grouped-query attention, fused memory-efficient attention, streaming generation with temperature / top-k / top-p / repetition penalty, left-padded batches, byte-level BPE tokenizer |
| **Fine-tuning** | **LoRA** with multiple named adapters, merge/unmerge, adapter save/load (KB-sized files); freeze/unfreeze by regex; pretrained loading with renaming; **mixed precision** (fp16 + fp32 master weights + dynamic loss scaling) |
| **ONNX** | Dependency-free **export to ONNX** (opset 17, dynamic dims, intermediate shapes and module-path node names for viewers, int8 via `DequantizeLinear` / `MatMulInteger`, 102 ops) and **import** of ONNX files as trainable `nn.Module`s or `InferenceSession`s; `axyvora serve/convert model.onnx`; verified against ONNX Runtime |
| **Model viewer** | `axyvora view model.onnx` (or `.axm`, or a live `nn.Module`): a Netron-style interactive graph in the browser. It shows weights inside their nodes and shapes on the edges, and has node, tensor and model panels with weight statistics and histograms, search, and SVG/PNG export. It adds a **modules view**, **compiler-optimised graphs** and **per-op timings**. The page is self-contained and needs NumPy only |
| **Safe I/O** | Pickle-free checkpoints (`ax.save`/`ax.load`), native **safetensors** reader/writer (incl. bfloat16), atomic writes |
| **Classical ML** | Linear/Ridge/Lasso/ElasticNet/Logistic regression, k-NN, Gaussian NB, decision trees, random forests, gradient boosting, k-means, DBSCAN, PCA, scalers, encoders, pipelines, CV, grid search |
| **Tooling** | Op-level profiler (forward + backward), `summary()`, metrics (accuracy … ROC-AUC, R²) |

## Installation

```bash
pip install axyvora-ml            # core: NumPy only
pip install "axyvora-ml[fast]"    # + SciPy for a faster exact erf (GELU)
pip install "axyvora-ml[onnx]"    # + onnx / onnxruntime, to run exported ONNX files (export itself needs neither)
pip install "axyvora-ml[dev]"     # + pytest, ruff, build
```

For inference-only machines, `python tools/build_runtime.py` builds `axyvora-runtime`, a 157 kB wheel
(NumPy only). It runs and serves exported `.axm` models without the training packages; see
[docs/deployment.md](docs/deployment.md#runtime-only-package).

From source:

```bash
git clone https://github.com/vishwas1234567/Axyvora-ML.git
cd Axyvora-ML
pip install -e ".[dev]"
pytest
```

Python 3.9 – 3.13, NumPy ≥ 1.23 (tested with 1.23, 1.26 and 2.x).

## A tour in four minutes

### 1. PyTorch-style training

```python
import axyvora as ax
import axyvora.nn as nn
from axyvora.data import DataLoader, TensorDataset, datasets
from axyvora.train import Trainer, EarlyStopping

x, y = datasets.make_spirals(1500, n_classes=3, seed=0)
loader = DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True)

model = nn.Sequential(nn.Linear(2, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 3))
trainer = Trainer(model, ax.optim.AdamW(model.parameters(), lr=3e-3), nn.CrossEntropyLoss(),
                  metrics=["accuracy"], callbacks=[EarlyStopping(monitor="loss", patience=10)])
trainer.fit(loader, epochs=50)
```

Shortcuts: every `nn` layer, loss and container is also available at the top level (`ax.Sequential`,
`ax.Linear`, `ax.ReLU`, ...), as is `ax.Trainer`. `ax.Trainer(model=model, optimizer=opt)` without a loss uses
cross-entropy for integer targets and MSE otherwise. After the model has been called once, `model.save("model.axm")`
exports it for `ax.load_model` (`.onnx`, `.safetensors` and `.axs` work too).

### 2. JAX-style functional programming

```python
import axyvora as ax
import axyvora.optim.functional as axo

X, Y = (ax.tensor(a) for a in ax.data.datasets.make_spirals(300, seed=0))
k1, k2 = ax.random.split(ax.random.key(0))
params = {"w1": ax.random.normal(k1, (2, 64)), "b1": ax.zeros(64), "w2": ax.random.normal(k2, (64, 3)) * 0.1}

def loss_fn(params, x, y):
    h = ax.tanh(x @ params["w1"] + params["b1"])
    return ax.nn.functional.cross_entropy(h @ params["w2"], y)

tx = axo.chain(axo.clip_by_global_norm(1.0), axo.adam(1e-2))
opt_state = tx.init(params)

@ax.jit                                   # traced once, then replayed as a graph
def train_step(params, opt_state, x, y):
    loss, grads = ax.value_and_grad(loss_fn)(params, x, y)
    updates, opt_state = tx.update(grads, opt_state, params)
    return axo.apply_updates(params, updates), opt_state, loss

for _ in range(200):
    params, opt_state, loss = train_step(params, opt_state, X, Y)

ax.grad(ax.grad(lambda x: x ** 3))(2.0)                             # 12.0: derivatives of derivatives
H = ax.hessian(lambda b: loss_fn({**params, "b1": b}, X, Y))(params["b1"])       # exact 64x64 Hessian
per_example = ax.vmap(ax.grad(loss_fn), in_axes=(None, 0, 0))(params, X[:8], Y[:8])  # per-example grads
```

### 3. Export, quantize, serve

```python
from axyvora.quantization import quantize_dynamic

qmodel = quantize_dynamic(model)                      # int8 weights, ~4x smaller
ax.export(qmodel, x[:1], "spirals.axm", dynamic_batch=True, metadata={"classes": 3})

session = ax.load_model("spirals.axm")                # runs without the Python model code
probs = session.run(x[:10])
```

```bash
axyvora serve spirals=spirals.axm --host 0.0.0.0 --port 8080
curl -s localhost:8080/v1/models/spirals:predict -d '{"inputs": [[0.1, -0.4]]}'
# {"outputs": {"output": [[...]]}, "model": "spirals", "latency_ms": 0.4}
```

### 4. ONNX in and out

```python
ax.onnx.export(qmodel, x[:1], "spirals.onnx", dynamic_batch=True)  # for ONNX Runtime, TensorRT, OpenVINO ...

net = ax.onnx.load("spirals.onnx")                # any ONNX file -> nn.Module: run, differentiate, fine-tune
onnx_probs = ax.load_model("spirals.onnx").run(x[:10])   # ... or an InferenceSession (dynamic batch kept)
```

See [docs/onnx.md](docs/onnx.md) for operator coverage and limitations.

```bash
axyvora view spirals.onnx            # interactive graph in the browser (Netron-style); -o spirals.html to save
axyvora view spirals.axm --profile   # ... with per-op timings, or --optimize for the compiled graph
```

See [docs/viewer.md](docs/viewer.md). `python tools/export_sample_models.py` writes seven ready-made sample
models (`.onnx` + `.axm`) for trying the viewer or Netron.

## Examples

Every example is self-contained, needs no downloads, and **asserts that it actually learned** — run them all
with `python examples/run_all.py`.

| # | Example | Use case | Result (measured) |
|---|---|---|---|
| 01 | [quickstart](examples/01_quickstart.py) | autograd, modules, optimizers | recovers true weights |
| 02 | [classification_trainer](examples/02_classification_trainer.py) | tabular classification, `Trainer`, callbacks | 100% val. accuracy on 3 spirals |
| 03 | [cnn_image_classification](examples/03_cnn_image_classification.py) | computer vision, augmentation, export (`--mnist` for real MNIST) | 97.7% test accuracy |
| 04 | [transformer_arithmetic](examples/04_transformer_arithmetic.py) | GPT-style decoder, autoregressive decoding | 100% on held-out additions |
| 05 | [char_lstm_textgen](examples/05_char_lstm_textgen.py) | language modelling, sampling | loss 3.46 → 0.10 |
| 06 | [autoencoder_anomaly_detection](examples/06_autoencoder_anomaly_detection.py) | unsupervised anomaly detection | ROC-AUC 0.82 |
| 07 | [gan_2d](examples/07_gan_2d.py) | generative adversarial training | 8/8 modes covered |
| 08 | [time_series_forecasting](examples/08_time_series_forecasting.py) | multi-step forecasting with GRU | MAE 4.6× better than naive |
| 09 | [jax_style_functional](examples/09_jax_style_functional.py) | grad / vmap / jit / hessian | jit 1.9× faster step |
| 10 | [physics_informed_nn](examples/10_physics_informed_nn.py) | PINN, 2nd derivatives in the loss, L-BFGS | max error 5e-6 |
| 11 | [reinforcement_learning](examples/11_reinforcement_learning.py) | policy gradients (REINFORCE) on cart-pole | balances 450+ steps |
| 12 | [recommender_matrix_factorization](examples/12_recommender_matrix_factorization.py) | recommender systems | RMSE 0.47 vs 0.76 baseline |
| 13 | [graph_neural_network](examples/13_graph_neural_network.py) | semi-supervised GCN | 99% vs 53% for an MLP |
| 14 | [classical_ml](examples/14_classical_ml.py) | sklearn-style estimators, CV, grid search | — |
| 15 | [export_quantize_serve](examples/15_export_quantize_serve.py) | int8 quantization, `.axm`, HTTP serving | 1062 kB → 271 kB, same accuracy |
| 16 | [text_classification](examples/16_text_classification.py) | BPE tokenizer + Transformer | 99.9% vs 50% for bag-of-words |
| 17 | [onnx_interop](examples/17_onnx_interop.py) | ONNX export (fp32 + int8), ONNX Runtime, import + fine-tune | ORT matches to 4e-6; int8 ONNX 22 kB vs 75 kB |
| 18 | [llm_generation](examples/18_llm_generation.py) | LLaMA-style LM, KV-cache, sampling, streaming, HF checkpoints (`--hf DIR`) | KV-cache 2.3× faster decoding |
| 19 | [lora_finetuning](examples/19_lora_finetuning.py) | LoRA adapters: fine-tune 15% of parameters, save/reload/merge | adapter 102 kB vs 578 kB model |
| 20 | [serving_versions_ab](examples/20_serving_versions_ab.py) | model repository, canary split, API keys, hot reload, REST + gRPC | new version loaded under load, 0 errors |
| 21 | [compile_and_gpu](examples/21_compile_and_gpu.py) | `ax.compile`, op profile, GPU training (fp16 mixed precision on CPU without a GPU) | 29 → 11 graph nodes |
| 22 | [cifar10_data_mlops](examples/22_cifar10_data_mlops.py) | sharded streaming + process workers + augmentation, tracking, TensorBoard, report, registry, drift (`--cifar10` for real data) | 0.87 test accuracy (synthetic); drift detected |
| 23 | [vae](examples/23_vae.py) | variational autoencoder with `ax.distributions` | 144 → 16-d latent, recon. 0.08 vs 0.12 |
| 24 | [scientific_ml](examples/24_scientific_ml.py) | ODE system identification, neural ODE (adjoint), batched PINN derivatives | parameters recovered to 0.01 |
| 25 | [explain_and_robustness](examples/25_explain_and_robustness.py) | saliency, integrated gradients, FGSM/PGD, adversarial training | PGD acc. at ε=0.1: 0.01 → 0.25 after adv. training |
| 26 | [dp_training](examples/26_dp_training.py) | DP-SGD with privacy accounting | 0.69 accuracy at ε=3, δ=1e-5 (0.89 non-private) |
| 27 | [distributed_training](examples/27_distributed_training.py) | 4-process data-parallel training | equals single-process training to 7e-7 |
| 28 | [recommender_and_tabular](examples/28_recommender_and_tabular.py) | MF, two-tower retrieval, feature columns + FM click prediction | hit rate@10 0.63 (random 0.04); AUC 0.72 |

## Performance

Axyvora executes every op with NumPy (and its BLAS). Measured with
[`benchmarks/run_benchmarks.py`](benchmarks/run_benchmarks.py) on a 4-vCPU x86-64 cloud VM, NumPy 2.5 (OpenBLAS),
PyTorch 2.15 CPU for reference (median step times; lower is better):

| Workload | Axyvora ML | PyTorch (CPU) |
|---|---|---|
| MLP train step, 128×784 → 512 → 256 → 10, Adam | 4.6 ms | 2.3 ms |
| CNN train step, 32×1×28×28, two 3×3 convs + pooling | 24.7 ms | 6.0 ms |
| Transformer encoder layer train step, 16×64×128 | 25.7 ms | 7.8 ms |
| Small functional MLP step (overhead-bound): eager → `ax.jit` | 0.77 → 0.36 ms | — |
| MLP inference, batch 64 (`InferenceSession`) | 0.39 ms | — |

Rules of thumb: dense layers run within ~2× of PyTorch CPU; convolutions and attention are 3–4× slower;
`ax.jit` pays off when per-op Python overhead dominates (small tensors, RL, control loops). See
[docs/performance.md](docs/performance.md) for profiling and tuning tips.

## How it works

```
 Python API (ax.*, nn, optim, data, train, ml)
        │
 Tensor ──► Function.apply ──► forward(NumPy arrays)        ◄── every primitive is one class
        │         │
        │         ├─ records a Context node (autograd graph)  ──► engine: reverse topological sweep,
        │         │                                                  backward written in Tensor ops
        │         └─ notifies an observer  ──► Tracer (jit / export)  ──► Graph IR ──► Executor / .axm
        │                                  └─► Profiler
        ▼
 NumPy (CPU)  ·  CuPy (experimental GPU)
```

Because every backward rule is itself written with differentiable tensor operations, gradients are
differentiable too (Hessians, PINNs, gradient penalties, meta-learning), and the tracer can capture complete
training steps — forward, backward and optimizer update — as one replayable graph. Details:
[docs/architecture.md](docs/architecture.md).

## Coming from PyTorch or JAX?

Most code ports by renaming `torch` → `ax`. The main differences are listed in
[docs/coming-from-pytorch.md](docs/coming-from-pytorch.md); the most important ones:

* Reductions follow NumPy/JAX: `x.max(axis=1)` returns values only (use `argmax` / `topk` for indices).
  `dim=` and `keepdim=` are accepted as aliases.
* `x.repeat(n, axis)` is NumPy's repeat; PyTorch's `repeat` is `x.tile(...)`.
* No in-place autograd on non-leaf tensors; use functional updates `y = x.at[idx].set(v)`.
* Python floats are weakly typed: `float32_tensor * 2.0` stays `float32`; new tensors default to `float32`.

## Project status and roadmap

`0.1.0` is the first public release. The API follows PyTorch/NumPy/JAX conventions and is expected to stay stable,
but may still change before `1.0`. ONNX export/import, LLM inference and LoRA fine-tuning are available on
`main` (unreleased), as are versioned serving with A/B splits, hot reload, auth and gRPC, and the graph
compiler and GPU tooling, the data-pipeline / MLOps tooling, distributions, ODE solvers and batched `vmap`, explainability / differential privacy, and distributed
training / recommender systems. Remaining work (see ROADMAP.md): distributions/ODE/`vmap`, explainability and privacy, distributed
training and recommenders. See
[ROADMAP.md](ROADMAP.md) for the engineering plan and [docs/roadmap.md](docs/roadmap.md) — contributions are
very welcome.

## Contributing

Bug reports, docs and code are all welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). Please read our
[Code of Conduct](CODE_OF_CONDUCT.md) and report security issues privately as described in
[SECURITY.md](SECURITY.md).

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
