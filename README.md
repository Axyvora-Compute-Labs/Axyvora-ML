<div align="center">

# Axyvora ML

### Deep learning you can read from end to end.

A complete ML stack in Python and NumPy. It has PyTorch-style modules, JAX-style transforms,
research tools (Mixture-of-Experts, hyperparameter search, EMA and SWA), and everything needed to
ship a model: export, int8, ONNX, a model server and a graph viewer.

[![CI](https://github.com/vishwas1234567/Axyvora-ML/actions/workflows/ci.yml/badge.svg)](https://github.com/vishwas1234567/Axyvora-ML/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)

**1** required dependency (NumPy) &nbsp;·&nbsp; **860+** tests &nbsp;·&nbsp; **28** examples that check their own results
&nbsp;·&nbsp; **157 kB** inference wheel &nbsp;·&nbsp; **102** ONNX ops

[Tour](#a-tour-in-four-minutes) · [Docs](docs/index.md) · [Research tools](docs/research.md) ·
[Model viewer](docs/viewer.md) · [Examples](#examples) · [Benchmarks](#performance)

</div>

---

```python
import axyvora as ax

model = ax.Sequential(ax.Linear(784, 256), ax.GELU(), ax.MoE(256, 512, num_experts=8, top_k=2), ax.Linear(256, 10))
trainer = ax.Trainer(model, ax.optim.AdamW(model.parameters(), lr=3e-4),
                     callbacks=[ax.WeightAveraging("ema"), ax.TrainingCheckpoint("run/state.axc")])
trainer.fit(train, epochs=20, resume_from="run/state.axc")     # resumes exactly where a crash left off

model.save("model.onnx")                                       # or .axm, then: axyvora serve / axyvora view
```

## The idea

Most frameworks ask you to trust a large compiled core. Axyvora takes a different trade-off: every
operator is a short `forward` / `backward` pair written in NumPy, and the autograd engine is about
300 lines, so you can step through anything in a debugger. Three rules follow from that:

1. **Nothing hidden.** No C extensions and no code generation that you have to take on trust. If a
   gradient looks wrong, you can open the file and read the rule that produced it.
2. **Prove it.** Finite-difference checks of first *and second* derivatives for every primitive.
   Parity suites against PyTorch, `transformers`, ONNX Runtime and Opacus. Examples fail if they
   don't learn.
3. **Small to ship.** Train with the full package, then deploy a single `.axm` file into a
   container that needs only NumPy. Or export to ONNX and run anywhere ONNX runs.

It is **not** a replacement for PyTorch or JAX on GPU clusters. It runs on CPU through NumPy and
BLAS. A CuPy GPU backend exists, but its tests run only on CUDA hardware, which CI doesn't have.
The [numbers below](#performance) show the costs.

## What's inside

### 🔬 Research
| | |
|---|---|
| **Autodiff** | Reverse mode to **any order**, so you can take gradients of gradients. Also hooks, `retain_grad`, custom `Function`s, `gradcheck` / `gradgradcheck`, and version counters that catch unsafe in-place edits |
| **Transforms** | `grad`, `value_and_grad`, `vjp`, `jvp`, `jacrev` / `jacfwd`, `hessian`, **batched `vmap`** (28× faster per-example gradients), `jit`, `checkpoint`, pytrees and splittable PRNG keys |
| **Mixture of Experts** | `nn.MoE`: top-k routing (Switch, GShard, Mixtral), load-balancing loss, router z-loss, a per-expert token limit, and SwiGLU experts. Each expert processes only its own tokens, and MoE models still export to `.axm` and ONNX |
| **Hyperparameter search** | `ax.tune`: grid, random and **TPE** search, plus **ASHA** and median stopping to end weak trials early. Seeded, logged to the experiment tracker, and exportable to CSV |
| **Training science** | **EMA / SWA** (`AveragedModel`, `SWALR`, `update_bn`), the **LR range test** (`trainer.lr_find`), **exact resume** with saved RNG state, gradient accumulation and clipping, and mixed precision |
| **Scientific ML** | `ax.distributions` (matches `torch.distributions`), differentiable ODE solvers (Dormand–Prince, RK4, adjoint), PINNs |
| **Trust & safety** | Integrated gradients, SmoothGrad, saliency; FGSM / PGD attacks and robustness curves; **DP-SGD** with an RDP accountant that matches Opacus |

### 🧱 Build
| | |
|---|---|
| **Layers** | Linear, Conv1d/2d, ConvTranspose, pooling, BatchNorm / LayerNorm / GroupNorm / RMSNorm, RNN / LSTM / GRU, MultiheadAttention, Transformer, MoE; 20+ activations and 16 losses. **Parameter names match PyTorch** |
| **Optimizers** | SGD, Adam(W), Adamax, NAdam, RAdam, RMSprop, Adagrad, Adadelta, Lion, L-BFGS; 10 LR schedulers; Optax-style functional optimizers |
| **LLMs** | GPT-2, LLaMA, Mistral and Qwen2 from Hugging Face safetensors (logits exactly match `transformers`), KV-cache, grouped-query attention, streaming sampling, **LoRA** with multiple named adapters |
| **Data** | Process-based loader workers, sharded and streaming datasets, MNIST / CIFAR-10 / IMDB loaders with checksum checks, augmentations, byte-level BPE |
| **Scale out** | Multi-process data parallelism (ring all-reduce, `DistributedDataParallel`, launcher with restarts); sparse embeddings and recommender models |
| **Classical ML** | Linear models, trees, forests, gradient boosting, k-means, DBSCAN, PCA, pipelines, cross-validation |

### 🚀 Ship
| | |
|---|---|
| **Export** | `.axm` graphs with dynamic batch and sequence dimensions; constant folding; a thread-safe `InferenceSession` |
| **Compile** | `ax.compile`: BatchNorm folding, norm and attention fusion, element-wise fusion with CUDA kernel generation, per-op profiles |
| **Quantize** | int8 weights (about 4× smaller), or full int8 arithmetic exported to ONNX `MatMulInteger` |
| **ONNX** | Export (opset 17) with no extra packages, and import of any ONNX file as a **trainable** module. Checked against ONNX Runtime |
| **Serve** | HTTP and gRPC with micro-batching, KServe v2 / Triton protocol, versions with **A/B and canary splits**, hot reload, API keys and roles, Prometheus metrics |
| **Operate** | Experiment tracking, TensorBoard files written without TensorFlow, a model registry with stages, drift detection (KS, PSI, χ², JS) and live monitoring |

### 🔍 Inspect
| | |
|---|---|
| **Model viewer** | `axyvora view model.onnx`: an interactive graph viewer in the style of Netron. It also has a **modules view**, the **compiled graph** and **per-op timings**, and saves as a single offline HTML file |
| **Profiling** | Op-level profiler for forward and backward, `summary()`, and execution profiles of compiled graphs |
| **Editor support** | Autocomplete for the whole lazily loaded API (`ax.` → `MoE`, `Trainer`, `tune`, ...) in VS Code / Pylance, PyCharm, Jedi and Jupyter |
| **Safe I/O** | Checkpoints with no pickle, a native safetensors reader and writer (including bfloat16), atomic writes |

## Installation

```bash
pip install axyvora-ml            # core: NumPy only
pip install "axyvora-ml[fast]"    # + SciPy for a faster exact erf (GELU)
pip install "axyvora-ml[onnx]"    # + onnx / onnxruntime, to run exported ONNX files (export itself needs neither)
pip install "axyvora-ml[dev]"     # + pytest, ruff, build
```

For inference-only machines, `python tools/build_runtime.py` builds `axyvora-runtime`, a 157 kB wheel that
needs only NumPy. It runs, serves and views exported models without the training code; see
[docs/deployment.md](docs/deployment.md#runtime-only-package).

```bash
git clone https://github.com/vishwas1234567/Axyvora-ML.git && cd Axyvora-ML
pip install -e ".[dev]" && pytest
```

Python 3.9 – 3.13, NumPy ≥ 1.23 (tested with 1.23, 1.26 and 2.x).

## A tour in four minutes

Five steps: train, think functionally, search, ship, inspect. Every block below runs as written,
and a test (`tests/test_readme.py`) checks that.

### 1. Train like PyTorch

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

Every `nn` layer, loss and container is also available at the top level (`ax.Sequential`,
`ax.Linear`, ...), and so is `ax.Trainer`. Without a loss, the Trainer picks cross-entropy for
integer targets and MSE otherwise.

### 2. Think like JAX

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

### 3. Search like a research lab

A Mixture-of-Experts network, with TPE choosing the width and learning rate and ASHA stopping weak
trials early. It runs in about 2 seconds on a laptop.

```python
from axyvora import tune

def objective(trial):
    w = trial.params["width"]
    net = ax.Sequential(ax.Linear(2, w), ax.GELU(), ax.MoE(w, 2 * w, num_experts=4, top_k=2), ax.Linear(w, 3))
    opt = ax.optim.AdamW(net.parameters(), lr=trial.params["lr"])
    for step in range(60):
        step_loss = ax.nn.functional.cross_entropy(net(X), Y) + ax.nn.moe_aux_loss(net)  # + expert balance
        opt.zero_grad()
        step_loss.backward()
        opt.step()
        if step % 20 == 19:
            trial.report(step_loss.item(), step)          # ASHA may stop the trial here
    return step_loss.item()

study = tune.run(objective, {"lr": tune.loguniform(1e-3, 3e-2), "width": [32, 64]},
                 num_samples=8, scheduler=tune.ASHA(), seed=0, verbose=0)
print(study.summary())
```

`trainer.lr_find(data)` suggests a learning rate, `ax.WeightAveraging("ema" | "swa")` averages the
weights, and `fit(resume_from=...)` continues a crashed run so that it gives the same result as an
uninterrupted one. See [docs/research.md](docs/research.md).

### 4. Ship it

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

### 5. Open it anywhere

```python
ax.onnx.export(qmodel, x[:1], "spirals.onnx", dynamic_batch=True)  # for ONNX Runtime, TensorRT, OpenVINO ...

net = ax.onnx.load("spirals.onnx")                # any ONNX file -> nn.Module: run, differentiate, fine-tune
onnx_probs = ax.load_model("spirals.onnx").run(x[:10])   # ... or an InferenceSession (dynamic batch kept)
```

```bash
axyvora view spirals.onnx            # interactive graph in the browser; -o spirals.html for an offline page
axyvora view spirals.axm --profile   # ... with per-op timings, or --optimize for the compiled graph
```

Operator coverage is listed in [docs/onnx.md](docs/onnx.md), and the viewer is described in
[docs/viewer.md](docs/viewer.md). `python tools/export_sample_models.py` writes seven sample models
to try in the viewer or in Netron.

## Examples

Every example is self-contained, needs no downloads, and **checks that it actually learned**. Run
them all with `python examples/run_all.py`.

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

Every op runs through NumPy and its BLAS. These figures come from
[`benchmarks/run_benchmarks.py`](benchmarks/run_benchmarks.py) on a 4-vCPU x86-64 cloud VM with
NumPy 2.5 (OpenBLAS), with PyTorch 2.15 CPU for comparison. They are median step times; lower is
better.

| Workload | Axyvora ML | PyTorch (CPU) |
|---|---|---|
| MLP train step, 128×784 → 512 → 256 → 10, Adam | 4.6 ms | 2.3 ms |
| CNN train step, 32×1×28×28, two 3×3 convs + pooling | 24.7 ms | 6.0 ms |
| Transformer encoder layer train step, 16×64×128 | 25.7 ms | 7.8 ms |
| Small functional MLP step (overhead-bound): eager → `ax.jit` | 0.77 → 0.36 ms | — |
| MLP inference, batch 64 (`InferenceSession`) | 0.39 ms | — |

In practice:

* Dense layers run within about 2× of PyTorch on CPU.
* Convolutions and attention are 3–4× slower.
* `ax.jit` helps most when Python overhead per op dominates, as with small tensors, RL and control
  loops.

More measurements are in [BENCHMARKS.md](BENCHMARKS.md), and tuning advice is in
[docs/performance.md](docs/performance.md).

## How it works

```
 Python API (ax.*, nn, optim, data, train, tune, ml)
        │
 Tensor ──► Function.apply ──► forward(NumPy arrays)        ◄── every primitive is one class
        │         │
        │         ├─ records a Context node (autograd graph)  ──► engine: reverse topological sweep,
        │         │                                                  backward written in Tensor ops
        │         └─ notifies an observer  ──► Tracer (jit / export)  ──► Graph IR ──► compiler ──► .axm / ONNX
        │                                  └─► Profiler
        ▼
 NumPy (CPU)  ·  CuPy (GPU, optional)
```

The backward rules are written with the same differentiable tensor ops as the forward rules. That
is why gradients can be differentiated again, for Hessians, PINNs, gradient penalties and
meta-learning. It is also why the tracer can capture a complete training step (forward, backward
and optimizer update) as one replayable graph. See [docs/architecture.md](docs/architecture.md).

## Coming from PyTorch or JAX?

Most code ports by renaming `torch` to `ax`. The differences that matter most:

* Reductions follow NumPy and JAX: `x.max(axis=1)` returns values only; use `argmax` / `topk` for
  indices. `dim=` and `keepdim=` are accepted as aliases.
* `x.repeat(n, axis)` is NumPy's repeat; PyTorch's `repeat` is `x.tile(...)`.
* Non-leaf tensors can't be modified in place under autograd. Use functional updates:
  `y = x.at[idx].set(v)`.
* Python floats are weakly typed: `float32_tensor * 2.0` stays `float32`. New tensors default to
  `float32`.

The full list is in [docs/coming-from-pytorch.md](docs/coming-from-pytorch.md).

## Status

`0.1.0` was the first public release. `main` has added ONNX, LLMs and LoRA, versioned serving, the
graph compiler, MLOps tooling, scientific ML, privacy and explainability, distributed training, the
model viewer and the research tools above.

The API follows PyTorch, NumPy and JAX conventions and is meant to stay stable, but it may still
change before `1.0`. Open items, such as a native int8 GEMM, expert parallelism and parallel tuning
trials, are tracked in [ROADMAP.md](ROADMAP.md) and [docs/roadmap.md](docs/roadmap.md).

## Contributing

Bug reports, docs and code are all welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). Please read the
[Code of Conduct](CODE_OF_CONDUCT.md), and report security issues privately as described in
[SECURITY.md](SECURITY.md).

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
