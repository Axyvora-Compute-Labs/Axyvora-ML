<div align="center">

# Axyvora ML

### Deep learning you can read from end to end.

A complete machine-learning stack written in Python and NumPy: PyTorch-style modules, JAX-style
function transforms, LLM fine-tuning and serving, retrieval, and the tools to ship a model as one
portable file. Every operator is a short forward/backward pair you can open and step through.


[![CI](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/actions/workflows/ci.yml/badge.svg)](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%20to%203.14-blue)](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache%202.0-green)](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/LICENSE)
[![Release](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/actions/workflows/release.yml/badge.svg)](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/actions/workflows/release.yml)

[Install](#install) · [Quick start](#quick-start) · [Suites](#suites-a-toolkit-for-every-team) ·
[Tour](#a-tour-in-four-minutes) · [Capabilities](#capabilities) · [Docs](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/index.md) ·
[Examples](#examples) · [Extend it](#extend-it)

</div>

---

## Why Axyvora

| | |
|---|---|
| **Readable** | No C extensions and no hidden kernels. Each primitive is one small `Function` class in NumPy, and the autograd engine is about 300 lines. If a gradient looks wrong, open the file and read the rule that produced it. |
| **Verified** | Finite-difference checks of first *and second* derivatives for every primitive; parity suites against PyTorch, `transformers`, ONNX Runtime and Opacus; examples that fail unless they actually learn. |
| **Shippable** | Train with the full package, then deploy one `.axm` file into a container that needs only NumPy, or export to ONNX. A model server, graph viewer and inference-only package are included. |

It is **not** a replacement for PyTorch or JAX on GPU clusters. It runs on CPU through NumPy and BLAS,
dense layers within about 2x of PyTorch's CPU speed and convolutions 3 to 4x slower
([measurements](#performance)). A CuPy GPU backend exists but is only tested where CUDA hardware is.

## Install

Axyvora ML is installed from GitHub; it is not on PyPI. `pip install` also installs everything it can
use on a CPU: SciPy, ONNX and ONNX Runtime, gRPC, the `axyvora.numeric` backends, JAX, Dask, xarray,
pandas and SymPy (0.8 to 0.9 GB), from ready-made wheels only: it leaves out what has no wheel for your
Python and platform ([INSTALL.md](INSTALL.md#what-gets-installed) lists where). The code itself needs
only NumPy, so `pip install --no-deps` with NumPy, or the inference-only `axyvora-runtime`, gives a
small install.

```bash
# the latest release (pin a version with @vX.Y.Z; see the releases page)
pip install "axyvora-ml @ git+https://github.com/Axyvora-Compute-Labs/Axyvora-ML.git@v0.4.0"

# from the release's wheel (no git needed); [gpu] adds CuPy on Linux or Windows with an NVIDIA GPU
pip install "axyvora-ml[gpu] @ https://github.com/Axyvora-Compute-Labs/Axyvora-ML/releases/download/v0.4.0/axyvora_ml-0.4.0-py3-none-any.whl"

# macOS and Linux with Homebrew: the CLI in its own virtualenv
brew tap vishwas1234567/tap
brew trust --formula vishwas1234567/tap/axyvora-ml   # current Homebrew loads formulae from other taps only once trusted
brew install axyvora-ml
```

Every extra but `[cuda]`, `[gpu]`, `[dev]` and `[docs]` is part of the default install from 0.3.0 (on
Windows, Cython and Pythran come only with `[compile]`). The names still work, so older commands do
too:

| Extra | Adds | For |
|---|---|---|
| `[fast]` | SciPy | the exact erf in GELU, faster sparse products |
| `[onnx]` | `onnx`, `onnxruntime` (Python 3.9 to 3.14; no `onnxruntime` for 3.15 yet) | running exported ONNX files (exporting needs neither) |
| `[grpc]` | `grpcio` | the KServe v2 gRPC endpoint of the model server |
| `[cuda]` | CuPy for CUDA 12 | the experimental GPU backend |
| `[cpu]`, `[compile]`, `[gpu]`, `[ml]`, `[distributed]`, `[symbolic]`, `[all]` | NumExpr, Bottleneck, Numba, SciPy; Cython, Pythran; CuPy; JAX; Dask, xarray; SymPy | [`axyvora.numeric`](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/numeric.md) backends |
| `[dev]` | pytest, ruff, build, twine | contributing |

Upgrade with the same `pip install` and a newer tag (add `--upgrade` for an unpinned URL), or
`brew upgrade axyvora-ml`; remove with `pip uninstall axyvora-ml` or `brew uninstall axyvora-ml`.
For development, clone the repository and run `pip install -e ".[dev]"`.

Python 3.9 to 3.15 and NumPy 1.23 or newer, on Linux, macOS and Windows; pip refuses older Pythons.
[INSTALL.md](INSTALL.md) goes step by step from a new environment to Jupyter notebooks, the use cases
(`python -m axyvora.usecases --quick`) and the examples. Install `axyvora-ml` or `axyvora-runtime`, not
both, in one environment.
[docs/installation.md](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/installation.md)
covers every method, CPU-only and GPU setups, and troubleshooting. For inference-only machines,
[`axyvora-runtime`](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/deployment.md#runtime-only-package)
is a 450 kB wheel that loads, serves and views exported models without the training code.

## Quick start

```python
import axyvora as ax

model = ax.Sequential(ax.Linear(784, 256), ax.GELU(), ax.MoE(256, 512, num_experts=8, top_k=2), ax.Linear(256, 10))
trainer = ax.Trainer(model, ax.optim.AdamW(model.parameters(), lr=3e-4),
                     callbacks=[ax.WeightAveraging("ema"), ax.TrainingCheckpoint("run/state.axc")])
trainer.fit(train, epochs=20, resume_from="run/state.axc")     # train: a DataLoader or (x, y) arrays;
                                                               # resumes exactly where a crash left off

model.save("model.axm")                                        # one file: graph + weights, NumPy-only to run
```

```bash
axyvora serve model.axm --port 8080      # HTTP + micro-batching + metrics
axyvora view model.axm                   # interactive graph viewer in the browser
```

Starting something new? `axyvora init` writes a complete project, with tests, CI and a README, from a
[template](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/project-templates.md):

```bash
axyvora init my-classifier                    # train, export and serve a classifier
axyvora init my-assistant --template llm      # small LM + LoRA adapter + batching LLM engine
axyvora init my-search --template rag         # cited question answering over your documents
axyvora init my-ops --template extension      # a plugin package: custom op + CLI command
axyvora init my-desk --template hft           # order-book features, walk-forward research, backtest, risk gate
axyvora init my-sensor --template edge        # train, quantize to int8, compile to C99 firmware
```

## Suites: a toolkit for every team

Like a scientific Python distribution, Axyvora ships one package and curates it into **suites**:
named, tested selections of facets, templates, optional packages and checks for one kind of team.
A suite is a map and a checklist, not a separate install.

```mermaid
flowchart TB
    pkg[("axyvora-ml<br/>one package, 65 facets")]
    pkg --> research["research<br/>train, transforms, tune, NAS,<br/>explain, privacy"]
    pkg --> production["production<br/>export, ONNX, compiler,<br/>HTTP/gRPC serving"]
    pkg --> enterprise["enterprise<br/>tracking, registry, drift,<br/>lineage, federated, plugins"]
    pkg --> hft["hft<br/>order books, features,<br/>backtests, microsecond inference"]
    pkg --> edge["edge<br/>int8, pruning, distillation,<br/>C99 firmware for MCUs"]
    pkg --> genai["genai<br/>LLMs, LoRA, LLM engine,<br/>RAG, vector search"]
```

| Suite | For | Start a project | Guide |
|---|---|---|---|
| `research` | researchers and students running experiments | `axyvora init x --template classifier` | [Research tools](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/research.md) |
| `production` | ML engineers shipping models behind an API | `axyvora init x --template classifier` | [Deployment](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/deployment.md) |
| `enterprise` | platform and governance teams | `axyvora init x --template extension` | [Suites](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/suite.md) |
| `hft` | quant researchers and trading-systems engineers | `axyvora init x --template hft` | [HFT toolkit](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/hft.md) |
| `edge` | embedded engineers putting models on devices | `axyvora init x --template edge` | [Firmware](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/firmware.md) |
| `genai` | teams building LLM and retrieval applications | `axyvora init x --template llm` | [LLMs](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/llm.md) |

```bash
axyvora suite                                   # the suites
axyvora suite show hft                          # its facets, template, install line and guide
axyvora suite doctor edge                       # is this machine ready? (imports, packages, C compiler)
axyvora suite env research --format conda -o environment.yml    # a conda environment for the suite
```

Two of the suites come with their own tools:

```python
fw = ax.firmware.build("model.axm", "fw/", target="cortex-m4f", quantize="int8", name="gesture")
print(fw.summary())                # flash and RAM against the target's budget
ax.firmware.verify(fw)             # compiles the C with your compiler, checks it against NumPy

md = ax.hft.simulate(30_000)                     # or your own level-2 snapshots
x, names = ax.hft.feature_matrix(md)             # causal microstructure features
folds = ax.hft.purged_splits(len(x), 4, horizon=10)    # walk-forward, no look-ahead
result = ax.hft.backtest(signal, md, latency=1, threshold=0.5, exit_threshold=0.0)  # pays spread and latency
fast = ax.hft.FastPredictor("model.axm")         # no allocation per call; ax.hft.measure_latency for p99
```

On the edge template's gesture model, int8 firmware keeps the float accuracy (99.7% on held-out
synthetic windows) in 3.3 kB of weights and 768 bytes of RAM. In the HFT template, on synthetic data with a
known signal, the model calls the direction of price moves right 64-66% of the time out of sample. With
the signal switched off it stays at chance (49-52%; six seeds each). Its backtest is about breakeven
after paying the spread: predicting direction is not the same as profiting after costs. Both are
measurements on synthetic data, reproduced by the templates' own tests.

## How it fits together

```mermaid
flowchart LR
    subgraph build["Build and train"]
        data["data<br/>loaders, streaming"] --> nn["nn + optim<br/>modules, optimizers"]
        nn --> train["train<br/>Trainer, callbacks"]
    end
    subgraph improve["Improve"]
        tune["tune, nas"]
        compress["distill, prune,<br/>quantization"]
    end
    subgraph ship["Ship"]
        export["export<br/>.axm, ONNX"] --> compile["compiler<br/>fusion, autotune"]
        compile --> serve["serving<br/>HTTP, gRPC, A/B"]
        export --> view["viewer"]
    end
    subgraph operate["Operate"]
        track["tracking<br/>registry, drift"]
        gov["watermark,<br/>energy"]
    end
    train --> improve --> export
    train -.-> track
    serve -.-> track
    serve -.-> gov
```

Under the hood, every primitive is a `Function` whose backward rule is written with the same
differentiable tensor ops. That one decision makes gradients differentiable again (Hessians, PINNs,
meta-learning) and lets the tracer capture a whole training step as one replayable graph:

```mermaid
flowchart TB
    api["Python API<br/>ax.*, nn, optim, data, train"] --> apply["Function.apply<br/>forward on NumPy arrays"]
    apply --> ctx["Context node<br/>autograd graph"]
    ctx --> engine["engine: reverse sweep,<br/>backward in tensor ops"]
    apply -- "observer" --> tracer["Tracer<br/>jit, export"]
    tracer --> ir["Graph IR"] --> passes["compiler passes"]
    passes --> axm[".axm"] & onnx["ONNX"]
    axm --> session["InferenceSession<br/>NumPy only"]
    apply -- "observer" --> profiler["Profiler"]
    numpy[("NumPy, CPU<br/>CuPy, GPU")] -.-> apply
```

The [architecture guide](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/ARCHITECTURE.md) explains
each layer.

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

`ax.jit` also compiles Python control flow that depends on tensor values (`if x.sum() > 0`,
`while err > tol`): each branch outcome becomes a guarded specialisation.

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
weights, and `fit(resume_from=...)` continues a crashed run with the same result as an uninterrupted
one. See [research tools](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/research.md).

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

## Capabilities

Each row is a subpackage ("facet") with its own guide; `axyvora info --facets` prints the same map
for your installation, including which optional dependencies are present.

| Area | Facets | Highlights |
|---|---|---|
| **Core engine** | `autograd` `func` `jit` `ops` `tree` `random` `linalg` `dtypes` `backend` `serialization` `sparse` `ragged` `library` | autodiff to any order; `grad` `vmap` `jvp` `hessian`; `GradientTape`; `jit` with guarded specialisation; COO/CSR sparse and ragged tensors; custom-operator SDK with `opcheck` and C++ kernels |
| **Models and training** | `nn` `optim` `data` `train` `metrics` `utils` `amp` `finetune` `distributions` `ode` `ml` | PyTorch parameter names; Keras-style functional models and preprocessing layers; 10 optimizers and Optax-style transforms; process workers, streaming shards and `tf.data`-style pipelines; exact resume; op-level autocast; LoRA; classical ML |
| **Research and model optimisation** | `tune` `nas` `distill` `prune` `explain` `privacy` | TPE, evolution and ASHA; one-shot supernets; distillation; structured pruning (1.85x faster CNN at equal accuracy); integrated gradients, PGD; DP-SGD |
| **Learning paradigms** | `federated` `gnn` `timeseries` `online` `rl` `recommender` `multimodal` `synthetic` `quantum` | FedAvg with secure aggregation; GCN, GraphSAGE, GAT; N-BEATS and backtests; drift-aware online learning; DQN and PPO; CLIP; synthetic tabular data; differentiable quantum circuits, VQE, QAOA (CPU simulator) |
| **LLMs and retrieval** | `llm` `rag` `vectordb` | LLaMA, Mistral, Qwen2 and GPT-2 checkpoints; `LLMEngine` with paged KV cache, prefix caching, continuous batching and multi-LoRA; hybrid retrieval with citations; IVF and HNSW indexes |
| **Domain toolkits** | `hft` | level-2 order book; OFI, microprice and imbalance features; purged walk-forward splits; backtests that pay spread, fees and latency; allocation-free inference with p99 latency; pre-trade risk gate |
| **Deployment** | `deploy` `onnx` `quantization` `compiler` `serving` `viewer` `firmware` `supplychain` | `.axm` with dynamic shapes; 100+ ONNX operators both ways; int8; fusion and autotuning; versioned serving with canary splits, auth and CORS; JavaScript export (MLPs, CNNs, Transformer encoders, LSTMs) for browsers and Node, the same models as a self-contained C++17 header, and a JavaScript client for the server; C99 firmware for microcontrollers with memory budgets and signed OTA bundles; verified installers, air-gapped install bundles pinned by SHA-256, and CycloneDX SBOMs |
| **Systems and hardware** | `distributed` `gpu` `memory` `hardware` `accel` `numeric` | data, Megatron-style tensor and pipeline (GPipe, 1F1B) parallelism; caching allocator; measured device, thread and batch-size planning; one `optimize()` over every execution backend (graph compiler, ONNX Runtime, torch.compile, ...) with graph-break reports, memory limits and a benchmark harness; NumPy, NumExpr, Bottleneck, SciPy, Numba, Cython, Pythran, CuPy, JAX and Dask behind one interface with measured automatic selection and explicit conversion |
| **MLOps and governance** | `tracking` `watermark` `energy` `audit` | model audits (parameter statistics and findings, version diffs, an HTML parameter explorer; decompile `.axm`/`.onnx` to trainable Python and compile it back); experiment tracking with a live dashboard, model registry, drift detection; text and weight watermarks, signed lineage; energy and carbon accounting |
| **Developer platform** | `plugins` `scaffold` `suite` `usecases` | entry-point plugins (ops, CLI commands, extensions); six `axyvora init` project templates; suites with doctor checks and environment files; six end-to-end use cases with quality gates and model cards (`python -m axyvora.usecases`): fraud, demand, predictive maintenance, benefits triage, network intrusion, federated learning across agencies |

Start with the [documentation index](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/index.md); the
[advanced capabilities guide](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/advanced.md) covers
the newest thirty features with their measured results and limits.

## Examples

Every example is self-contained, needs no downloads, and **checks that it actually learned**. Run
them all with `python examples/run_all.py`.

| # | Example | What it shows | Result (measured) |
|---|---|---|---|
| 01 | [quickstart](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/01_quickstart.py) | autograd, modules, optimizers | recovers true weights |
| 02 | [classification_trainer](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/02_classification_trainer.py) | `Trainer`, callbacks | 100% val. accuracy on 3 spirals |
| 03 | [cnn_image_classification](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/03_cnn_image_classification.py) | convolution, augmentation, export | 97.7% test accuracy |
| 04 | [transformer_arithmetic](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/04_transformer_arithmetic.py) | GPT-style decoder | 100% on held-out additions |
| 09 | [jax_style_functional](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/09_jax_style_functional.py) | grad / vmap / jit / hessian | jit 1.9x faster step |
| 10 | [physics_informed_nn](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/10_physics_informed_nn.py) | 2nd derivatives in the loss, L-BFGS | max error 5e-6 |
| 15 | [export_quantize_serve](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/15_export_quantize_serve.py) | int8, `.axm`, HTTP serving | 1062 kB to 271 kB, same accuracy |
| 17 | [onnx_interop](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/17_onnx_interop.py) | ONNX export and import, fine-tuning | ONNX Runtime matches to 4e-6 |
| 19 | [lora_finetuning](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/19_lora_finetuning.py) | LoRA adapters, save, reload, merge | adapter 102 kB vs 578 kB model |
| 20 | [serving_versions_ab](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/20_serving_versions_ab.py) | canary split, API keys, hot reload | new version loaded under load, 0 errors |
| 26 | [dp_training](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/26_dp_training.py) | DP-SGD with privacy accounting | 0.69 accuracy at ε=3 (0.89 non-private) |
| 27 | [distributed_training](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/27_distributed_training.py) | 4-process data parallelism | equals single-process training to 7e-7 |
| 29 | [llm_serving_engine](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/29_llm_serving_engine.py) | continuous batching, prefix caching, multi-LoRA | 2.0x over static batches; first token 42 to 7 ms |
| 30 | [model_compression](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/30_model_compression.py) | distillation, pruning, one-shot NAS | student 0.79 to 0.86; CNN 1.9x faster |
| 32 | [rag_vector_search](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/32_rag_vector_search.py) | hybrid RAG over the docs, IVF / HNSW, watermark | recall@5 0.96 |
| 33 | [federated_online_synthetic](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/33_federated_online_synthetic.py) | FedAvg, split learning, drift, synthetic data | FedAvg 0.88 vs central 0.91 |
| 34 | [quantum_ml](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/34_quantum_ml.py) | hybrid model, quantum kernel, VQE, QAOA, noise mitigation | hybrid 0.986 vs MLP 0.980; H2 energy matches exact to 1e-6 |

<details>
<summary>All 34 examples</summary>

| # | Example | What it shows | Result (measured) |
|---|---|---|---|
| 05 | [char_lstm_textgen](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/05_char_lstm_textgen.py) | language modelling, sampling | loss 3.46 to 0.10 |
| 06 | [autoencoder_anomaly_detection](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/06_autoencoder_anomaly_detection.py) | unsupervised anomaly detection | ROC-AUC 0.82 |
| 07 | [gan_2d](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/07_gan_2d.py) | adversarial training | 8/8 modes covered |
| 08 | [time_series_forecasting](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/08_time_series_forecasting.py) | multi-step forecasting with a GRU | MAE 4.6x better than naive |
| 11 | [reinforcement_learning](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/11_reinforcement_learning.py) | REINFORCE on cart-pole | balances 450+ steps |
| 12 | [recommender_matrix_factorization](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/12_recommender_matrix_factorization.py) | recommender systems | RMSE 0.47 vs 0.76 baseline |
| 13 | [graph_neural_network](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/13_graph_neural_network.py) | semi-supervised GCN | 99% vs 53% for an MLP |
| 14 | [classical_ml](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/14_classical_ml.py) | sklearn-style estimators, CV, grid search | — |
| 16 | [text_classification](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/16_text_classification.py) | BPE tokenizer + Transformer | 99.9% vs 50% for bag-of-words |
| 18 | [llm_generation](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/18_llm_generation.py) | LLaMA-style LM, KV cache, streaming | KV cache 2.3x faster decoding |
| 21 | [compile_and_gpu](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/21_compile_and_gpu.py) | `ax.compile`, op profile, mixed precision | 29 to 11 graph nodes |
| 22 | [cifar10_data_mlops](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/22_cifar10_data_mlops.py) | streaming shards, tracking, registry, drift | 0.99 test accuracy (synthetic); drift detected |
| 23 | [vae](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/23_vae.py) | variational autoencoder | recon. 0.08 vs 0.12 |
| 24 | [scientific_ml](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/24_scientific_ml.py) | ODE identification, neural ODE (adjoint) | parameters recovered to 0.01 |
| 25 | [explain_and_robustness](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/25_explain_and_robustness.py) | saliency, integrated gradients, PGD | PGD accuracy 0.01 to 0.25 after adv. training |
| 28 | [recommender_and_tabular](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/28_recommender_and_tabular.py) | two-tower retrieval, FM click prediction | hit rate@10 0.63 (random 0.04) |
| 31 | [graphs_forecasting_rl](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/examples/31_graphs_forecasting_rl.py) | GCN, DLinear / N-BEATS, PPO | GCN 0.99 vs MLP 0.45; cart-pole 425 |

</details>

## Performance

Every op runs through NumPy and its BLAS. These figures come from
[`benchmarks/run_benchmarks.py`](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/benchmarks/run_benchmarks.py)
on a 4-vCPU x86-64 cloud VM with NumPy 2.5 (OpenBLAS), with PyTorch 2.15 CPU for comparison; median
step times, lower is better.

| Workload | Axyvora ML | PyTorch (CPU) |
|---|---|---|
| MLP train step, 128×784 → 512 → 256 → 10, Adam | 4.6 ms | 2.3 ms |
| CNN train step, 32×1×28×28, two 3×3 convs + pooling | 24.7 ms | 6.0 ms |
| Transformer encoder layer train step, 16×64×128 | 25.7 ms | 7.8 ms |
| Small functional MLP step (overhead-bound): eager → `ax.jit` | 0.77 → 0.36 ms | — |
| MLP inference, batch 64 (`InferenceSession`) | 0.39 ms | — |

`ax.jit` helps most when per-op Python overhead dominates: small tensors, RL and control loops.
[BENCHMARKS.md](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/BENCHMARKS.md) has every
measurement, including the ones where a feature did not make things faster.

## Extend it

Axyvora is built to grow from the outside as well as the inside:

- **Custom operators**: `@ax.library.custom_op("mylib::op")` turns NumPy code into a real primitive
  that autograd, `jit`, `.axm`, the viewer and ONNX all understand; `opcheck` verifies it.
- **Plugins**: installed packages add ops, `axyvora` subcommands and extensions through entry points.
  `axyvora init my-ext --template extension` writes a working, tested plugin package.
- **New facets**: `python tools/new_facet.py NAME --area AREA --summary "..."` adds a subpackage wired
  into the lazy loader, the runtime wheel, the API reference and the docs, and contract tests
  (`tests/test_facets.py`) keep every facet complete.

See [Extending Axyvora](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/extending.md).

## Coming from PyTorch or JAX?

Most code ports by renaming `torch` to `ax`. The differences that matter most:

* Reductions follow NumPy and JAX: `x.max(axis=1)` returns values only; use `argmax` / `topk` for
  indices. `dim=` and `keepdim=` are accepted as aliases.
* `x.repeat(n, axis)` is NumPy's repeat; PyTorch's `repeat` is `x.tile(...)`.
* Non-leaf tensors can't be modified in place under autograd: `y = x.at[idx].set(v)`.
* Python floats are weakly typed: `float32_tensor * 2.0` stays `float32`.

The full list is in [docs/coming-from-pytorch.md](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/coming-from-pytorch.md).

## Project status

Axyvora ML is **beta** and pre-1.0: the API follows PyTorch, NumPy and JAX conventions and is meant to
stay stable, but it may still change before 1.0, with every change listed in the
[changelog](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/CHANGELOG.md). CI runs the test suite on
Linux, macOS and Windows with Python 3.9 to 3.15 and NumPy 1.23 to 2.x.

Some features are implemented and tested but were not shown to be faster on the CPU test machine, or
need hardware it lacks: speculative decoding, Triton kernels, NCCL collectives and hardware energy
counters. [ROADMAP.md §15](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/ROADMAP.md) lists them
with what is planned next.

## Documentation

| | |
|---|---|
| **Learn** | [Getting started](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/getting-started.md) · [Tensors and autograd](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/tensors-and-autograd.md) · [Function transforms](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/function-transforms.md) · [Training](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/training.md) |
| **Build** | [Suites](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/suite.md) · [HFT toolkit](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/hft.md) · [LLMs](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/llm.md) · [Advanced capabilities](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/advanced.md) · [Research tools](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/research.md) · [Project templates](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/project-templates.md) |
| **Ship** | [Deployment](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/deployment.md) · [Firmware](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/firmware.md) · [ONNX](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/onnx.md) · [Compiler and GPU](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/compiler-and-gpu.md) · [Model viewer](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/viewer.md) |
| **Develop** | [Architecture](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/ARCHITECTURE.md) · [Extending](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/extending.md) · [CI/CD](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/docs/ci-cd.md) · [Releasing](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/RELEASING.md) · [API reference](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/API_REFERENCE.md) |

## Contributing

Bug reports, documentation and code are all welcome: see
[CONTRIBUTING.md](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/CONTRIBUTING.md) and the
[Code of Conduct](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/CODE_OF_CONDUCT.md). Please report
security issues privately, as [SECURITY.md](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/SECURITY.md)
describes.

## License

Apache License 2.0; see [LICENSE](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/LICENSE) and
[NOTICE](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/NOTICE). To cite Axyvora ML, use
[CITATION.cff](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/CITATION.cff).
