# Axyvora ML documentation

Axyvora ML is a NumPy-native machine-learning framework: PyTorch-style tensors and modules,
JAX-style composable function transforms, LLM fine-tuning and serving, retrieval, a graph exporter
with an inference runtime and model server, and classical machine learning, with NumPy as the only
required dependency.

## Where to start

```mermaid
flowchart TB
    start(["What do you want to do?"]) --> learn{"learn the<br/>framework"}
    start --> project{"start a<br/>project"}
    start --> ship{"ship a<br/>model"}
    start --> extend{"extend<br/>Axyvora"}
    learn --> gs["Getting started"] --> ta["Tensors and autograd"] --> tr["Training"]
    project --> pt["Project templates<br/>axyvora init"]
    ship --> dep["Deployment"] --> onnx["ONNX"]
    ship --> llm["LLM serving<br/>Advanced capabilities"]
    extend --> ext["Extending Axyvora"] --> arch["Architecture"]
```

## Learn

| Guide | Contents |
|---|---|
| [Getting started](getting-started.md) | install, tensors, autograd, your first model, starting a project |
| [Tensors and autograd](tensors-and-autograd.md) | dtype rules, broadcasting, indexing, in-place safety, hooks, custom ops, linear algebra, higher-order gradients |
| [Function transforms](function-transforms.md) | `grad`, `vmap`, `jit`, `jvp`, `hessian`, pytrees, PRNG keys, functional optimizers |
| [Neural networks](neural-networks.md) | `nn.Module`, layer catalogue, losses, initialisation, loading PyTorch weights |
| [Training](training.md) | optimizers, schedulers, `Trainer`, callbacks, data loading, datasets, tokenizers, metrics, checkpoints |
| [Coming from PyTorch / JAX](coming-from-pytorch.md) | API differences |

## Build

| Guide | Contents |
|---|---|
| [Suites](suite.md) | curated toolkits for research, production, enterprise, HFT, edge and GenAI teams; doctor checks and environment files |
| [Project templates](project-templates.md) | `axyvora init`: classifier, LLM, RAG, extension, HFT and edge projects with tests and CI |
| [HFT toolkit](hft.md) | order books, microstructure features, purged walk-forward validation, latency-aware backtests, allocation-free inference, risk gate |
| [LLM inference and fine-tuning](llm.md) | decoder models, KV cache, sampling, Hugging Face checkpoints, LoRA |
| [Advanced capabilities](advanced.md) | the thirty newest features: dynamic `jit`, autocast, LLM serving engine, tensor parallelism, distillation, pruning, NAS, federated learning, GNNs, forecasting, RL, RAG, vector search, watermarks, energy |
| [Quantum machine learning](quantum.md) | differentiable circuits on an exact CPU simulator, hybrid models, VQE, QAOA, quantum kernels, noise, OpenQASM |
| [Research tools](research.md) | Mixture-of-Experts, hyperparameter search, EMA and SWA, exact resume |
| [Distributions, ODEs and vmap](scientific-and-probabilistic.md) | probability distributions, differentiable ODE solvers, batched vmap |
| [Explainability and privacy](explainability-and-privacy.md) | attributions, adversarial robustness, DP-SGD |
| [Distributed training and recommenders](distributed-and-recommenders.md) | data, tensor and pipeline parallelism, sharded checkpoints, launcher, sparse embeddings, recommender models |
| [Data pipelines and MLOps](data-and-mlops.md) | streaming datasets, worker processes, experiment tracking, model registry, drift |
| [Classical ML](classical-ml.md) | scikit-learn style estimators |

## Ship

| Guide | Contents |
|---|---|
| [Deployment](deployment.md) | export, dynamic shapes, the `.axm` format, `InferenceSession`, quantization, HTTP serving, Docker, the runtime-only package |
| [ONNX interoperability](onnx.md) | export to and import from ONNX without the `onnx` package |
| [Compiler, profiling and GPU](compiler-and-gpu.md) | graph passes, fused kernels, profiling, the CuPy backend |
| [Model graph viewer](viewer.md) | `axyvora view` |
| [Firmware](firmware.md) | compile models to C99 for microcontrollers: int8, memory budgets, host verification, signed OTA bundles |
| [Performance](performance.md) | benchmarks, profiling, tuning |

## Develop

| Guide | Contents |
|---|---|
| [Architecture](architecture.md) | how the engine, tracer and runtime work; adding a new op |
| [Extending Axyvora](extending.md) | custom operators, entry-point plugins, CLI commands, adding a facet or template |
| [CI/CD](ci-cd.md) | what every workflow checks, repository settings, running the checks locally |
| [Roadmap](roadmap.md) | what is next |

The repository root holds the
[architecture map](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/ARCHITECTURE.md),
the [release guide](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/RELEASING.md),
the [contributing guide](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/CONTRIBUTING.md),
the [API reference](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/API_REFERENCE.md) and
the [benchmarks](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/BENCHMARKS.md).

## Find your way in the package

`axyvora info --facets` prints every subpackage by area, with what it does and which of its optional
dependencies are installed:

```text
$ axyvora info --facets
Axyvora ML 0.1.0 (full package) on Python 3.13.5, NumPy 2.5.5

Core engine
    autograd       reverse-mode differentiation to any order, custom Functions, gradcheck
    ops            every primitive and the functional tensor API (ax.exp, ax.matmul, ...)
                   optional: scipy yes (exact erf for GELU)
    ...
```
