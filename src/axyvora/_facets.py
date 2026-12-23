"""The facet manifest: one table that describes every Axyvora subpackage.

A *facet* is a subpackage with one area of responsibility (``nn``, ``serving``, ``rag``, ...).
This table is the single source of truth for:

* which subpackages ``import axyvora`` imports lazily, on first attribute access
  (``axyvora._LAZY_SUBPACKAGES``);
* which are left out of the inference-only ``axyvora-runtime`` wheel (``axyvora.RUNTIME_EXCLUDED``
  and ``tools/build_runtime.py``);
* the capability map printed by ``axyvora info --facets``;
* the facet contract tests (``tests/test_facets.py``), which check that every facet imports,
  documents its public API, has tests and a guide, and is listed everywhere it must be.

The module imports nothing beyond the standard library, so build tools can load it straight
from the source tree without installing the package.

To add a facet, run ``python tools/new_facet.py NAME --area AREA --summary "..."``. It writes the
module, a test file and a guide, and registers the facet here and in the other places that need
it. ``docs/extending.md`` describes the steps.
"""

from __future__ import annotations

from typing import NamedTuple

__all__ = ["Facet", "AREAS", "FACETS", "INTERNAL", "RUNTIME_EXCLUDED_MODULES", "get", "by_area", "lazy_names",
           "runtime_excluded"]


class Facet(NamedTuple):
    """One subpackage of ``axyvora``."""

    #: import name: ``axyvora.<name>``
    name: str
    #: key of :data:`AREAS`
    area: str
    #: one line, shown by ``axyvora info --facets``
    summary: str
    #: imported on first use (``False``: imported by ``import axyvora`` itself)
    lazy: bool = True
    #: shipped in the inference-only ``axyvora-runtime`` wheel
    runtime: bool = False
    #: optional third-party modules that unlock more of the facet: ``(module, what it enables)``
    optional: tuple = ()
    #: the guide that documents the facet, relative to ``docs/``
    guide: str = ""


#: capability areas, in the order the README and ``axyvora info --facets`` present them
AREAS = {
    "core": "Core engine",
    "modeling": "Models and training",
    "research": "Research and model optimisation",
    "paradigms": "Learning paradigms",
    "llm": "LLMs and retrieval",
    "domains": "Domain toolkits",
    "deploy": "Deployment",
    "systems": "Systems and hardware",
    "mlops": "MLOps and governance",
    "platform": "Developer platform",
}

FACETS: tuple = (
    # -- core engine: imported by `import axyvora` --------------------------------------------- #
    Facet("autograd", "core", "reverse-mode differentiation to any order, custom Functions, gradcheck",
          lazy=False, runtime=True, guide="tensors-and-autograd.md"),
    Facet("ops", "core", "every primitive and the functional tensor API (ax.exp, ax.matmul, ...)",
          lazy=False, runtime=True, optional=(("scipy", "exact erf for GELU"),), guide="tensors-and-autograd.md"),
    Facet("func", "core", "grad, value_and_grad, vjp, jvp, jacrev, hessian, vmap, checkpoint",
          lazy=False, runtime=True, guide="function-transforms.md"),
    Facet("jit", "core", "tracing compiler with guarded specialisation for data-dependent control flow",
          lazy=False, runtime=True, guide="function-transforms.md"),
    Facet("tree", "core", "pytrees: nested containers of tensors", lazy=False, runtime=True,
          guide="function-transforms.md"),
    Facet("random", "core", "global seeding and splittable PRNG keys", lazy=False, runtime=True,
          guide="function-transforms.md"),
    Facet("linalg", "core", "linear algebra (ax.linalg)", lazy=False, runtime=True, guide="tensors-and-autograd.md"),
    Facet("dtypes", "core", "data types and NumPy-compatible promotion rules", lazy=False, runtime=True,
          guide="tensors-and-autograd.md"),
    Facet("backend", "core", "array backends and devices", lazy=False, runtime=True,
          optional=(("cupy", "CUDA arrays"),), guide="compiler-and-gpu.md"),
    Facet("serialization", "core", "pickle-free checkpoints and a native safetensors reader and writer",
          lazy=False, runtime=True, guide="training.md"),
    Facet("sparse", "core", "COO and CSR tensors with differentiable sparse-dense products", runtime=True,
          optional=(("scipy", "faster sparse products"),), guide="advanced.md"),
    Facet("ragged", "core", "ragged tensors: variable-length rows without padding, differentiable row reductions",
          runtime=True, guide="tensorflow-style.md"),
    Facet("library", "core", "custom-operator SDK: custom_op, opcheck, ONNX domains, entry-point plugins",
          runtime=True, optional=(("onnxruntime", "opcheck runs the exported ONNX graph"),), guide="extending.md"),
    # -- models and training ------------------------------------------------------------------- #
    Facet("nn", "modeling", "modules, layers, losses and initialisation with PyTorch parameter names",
          guide="neural-networks.md"),
    Facet("optim", "modeling", "optimizers, LR schedulers, Optax-style functional optimizers, EMA and SWA",
          guide="training.md"),
    Facet("data", "modeling", "datasets, loaders, process workers, streaming shards, transforms, tokenizers",
          guide="training.md"),
    Facet("train", "modeling", "Trainer and callbacks: early stopping, checkpoints, exact resume",
          guide="training.md"),
    Facet("metrics", "modeling", "evaluation metrics", guide="training.md"),
    Facet("utils", "modeling", "model summaries, op-level profiling and timing", guide="performance.md"),
    Facet("amp", "modeling", "mixed precision: op-level autocast and dynamic loss scaling", guide="advanced.md"),
    Facet("finetune", "modeling", "LoRA adapters, parameter freezing and pretrained weights", guide="llm.md"),
    Facet("distributions", "modeling", "probability distributions matching torch.distributions",
          guide="scientific-and-probabilistic.md"),
    Facet("ode", "modeling", "differentiable ODE solvers with adjoint gradients",
          guide="scientific-and-probabilistic.md"),
    Facet("ml", "modeling", "classical ML with scikit-learn style estimators", guide="classical-ml.md"),
    # -- research and model optimisation ------------------------------------------------------- #
    Facet("tune", "research", "hyperparameter search: grid, random, TPE, evolution, ASHA, parallel trials",
          guide="research.md"),
    Facet("nas", "research", "neural architecture search: constrained search and one-shot supernets",
          guide="advanced.md"),
    Facet("distill", "research", "knowledge distillation: logit and feature losses", guide="advanced.md"),
    Facet("prune", "research", "magnitude, N:M, gradual and structured channel pruning", guide="advanced.md"),
    Facet("explain", "research", "attributions and adversarial robustness", guide="explainability-and-privacy.md"),
    Facet("privacy", "research", "DP-SGD with Renyi-DP accounting", guide="explainability-and-privacy.md"),
    # -- learning paradigms -------------------------------------------------------------------- #
    Facet("federated", "paradigms", "federated learning (FedAvg, robust and secure aggregation, DP) and split learning",
          guide="advanced.md"),
    Facet("gnn", "paradigms", "graph neural networks: GCN, GraphSAGE, GAT and pooling", guide="advanced.md"),
    Facet("timeseries", "paradigms", "forecasting: baselines, DLinear, N-BEATS, metrics and backtesting",
          guide="advanced.md"),
    Facet("online", "paradigms", "streaming learning with drift detection and prequential evaluation",
          guide="advanced.md"),
    Facet("rl", "paradigms", "reinforcement learning: environments, replay buffer, DQN and PPO", guide="advanced.md"),
    Facet("recommender", "paradigms", "sparse embeddings, feature columns and recommender models",
          guide="distributed-and-recommenders.md"),
    Facet("multimodal", "paradigms", "Vision Transformer, text encoder and CLIP", guide="advanced.md"),
    Facet("synthetic", "paradigms", "synthetic tabular data with fidelity and privacy checks", guide="advanced.md"),
    Facet("quantum", "paradigms", "quantum machine learning: differentiable circuits on an exact CPU simulator, hybrid "
          "layers, VQE, QAOA, quantum kernels, noise models, OpenQASM", runtime=True, guide="quantum.md"),
    # -- LLMs and retrieval -------------------------------------------------------------------- #
    Facet("llm", "llm", "decoder LMs, KV cache, sampling, Hugging Face checkpoints, serving engine, "
          "speculative decoding", guide="llm.md"),
    Facet("rag", "llm", "retrieval-augmented generation: chunking, BM25, dense and hybrid retrieval, citations",
          runtime=True, guide="advanced.md"),
    Facet("vectordb", "llm", "vector search: flat, IVF and HNSW indexes with metadata filters", runtime=True,
          guide="advanced.md"),
    # -- domain toolkits ----------------------------------------------------------------------- #
    Facet("hft", "domains", "high-frequency trading: order books, microstructure features, purged walk-forward "
          "splits, latency-aware backtests, low-latency inference, risk gate", runtime=True, guide="hft.md"),
    # -- deployment ---------------------------------------------------------------------------- #
    Facet("deploy", "deploy", "export to .axm graphs and run them with InferenceSession", lazy=False, runtime=True,
          guide="deployment.md"),
    Facet("onnx", "deploy", "ONNX export and import without the onnx package", runtime=True,
          guide="onnx.md"),
    Facet("quantization", "deploy", "int8 weight and activation quantization", guide="deployment.md"),
    Facet("compiler", "deploy", "graph passes, fusion, autotuning, CUDA and Triton code generation", runtime=True,
          optional=(("cupy", "fused CUDA kernels"), ("triton", "compiled Triton kernels"),
                    ("threadpoolctl", "BLAS thread tuning")), guide="compiler-and-gpu.md"),
    Facet("serving", "deploy", "HTTP and gRPC model server: batching, versions, A/B splits, auth, metrics",
          runtime=True, optional=(("grpc", "the KServe v2 gRPC endpoint"),), guide="deployment.md"),
    Facet("viewer", "deploy", "interactive graph viewer for .axm and .onnx files", runtime=True,
          optional=(("onnx", "external-data ONNX files"),), guide="viewer.md"),
    Facet("firmware", "deploy", "compile MLPs to dependency-free C99 for microcontrollers: int8, memory budgets, "
          "host verification, signed OTA bundles", guide="firmware.md"),
    # -- systems and hardware ------------------------------------------------------------------ #
    Facet("distributed", "systems", "data and tensor parallelism over a process group, launcher with restarts",
          guide="distributed-and-recommenders.md"),
    Facet("gpu", "systems", "CUDA device and memory management", runtime=True, optional=(("cupy", "CUDA devices"),),
          guide="compiler-and-gpu.md"),
    Facet("memory", "systems", "size-class caching allocator for host and device arrays", runtime=True,
          optional=(("cupy", "device memory pools"),), guide="advanced.md"),
    Facet("hardware", "systems", "machine inventory and measured device, thread and batch-size choices", runtime=True,
          optional=(("threadpoolctl", "BLAS thread control"),), guide="advanced.md"),
    # -- MLOps and governance ------------------------------------------------------------------ #
    Facet("tracking", "mlops", "experiment tracking, TensorBoard files, model registry, drift detection",
          guide="data-and-mlops.md"),
    Facet("watermark", "mlops", "text and weight watermarks, signed lineage records", runtime=True,
          guide="advanced.md"),
    Facet("energy", "mlops", "energy and carbon accounting (measured on Linux RAPL and NVIDIA NVML)", runtime=True,
          optional=(("pynvml", "NVIDIA GPU energy counters"),), guide="advanced.md"),
    # -- developer platform -------------------------------------------------------------------- #
    Facet("plugins", "platform", "entry-point plugins: custom ops, CLI commands and extensions", runtime=True,
          guide="extending.md"),
    Facet("scaffold", "platform", "project templates behind `axyvora init`", guide="project-templates.md"),
    Facet("suite", "platform", "curated suites (research, production, enterprise, hft, edge, genai) with doctor "
          "checks and environment files", guide="suite.md"),
    Facet("accel", "systems",
          "compiler-accelerated execution: optimize() over every backend, graph-break reports, memory limits, "
          "benchmarks",
          optional=(("onnxruntime", "the onnxruntime backend"), ("torch", "torch-eager / torch-compile / torchscript "
                    "/ torch-onnxrt backends and PyTorch twins"), ("torch_tensorrt", "the tensorrt backend"),
                    ("tensorflow", "the tf-eager / tf-xla backends"), ("matplotlib", "latency plots")),
          guide="accel.md"),
    Facet("numeric", "systems",
          "numerical backends behind one interface: NumPy, Numba, Cython, Pythran, NumExpr, Bottleneck, CuPy, JAX and "
          "Dask, with device detection, explicit conversion and automatic selection",
          guide="numeric.md"),
    Facet("usecases", "platform",
          "end-to-end use cases with quality gates: fraud detection, demand forecasting, predictive maintenance",
          guide="usecases.md"),
    Facet("supplychain", "deploy",
          "verified installs: installers, offline (air-gapped) bundles with hash-pinned locks, checksums and SBOMs",
          runtime=True, guide="supplychain.md"),
    Facet("audit", "mlops",
          "model audit: parameter statistics and health findings, version diffs, decompile .axm/.onnx to editable "
          "Python and compile it back, an HTML parameter explorer",
          guide="audit.md"),
    # -- tools/new_facet.py inserts new facets above this line ---------------------------------- #
)

#: top-level modules that are not facets, with what they are for
INTERNAL = {
    "batching": "batching rules behind vmap",
    "cli": "the `axyvora` command",
}

#: modules inside runtime facets that the runtime wheel still leaves out
RUNTIME_EXCLUDED_MODULES = ("onnx.importer", "quantum.layers", "quantum.algorithms")

_BY_NAME = {f.name: f for f in FACETS}


def get(name: str) -> Facet:
    """The facet called ``name`` (``KeyError`` if there is none)."""
    return _BY_NAME[name]


def by_area() -> dict:
    """``{area title: [facets]}`` in :data:`AREAS` order."""
    return {title: [f for f in FACETS if f.area == key] for key, title in AREAS.items()}


def lazy_names() -> tuple:
    """Names of the facets imported on first use."""
    return tuple(f.name for f in FACETS if f.lazy)


def runtime_excluded() -> tuple:
    """Module names (relative to ``axyvora``) left out of the ``axyvora-runtime`` wheel."""
    return tuple(f.name for f in FACETS if not f.runtime) + RUNTIME_EXCLUDED_MODULES
