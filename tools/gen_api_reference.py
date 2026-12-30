"""Regenerate API_REFERENCE.md from the public API (``__all__`` of each module).

Run: python tools/gen_api_reference.py   (tests/test_docs.py fails when the file is stale)
"""

from __future__ import annotations

import importlib
import inspect
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

MODULES = [
    ("axyvora", "Top level: tensors, creation and math ops, transforms, I/O", None),
    ("axyvora.nn", "Layers, containers and losses", None),
    ("axyvora.nn.functional", "Functional versions of layers and losses", None),
    ("axyvora.nn.init", "Parameter initialisation", None),
    ("axyvora.nn.preprocessing", "Keras-style preprocessing layers: normalisation, lookups, text, images", None),
    ("axyvora.nn.utils", "Gradient clipping, weight and spectral norm", None),
    ("axyvora.autograd", "Gradient computation and custom functions", None),
    ("axyvora.func", "JAX-style function transforms", None),
    ("axyvora.jit", "Tracing compiler", None),
    ("axyvora.sparse", "Sparse COO/CSR tensors and differentiable sparse-dense products", None),
    ("axyvora.ragged", "Ragged tensors: variable-length rows without padding", None),
    ("axyvora.library", "Custom operator SDK: define, check, export and distribute ops", None),
    ("axyvora.plugins", "Entry-point plugins: custom ops, CLI commands and extensions", None),
    ("axyvora.scaffold", "Project templates behind `axyvora init`", None),
    ("axyvora.optim", "Optimizers", None),
    ("axyvora.optim.lr_scheduler", "Learning-rate schedulers", None),
    ("axyvora.optim.functional", "Optax-style functional optimizers", None),
    ("axyvora.optim.swa_utils", "Weight averaging: EMA, SWA, BatchNorm update", None),
    ("axyvora.data", "Datasets, loaders, tokenizers", None),
    ("axyvora.train", "Trainer and callbacks", None),
    ("axyvora.tune", "Hyperparameter search: grid, random, TPE, evolution, ASHA, parallel trials", None),
    ("axyvora.distill", "Knowledge distillation: logit and feature losses, Distiller", None),
    ("axyvora.prune", "Pruning: magnitude, N:M, gradual, structured channel pruning", None),
    ("axyvora.nas", "Neural architecture search: constrained search, one-shot supernets", None),
    ("axyvora.gnn", "Graph neural networks: GCN, GraphSAGE, GAT, pooling", None),
    ("axyvora.timeseries", "Time-series forecasting: baselines, DLinear, N-BEATS, backtesting", None),
    ("axyvora.online", "Online learning: drift detection, streaming learners, prequential evaluation", None),
    ("axyvora.rl", "Reinforcement learning: environments, replay buffer, DQN, PPO", None),
    ("axyvora.federated", "Federated (FedAvg/FedProx, secure aggregation, DP) and split learning", None),
    ("axyvora.multimodal", "Vision Transformer, text encoder, CLIP", None),
    ("axyvora.quantum", "Quantum machine learning: circuits, hybrid layers, VQE, QAOA, kernels, noise", None),
    ("axyvora.quantum.library", "Ready-made circuits and Hamiltonians", None),
    ("axyvora.quantum.qasm", "OpenQASM export and import", None),
    ("axyvora.synthetic", "Synthetic tabular data, SMOTE, fidelity / utility / privacy metrics", None),
    ("axyvora.deploy", "Export to .axm and the inference runtime", None),
    ("axyvora.onnx", "ONNX export and import", None),
    ("axyvora.llm", "LLM inference: models, KV-cache, generation, Hugging Face checkpoints", None),
    ("axyvora.finetune", "LoRA adapters, freezing, pretrained loading", None),
    ("axyvora.amp", "Mixed-precision training", None),
    ("axyvora.compiler", "Graph compiler, fused kernels, profiling", None),
    ("axyvora.gpu", "CUDA device and memory management", None),
    ("axyvora.distributions", "Probability distributions and KL divergence", None),
    ("axyvora.ode", "Differentiable ODE solvers", None),
    ("axyvora.explain", "Attributions and adversarial robustness", None),
    ("axyvora.privacy", "Differentially private training and accounting", None),
    ("axyvora.distributed", "Multi-process data-parallel training", None),
    ("axyvora.recommender", "Sparse embeddings, feature columns, recommender models, ranking metrics", None),
    ("axyvora.tracking", "Experiment tracking, TensorBoard, model registry, drift, reports", None),
    ("axyvora.quantization", "Post-training int8 weight quantization", None),
    ("axyvora.serialization", "Checkpoints and safetensors", None),
    ("axyvora.serving", "HTTP model server and client", None),
    ("axyvora.viewer", "Interactive model graph viewer", None),
    ("axyvora.llm.engine", "LLM serving engine: paged KV cache, prefix caching, continuous batching", None),
    ("axyvora.llm.speculative", "Speculative decoding", None),
    ("axyvora.distributed.tensor_parallel", "Tensor (model) parallelism", None),
    ("axyvora.distributed.pipeline_parallel", "Pipeline parallelism (GPipe, 1F1B)", None),
    ("axyvora.compiler.autotune", "Compiler autotuning", None),
    ("axyvora.memory", "Caching memory allocator", None),
    ("axyvora.hardware", "Hardware inventory and measured scheduling decisions", None),
    ("axyvora.vectordb", "Vector database: flat, IVF and HNSW indexes", None),
    ("axyvora.rag", "Retrieval-augmented generation", None),
    ("axyvora.watermark", "Text and weight watermarks, lineage records", None),
    ("axyvora.energy", "Energy and carbon accounting", None),
    ("axyvora.metrics", "Evaluation metrics", None),
    ("axyvora.ml", "Classical machine learning", None),
    ("axyvora.random", "PRNG keys and sampling", None),
    ("axyvora.tree", "Pytrees", None),
    ("axyvora.linalg", "Linear algebra", None),
    ("axyvora.utils", "Profiling and model summaries", None),
    ("axyvora.backend", "Devices and array backends", None),
    ("axyvora.dtypes", "Data types", None),
    ("axyvora.firmware", "C99 firmware for microcontrollers: int8, budgets, host verification, bundles", None),
    ("axyvora.hft", "High-frequency trading: order books, features, backtests, fast inference, risk", None),
    ("axyvora.suite", "Suites: curated toolkits per team, doctor checks and environment files", None),
    ("axyvora.accel",
     "Compiler-accelerated execution: optimize() over every backend, graph-break reports, memory limits, benchmarks",
     None),
    ("axyvora.numeric",
     "Numerical backends behind one interface: NumPy, Numba, Cython, Pythran, NumExpr, Bottleneck, CuPy, JAX and "
     "Dask, with device detection, explicit conversion and automatic selection",
     None),
    ("axyvora.usecases",
     "End-to-end use cases with quality gates: fraud detection, demand forecasting, predictive maintenance",
     None),
    ("axyvora.supplychain",
     "Verified installs: installers, offline (air-gapped) bundles with hash-pinned locks, checksums and SBOMs",
     None),
    ("axyvora.audit",
     "Model audit: parameter statistics and health findings, version diffs, decompile .axm/.onnx to editable Python "
     "and compile it back, an HTML parameter explorer",
     None),
]


def public_names(mod) -> list[str]:
    names = getattr(mod, "__all__", None)
    if names is None:
        names = [n for n in vars(mod) if not n.startswith("_")]
    out = []
    for n in names:
        obj = getattr(mod, n, None)
        if inspect.ismodule(obj) or obj is None:
            continue
        out.append(n)
    return sorted(set(out), key=lambda n: (n.lower(), n))


def summary(obj) -> str:
    doc = inspect.getdoc(obj) or ""
    line = doc.strip().split("\n\n")[0].replace("\n", " ").strip()
    return line.replace("|", "\\|")


def signature(name: str, obj) -> str:
    target = obj.__init__ if inspect.isclass(obj) else obj
    try:
        sig = str(inspect.signature(target))
    except (TypeError, ValueError):
        return name
    if inspect.isclass(obj):
        sig = sig.replace("(self, ", "(").replace("(self)", "()")
    sig = sig.replace("'", "").replace("|", "\\|")
    sig = re.sub(r" at 0x[0-9a-fA-F]+>", ">", sig)  # default values' memory addresses change on every run
    if len(sig) > 110:
        sig = sig[:107] + "...)"
    return f"{name}{sig}"


def generate() -> str:
    lines = [
        "# API reference",
        "",
        "Generated from the code by `python tools/gen_api_reference.py` — every public name (each module's",
        "`__all__`) with its signature and the first line of its docstring. Use `help(obj)` for full docs and the",
        "[guides](docs/index.md) for explanations and examples.",
        "",
    ]
    lines.append("## Modules")
    lines.append("")
    for mod_name, desc, _ in MODULES:
        lines.append(f"* [`{mod_name}`](#{mod_name.replace('.', '')}) — {desc}")
    lines.append("")
    for mod_name, desc, _ in MODULES:
        mod = importlib.import_module(mod_name)
        names = public_names(mod)
        if mod_name == "axyvora":
            names = [n for n in names if n not in ("annotations",)]
        lines += [f"## {mod_name}", "", desc + ".", "", "| Name | Signature | Summary |", "|---|---|---|"]
        for n in names:
            obj = getattr(mod, n)
            if callable(obj):
                sig, summ = signature(n, obj), summary(obj)
            else:
                sig, summ = n, f"constant: `{obj!r}`" if isinstance(obj, (int, str, float)) else ""
            lines.append(f"| `{n}` | `{sig}` | {summ} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    path = os.path.join(os.path.dirname(__file__), "..", "API_REFERENCE.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(generate())
    print(f"wrote {os.path.abspath(path)}")
