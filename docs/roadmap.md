# Roadmap

What is planned next, grouped by theme. Issues and pull requests are welcome for any of these. The
engineering record (audits, milestones, what was measured, and why) lives in
[ROADMAP.md](https://github.com/vishwas1234567/Axyvora-ML/blob/main/ROADMAP.md).

```mermaid
flowchart LR
    now["Now<br/>first PyPI release (0.2.0),<br/>public repository, docs site"] --> next["Next<br/>speed: compiled kernels,<br/>GPU suite in CI"]
    next --> later["Later<br/>scale: NCCL, expert parallelism,<br/>more interop"]
```

## Release and project

* The first PyPI release of `axyvora-ml` and `axyvora-runtime` ([release guide](https://github.com/vishwas1234567/Axyvora-ML/blob/main/RELEASING.md)).
* Publish this documentation site on GitHub Pages.

## Performance

* Compiled CPU kernels for attention, layer norm and GELU as an optional extension, keeping the
  pure-NumPy path as the reference implementation.
* A native int8 GEMM: int8 arithmetic is exact and fast in ONNX Runtime, but runs on float32 BLAS
  inside the NumPy runtime.
* A custom paged-attention kernel for `LLMEngine`, and batched speculative decoding.

## Hardware

* Run the GPU suite (`gpu.yml`) on an NVIDIA machine regularly; Triton kernels and NVML energy
  counters are implemented but have not run on GPU hardware yet.
* NCCL collectives for multi-GPU tensor parallelism (GPU ranks use host TCP today).

## Interoperability

* ONNX import of `Resize`, RNN operators and control flow (`If`, `Loop`).
* Hugging Face Hub helpers for pushing and pulling safetensors weights.
* FAISS, Chroma and Qdrant adapters for `ax.vectordb`.

## Algorithms

* Expert parallelism across processes.
* Continuous-action reinforcement learning; one-shot NAS beyond MLPs.
* Differentially private synthetic data; dropout recovery for secure aggregation.
* Differentiable `svd`, `qr` and `eigh` (today they are eager and return constants).

## Done recently

* ✅ Developer platform: the facet manifest, entry-point plugins, `axyvora init` project templates,
  and a release pipeline with trusted publishing ([CI/CD](ci-cd.md), [Extending](extending.md)).
* ✅ Thirty advanced capabilities: [Advanced capabilities](advanced.md).
* ✅ Mixture-of-Experts, hyperparameter search, EMA / SWA, exact resume: [Research tools](research.md).
* ✅ ONNX export and import: [ONNX interoperability](onnx.md).
* ✅ Distributed data-parallel training, KV cache, mixed precision, distributions, gRPC serving with
  authentication, versioning and hot reload.
