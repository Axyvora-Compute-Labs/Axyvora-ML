# Roadmap

What is planned next, grouped by theme. Issues and pull requests are welcome for any of these. The
engineering record (audits, milestones, what was measured, and why) lives in
[ROADMAP.md](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/ROADMAP.md).

```mermaid
flowchart LR
    now["Now<br/>hardening and releases<br/>from GitHub, docs site"] --> next["Next<br/>speed: compiled kernels,<br/>GPU suite in CI"]
    next --> later["Later<br/>scale: NCCL, expert parallelism,<br/>more interop"]
```

## Release and project

* Releases come from GitHub and Homebrew. Publishing `axyvora-ml` and `axyvora-runtime` on PyPI as well is
  prepared and switched off ([release guide](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/RELEASING.md)).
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

## Domain toolkits

* Firmware: `Conv1d` and folded `BatchNorm`, int8 activations, latency measured on real boards.
* HFT: a compiled order book, queue-position and partial-fill models in the backtest, a replay format.
* Ed25519-signed firmware bundles.
* Quantum: a run on real hardware through OpenQASM, mid-circuit measurement, simulation on a GPU.

## Serving

* TLS without a proxy, limits per API key, changing keys without a restart, an audit log of admin actions.
* The standard gRPC health service and OpenTelemetry traces.
* `LLMEngine`: aborting a request, priorities and stop strings.

## Algorithms

* Expert parallelism across processes.
* Continuous-action reinforcement learning; one-shot NAS beyond MLPs.
* Differentially private synthetic data; key agreement and dropout recovery for secure aggregation.
* Differentiable `svd`, `qr` and `eigh` (today they are eager and return constants).

## Done recently

* ✅ [Quantum machine learning](quantum.md): differentiable circuits, hybrid models, VQE, QAOA, noise, OpenQASM.
* ✅ [Verified and offline installation](supplychain.md) with checksums and SBOMs, and [model audits](audit.md).
* ✅ Suites for research, production, enterprise, HFT, edge and GenAI teams ([Suites](suite.md)); the
  [HFT toolkit](hft.md); compiling models to [microcontroller firmware](firmware.md); `hft` and `edge`
  project templates.
* ✅ Developer platform: the facet manifest, entry-point plugins, `axyvora init` project templates,
  and a release pipeline with checksums and attestations ([CI/CD](ci-cd.md), [Extending](extending.md)).
* ✅ Thirty advanced capabilities: [Advanced capabilities](advanced.md).
* ✅ Mixture-of-Experts, hyperparameter search, EMA / SWA, exact resume: [Research tools](research.md).
* ✅ ONNX export and import: [ONNX interoperability](onnx.md).
* ✅ Distributed data-parallel training, KV cache, mixed precision, distributions, gRPC serving with
  authentication, versioning and hot reload.
