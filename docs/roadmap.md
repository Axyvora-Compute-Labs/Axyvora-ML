# Roadmap

Axyvora ML 0.1 is a complete CPU framework. Planned work, roughly in priority order — issues and pull
requests are welcome for any of these. The detailed engineering plan, including the codebase audit, lives in
[ROADMAP.md](https://github.com/vishwas1234567/Axyvora-ML/blob/main/ROADMAP.md).

## Performance

* Fused CPU kernels for attention, layer norm and GELU (optional compiled extension, keeping the pure-NumPy
  path as the reference implementation).
* Batched `vmap` rules so mapped functions run as single vectorised ops instead of a Python loop.
* Graph-level fusion in the `jit` executor (element-wise chains, BatchNorm folding into convolutions).
* Optional `numexpr` / multi-threaded element-wise execution.

## Hardware

* CI-tested CuPy (CUDA) backend, then mixed precision (float16 / bfloat16) with loss scaling.
* Device-aware DataLoader pinning / prefetching.

## Interoperability

* ✅ ONNX export and import — see [ONNX interoperability](onnx.md).
* ONNX import of `Resize`, RNN operators and control flow (`If`, `Loop`).
* Hugging Face Hub helpers for pushing / pulling safetensors weights.

## Training at scale

* Distributed data-parallel training (multi-process, all-reduce over shared memory / sockets).
* Mixed-precision training and gradient scaling.
* KV-cache for fast autoregressive transformer generation.
* ✅ Mixture-of-Experts layers, hyperparameter search (TPE + ASHA), EMA / SWA, exact resume — see
  [Research tools](research.md).
* Expert parallelism across processes; parallel `tune` trials.

## Library

* More layers: Conv3d, deformable/separable conv helpers, `nn.utils.weight_norm`, `spectral_norm`.
* Probability distributions (`ax.distributions`) for VAEs and RL.
* More datasets (CIFAR-10, IMDB) with checksum-verified downloaders.

## Serving

* gRPC endpoint, request authentication hooks, model hot-reload and versioning.
* Adaptive batching (batch window based on observed load).
