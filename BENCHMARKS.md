# Benchmarks

All numbers here were produced by [`benchmarks/run_benchmarks.py`](benchmarks/run_benchmarks.py): the median
wall time of repeated calls after warm-up. They depend heavily on the CPU, the BLAS NumPy links against and
thread settings, so compare numbers **from the same machine only**. Reproduce with:

```bash
pip install -e ".[onnx]"           # optional: adds the ONNX Runtime column
python benchmarks/run_benchmarks.py --json results.json
```

The script also times PyTorch (CPU) when it is installed.

## Apple M-series laptop (arm64, 8 cores) — 2026-12-02

Environment: macOS 26.3 arm64, Python 3.13.5, NumPy 2.5.5 (Accelerate), ONNX Runtime 1.32.0, PyTorch not
installed. Full run (not `--quick`).

### Training steps

| Workload | Axyvora ML |
|---|---|
| MLP train step, 128×784 → 512 → 256 → 10, Adam (eager modules) | 2.30 ms |
| same, functional API / functional + `ax.jit` | 2.87 ms / 2.46 ms |
| Small functional MLP step, 64×8 → 32 → 32 → 3: eager → `ax.jit` | 0.80 → 0.42 ms |
| CNN train step, 32×1×28×28, two 3×3 convs + pooling, SGD | 20.1 ms |
| Transformer encoder layer train step, 16×64×128, 4 heads, AdamW | 28.7 ms |

### Inference

| Workload | Eager (`no_grad`) | `InferenceSession` |
|---|---|---|
| MLP 784 → 512 → 256 → 10, batch 1 | 0.046 ms | 0.036 ms |
| MLP 784 → 512 → 256 → 10, batch 64 | 0.221 ms | 0.214 ms |

### ONNX interoperability

Same model, same input, three runtimes: Axyvora's native `.axm` path, the **ONNX file imported back into
Axyvora** (`ax.load_model("model.onnx")`), and **ONNX Runtime** (CPU provider, `intra_op_num_threads=8`)
running the file Axyvora exported.

| Model | `ax.onnx.export` | `ax.onnx.load_session` | `.axm` session | ONNX → Axyvora session | ONNX Runtime |
|---|---|---|---|---|---|
| MLP 784 → 512 → 256 → 10, batch 64 | 1.80 ms | 1.76 ms | 0.215 ms | 0.213 ms | 0.262 ms |
| Transformer encoder layer, 16×64×128 | 8.90 ms | 10.95 ms | 3.34 ms | 3.37 ms | 2.51 ms |

Reading the table:

* Importing an ONNX file costs nothing at run time: the traced graph runs as fast as a natively exported
  `.axm` file (differences are within noise).
* ONNX Runtime is ~25% faster on the attention layer (fused kernels); on the small MLP, where both are
  dominated by three GEMMs, Axyvora's NumPy/Accelerate path is slightly faster at this batch size.
* Export and import are one-off costs of a few milliseconds; `load_session` includes re-tracing the model
  with several sizes to recover the dynamic batch dimension.

## Run 2 — after milestone 2 (LLM, fused attention), same machine — 2026-12-02

PyTorch 2.15.0 (CPU) is now installed, so the script also reports PyTorch reference times. Full run.

| Workload | Axyvora ML | PyTorch (CPU) |
|---|---|---|
| MLP train step, 128×784 → 512 → 256 → 10, Adam | 2.23 ms | 1.44 ms |
| CNN train step, 32×1×28×28 | 17.3 ms | 10.0 ms |
| Transformer encoder layer train step, 16×64×128 | 26.5 ms (run 1: 28.7 ms) | 5.70 ms |

### LLM inference and fine-tuning

LLaMA-style model, 4 layers, hidden 256, 8 query / 4 key-value heads, vocabulary 1000, prompt 32 tokens,
64 greedy tokens.

| Workload | Time |
|---|---|
| Decoding with KV-cache | 1.57 ms/token |
| Decoding by recomputing the prefix (no cache) | 3.99 ms/token |
| `transformers` 5.25 + PyTorch, same weights, `generate(use_cache=True)` | 1.39 ms/token |
| Attention forward+backward, 8×8×256×64, causal — fused primitive | 35.3 ms |
| Same, composed from `matmul`/`where`/`softmax` ops | 38.2 ms |
| Training step, batch 8 × 64 tokens — full fine-tuning (AdamW) | 58.0 ms |
| Training step — LoRA r=8 on q/k/v/o (only adapters updated) | 47.0 ms |

* The KV-cache makes decoding 2.5× faster than recomputing the prefix at this length (the gap grows with
  sequence length); per-token latency is within ~15% of PyTorch for this small model (across runs the two
  have measured 1.46–1.57 vs 1.39–1.62 ms/token).
* The first version of the fused attention primitive recomputed probabilities in backward and was *slower*
  than the composite (54 ms vs 38 ms); saving the probabilities in the forward pass fixed this (35 ms).
* ONNX Runtime's time for the transformer layer varies between runs on this laptop (1.97–3.29 ms observed).

### Serving

8 concurrent client threads on the same machine, batch-1 requests, MLP 784 → 256 → 10 exported to `.axm`,
`max_batch_size=32`, `batch_timeout_ms=1`, access log off.

| Protocol | Throughput | p50 latency | p99 latency |
|---|---|---|---|
| v1 REST, JSON (`ModelClient`) | 701 req/s | 10.7 ms | 23.6 ms |
| KServe v2 REST, binary tensors (`tritonclient.http`) | 2,834 req/s | 2.6 ms | 5.9 ms |
| KServe v2 gRPC (`GrpcClient`) | 2,630 req/s | 3.0 ms | 4.1 ms |

Encoding 784 floats as JSON dominates the v1 numbers; the binary protocols are ~4× faster for this payload.
Client and server share the CPU, so absolute numbers understate a dedicated server.

### Compiler

Inference latency of the same exported graph through `InferenceSession` and `InferenceSession(optimize=True)`.

| Workload | eager `no_grad` | session | optimised |
|---|---|---|---|
| CNN, 3 × (Conv → BatchNorm → ReLU) + pool + Linear, 32×3×32×32 | 22.8 ms | 22.6 ms | 20.6 ms |
| Transformer encoder layer, 16×64×256 | 7.5 ms | 7.4 ms | 7.2 ms |
| ONNX-imported transformer layer (attention decomposed → re-fused) | — | 7.2 ms | 7.2 ms |
| Small transformer layer, 1×8×64 | — | 167 µs | 147 µs |
| 4 × (Linear → LayerNorm → GELU), 1×64 | — | 139 µs | 106 µs |

Fusion barely changes compute-bound CPU workloads (BLAS dominates); it removes Python dispatch overhead for
small models. GPU numbers: run `benchmarks/run_benchmarks.py` on a CUDA machine (the `gpu` section reports CUDA
event timings) — none were measured for this release.

### Data loading

2,048 samples whose `__getitem__` runs a pure-Python loop (GIL-bound, like decoding or Python augmentation),
batch 64, time per epoch. Measured while a large download was running on the same laptop, so absolute times
are ~50% higher than on an idle machine; all four configurations ran under the same conditions.

| Configuration | ms / epoch |
|---|---|
| no workers | 1,052 |
| 4 threads | 1,091 |
| 4 processes, re-spawned every epoch | 3,801 |
| 4 persistent processes | 497 |

Threads do not help GIL-bound loading; processes do, but only when the ~0.5 s start-up of each worker is
amortised (`persistent_workers=True`) or epochs are long. With 10× more work per sample, even re-spawned
process workers were 2.4× faster than no workers (9.66 s → 4.04 s per epoch).

## Run 3 — int8 arithmetic and the runtime-only wheel, same machine — 2026-12-02

### INT8 inference

MLP 1024 → 1024 → 1024 → 1024 (ReLU), `quantize(model, dtype="int8")` (dynamic per-row activation scales),
ms per call, two runs of `int8_inference()` (second run in brackets). ONNX Runtime 1.32, all cores.

| Batch | Axyvora fp32 | Axyvora int8 | ONNX Runtime fp32 | ONNX Runtime int8 |
|---|---|---|---|---|
| 1 | 0.13 (0.17) | 1.82 (2.08) | 0.11 (0.11) | 0.07 (0.09) |
| 64 | 1.00 (0.99) | 3.57 (3.56) | 1.53 (1.30) | 0.91 (0.89) |

**Int8 is slower than fp32 in Axyvora's NumPy runtime** (3.6–14×): NumPy has no int8 GEMM, so the exact
integer product goes through float32 BLAS after casting the int8 operands on every call. That cast of the
weights dominates at batch 1. The int8 path is there for exact parity with integer deployments, and it keeps
weights 4× smaller in memory. Exported to ONNX (`MatMulInteger`), the same model is **1.25–1.7× faster than
fp32 in ONNX Runtime**, which has int8 kernels. For speed inside Axyvora, use `mode="weight_only"`: the weights
are de-quantised once at load and the speed is that of fp32. Accuracy: the int8 outputs differ from fp32 by
~1e-2 relative (max) on this model; the integer product itself is bit-exact (tested against int64 matmul).

### Runtime-only wheel

`python tools/build_runtime.py` (see [docs/deployment.md](docs/deployment.md#runtime-only-package)):

| Wheel | Size | Python files (uncompressed) | Runtime dependencies |
|---|---|---|---|
| `axyvora-ml` | 353 kB | 108 files, 1.11 MB | numpy |
| `axyvora-runtime` | 157 kB | 49 files, 0.49 MB | numpy |

`import axyvora` loads the same core modules in both packages (training packages are imported lazily in the
full package too). Import time is therefore not a reason to prefer the runtime wheel; it depends mostly on
whether the optional SciPy is installed (~100 ms without, ~300 ms with, on this machine).

## Run 4 — advanced capabilities, Apple M2 (8 GB), NumPy 2.5, Accelerate BLAS — 2026-12-03

Every number below was measured on this machine by the named test, example or script. Nothing is
estimated or copied from other sources. The PyTorch figures use PyTorch 2.15 CPU on the same machine.

### Core

| What | Result | Source |
|---|---|---|
| Gradient checkpointing, 8-layer LLaMA-style LM, 4×256 tokens | peak memory 174 → 45 MiB (3.9×), +15 % time, bit-identical gradients | `tests/test_core_advanced.py`, script in docs/advanced.md |
| `amp.autocast(float16)` vs `torch.autocast(cpu, float16)` | outputs agree to 4.9e-4 (fp16 rounding); same op policy | `tests/test_core_advanced.py` |
| Sparse × dense matmul, forward + backward, 64 columns | 200k nnz: 38 ms vs PyTorch CSR 35 ms; 1M nnz: 248 ms vs 133 ms (PyTorch computes no gradient w.r.t. the sparse values; Axyvora does) | measured with SciPy installed; NumPy-only path is ~6× slower |
| `jit` with data-dependent control flow | one trace per branch, then replayed; eager fallback after `max_specializations` | `tests/test_core_advanced.py` |

### LLM serving (`benchmarks/llm_serving.py`)

| What | Result |
|---|---|
| 32 requests, 1,674 output tokens with lengths 8–95, 4-layer 256-wide model | sequential `generate` 619 tok/s; static batches of 8: 1,483 tok/s; `LLMEngine` with 8 sequences: 2,006 tok/s; with 32 sequences: 2,680 tok/s |
| Prefix caching, 512-token shared system prompt | time to first token 235 → 16 ms |
| Speculative decoding: 75.6M-parameter target, 0.05M-parameter draft, both trained, k = 2–6 | 0.70–0.82× (slower); output identical; acceptance 0.25–0.49 |

Speculative decoding is slower here because the CPU backend has no cheap verification. On Apple
Accelerate a 5-row matmul costs 5.6× a 1-row matmul (242 µs vs 43 µs at 768×2048), so verifying
k + 1 tokens costs nearly as much as decoding them. The algorithm is exact (tested); the speed-up
needs hardware where batched verification is nearly free (GPUs), which was not measured.

### Systems

| What | Result |
|---|---|
| Tensor parallelism, LLaMA-style LM on 2 and 4 processes | logits within 1.8e-7, gradient shards within 7e-9, generation identical to one process |
| Compiler autotune, 4-layer transformer encoder (8×512×256) | 9 candidates in 48 s; best 1.04× the default. The attention block size matters (smallest block 2.3× slower), and the default is already near-optimal here |
| Caching allocator vs `np.empty` (38 MB image batches, or rotating 4–76 MB buffers) | no measurable difference on macOS (its allocator already caches large blocks); not measured on Linux or GPU |
| `hardware.plan_batch_size`, MLP 256-512-10, 2 ms budget | batch 256 (1.27 ms, 202k items/s) |

### Model optimisation (`examples/30_model_compression.py`)

| What | Result |
|---|---|
| Distillation, 32-unit student, 600 labels | test accuracy 0.79 from scratch → 0.80 with KD → 0.86 with KD on 2,000 unlabelled inputs (teacher 0.91) |
| Structured channel pruning, digits CNN, 50 % of channels | 151k → 38k parameters, 19.0 → 10.3 ms per 256 images, accuracy 0.987 → 0.988 after 2 epochs of fine-tuning |
| One-shot NAS supernet, 8 epochs | sub-networks extracted exactly; inherited-weight accuracy 0.73 vs 0.81 when the same architecture is trained alone (inherited weights rank architectures; fine-tune the winner) |

### Learning paradigms

| What | Result |
|---|---|
| GCN on a planted-partition graph (30 labels) | 0.99 vs MLP 0.45 (GAT 0.90, GraphSAGE 0.81) |
| Forecasting, 25-window backtest (MASE) | N-BEATS 0.48, DLinear 0.76, seasonal naive 0.98, Holt-Winters 1.24, naive 2.12 |
| PPO, cart-pole, 60k steps | evaluation return 435/500 in 4.3 s (random policy 19) |
| DQN, cart-pole, 25k steps | evaluation return 115 in 21 s (learning, not solved) |
| FedAvg over 10 clients, 60 rounds | IID 0.894, non-IID (2 classes per client) 0.61–0.66, centralised 0.911; FedProx (μ = 0.1) gave no gain |
| Robust aggregation, 2 of 10 malicious clients | FedAvg 0.14; median 0.32; trimmed mean 0.32 (10 rounds) |
| Online learning, label rule flips, 1,000-sample replay | accuracy in the 500 samples after the drift: 0.26 → 0.89 with ADWIN clearing stale replay |

### AI applications

| What | Result |
|---|---|
| Vector search, 20k × 64 clustered vectors, recall@10 | flat 0.33 ms per query (batched); IVF nprobe = 4: 0.08 ms, recall 1.000; HNSW ef = 64: 3.3 ms, recall 0.995, 52 s to build (pure Python, slower than exact search at this size) |
| RAG retrieval, 110 heading queries over `docs/`, recall@5 | BM25 0.95, hashed dense 0.87, hybrid with RRF 0.96 |
| CLIP-style model on digits and captions | zero-shot accuracy 0.67 after 12 epochs (chance 0.10) |
| Gaussian-copula synthesiser, mixed table | mean KS 0.017; correlation gap 0.04; no copied rows. Train-on-synthetic accuracy falls to 0.68 on an XOR-type label, because a copula models pairwise dependence, not interactions |

### Governance

| What | Result |
|---|---|
| Text watermark (γ = 0.25, δ = 2), 200 tokens | z = 13–14 when watermarked, about 1.5 without, and below 0 with the wrong key |
| Weight watermark, 32 bits in a 256→64 layer | bit error 0.50 → 0.00 without hurting accuracy (test checks within 0.05) |
| Energy on macOS | `method: "estimate"` (CPU seconds × 10 W). Linux RAPL and NVML were not available on this machine, so energy was not measured |

## Reference numbers in the README

The table in the [README](README.md#performance) was measured by the original authors on a 4-vCPU x86-64
cloud VM with OpenBLAS and PyTorch 2.15 CPU as a reference. It has not been re-measured on that hardware since;
the numbers above are from a different machine and are not directly comparable with it.
