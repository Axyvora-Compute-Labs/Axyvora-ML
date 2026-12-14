# Compiler, profiling and GPU

## `ax.compile`: optimised inference graphs

```python
fast = ax.compile(model.eval())       # or a function of tensors
y = fast(x)                           # traced + optimised on the first call per input signature
print(fast.report)                    # nodes before/after and what each pass removed
print(fast.profile(x).table())        # per-op time of the optimised graph
```

The model is traced into a graph of primitive ops (with a dynamic batch dimension by default, so all batch
sizes share one graph), optimised, and executed without autograd bookkeeping. For compiled *training* steps use
[`ax.jit`](function-transforms.md); exported files can be optimised at load time with
`ax.load_model("model.axm", optimize=True)` (`.onnx` too) — the stored file is not changed.

### Passes

| Pass | What it does |
|---|---|
| `cse` | identical ops on identical inputs run once |
| `fold_affine` | `Conv2d` / `Linear` followed by per-channel `Add`/`Sub`/`Mul`/`Div` by constants — eval-mode BatchNorm, scaling, bias — is folded into the weights: one convolution (+ one bias add) instead of six ops |
| `fuse_normalization` | the 9-op LayerNorm and 6–7-op RMSNorm sub-graphs become one `FusedLayerNorm` / `FusedRMSNorm` kernel |
| `fuse_attention` | `MatMul(q, kᵀ) [· scale] [+ mask] → Softmax → MatMul(v)` becomes the fused, blocked `Attention` primitive (useful for graphs imported from ONNX, where attention arrives decomposed) |
| `fuse_elementwise` | chains of element-wise ops become one `FusedElementwise` node that reuses a single output buffer on CPU and is compiled to **one CUDA kernel** on GPU |

All passes are numerically equivalent rewrites up to floating-point rounding (BatchNorm folding changes the
order of operations: expect differences of ~1e-7 relative). Choose passes with `ax.compile(model,
passes=["fold_affine", ...])`. Fused primitives have differentiable backward passes (checked with
`gradcheck` / `gradgradcheck`), but compiled models are meant for inference.

### What to expect on a CPU

Measured on an Apple M-series laptop ([BENCHMARKS.md](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/BENCHMARKS.md#compiler)):

| Workload | `InferenceSession` | optimised |
|---|---|---|
| CNN with 3 Conv+BatchNorm blocks, batch 32×3×32×32 | 22.6 ms | 20.6 ms (−9%) |
| Transformer encoder layer, 16×64×256 | 7.4 ms | 7.2 ms (−3%) |
| Small transformer layer, 1×8×64 (overhead-bound) | 167 µs | 147 µs (−12%) |
| 4 × (Linear → LayerNorm → GELU), batch 1 × 64 | 139 µs | 106 µs (−24%) |

Large CPU workloads are dominated by convolutions and matrix multiplications that NumPy already runs in BLAS, so
graph-level fusion saves little there; it pays off for small, overhead-bound models (online inference, RL,
batch-1 serving) and — through kernel generation — on GPUs, where it removes memory round-trips.

### Memory planning and memory-aware scheduling

Executors free each intermediate tensor right after its last use, so the order of the ops decides
how many are alive at once. `compiled.memory_plan(*inputs)` measures every value once and simulates
that liveness. It reports:

* `peak_bytes` and the step and op where the peak happens;
* `total_bytes`, what the intermediates would need with no reuse;
* a static arena layout: `offsets[value]`, placed greedily by size so that tensors alive at the same
  time never overlap, and `arena_bytes`, the single buffer that layout needs.

`ax.compile(model, schedule="memory")` reorders the ops to lower that peak. The ops and their inputs
do not change, so results are bit-identical. The new order is kept only if its simulated peak is
lower, and graphs with random ops are left alone. `report["schedule"]` gives the peak before and
after.

| 6 parallel branches (d=256, width 2048), batch 256 | default order | `schedule="memory"` |
|---|---|---|
| simulated peak of intermediates | 14.0 MiB | 5.25 MiB |
| measured peak (`tracemalloc`, one call) | 14.0 MiB | 5.28 MiB |
| time per call | 10.3 ms | 9.6 ms |

Models that are already a straight chain gain nothing: there is no other order. The functions are
also available on raw graphs: `axyvora.compiler.plan_memory(graph, *inputs)` and
`schedule_for_memory(graph, *inputs)`.

### Profiling

`compiled.profile(*inputs, runs=10)` and `InferenceSession.profile(*inputs)` return an `ExecutionProfile`:
`by_op` (total seconds and call count per op type), `by_node`, `total` and a printable `table()`. On GPUs every
node is synchronised before it is timed. For eager code, `axyvora.utils.profile()` records forward and
backward ops.

## GPU (CUDA)

The CUDA backend runs every primitive through [CuPy](https://cupy.dev) when tensors live on a `cuda` device:

```bash
pip install "axyvora-ml[cuda]"          # CuPy for CUDA 12; needs an NVIDIA GPU
```

```python
from axyvora import gpu

model = model.to("cuda")
x = ax.tensor(batch, device="cuda")
loss = loss_fn(model(x), y.to("cuda"))
loss.backward()                         # gradients on the GPU
gpu.synchronize()
print(gpu.get_device_name(0), gpu.memory_summary())
gpu.empty_cache()                       # return cached blocks to the driver
gpu.set_memory_limit(fraction=0.5)      # cap the memory pool
ms = gpu.time_kernel(lambda: model(x))  # CUDA-event timing
```

* `axyvora.gpu`: `is_available`, `device_count`, `get_device_name`, `get_device_properties`, `synchronize`,
  `memory_allocated`, `memory_reserved`, `max_memory_allocated`, `reset_peak_memory_stats`, `empty_cache`,
  `set_memory_limit`, `memory_summary`, `time_kernel`.
* Fused element-wise chains are compiled into a single `cupy.ElementwiseKernel` (generated CUDA C, cached per
  program and dtype).
* **float16** runs natively on GPUs; on CPUs its matrix products run on the float32 BLAS and its elementwise
  math is emulated by NumPy, slower than float32. Every core op's
  forward and backward pass is tested in float16 against float32. Use `axyvora.amp.MixedPrecisionOptimizer` to
  train in float16 — pure float16 Adam is unstable because `eps=1e-8` underflows.
* **bfloat16** compute is not available: neither NumPy nor CuPy has a bfloat16 array type.
  `ax.dtypes.round_to_bfloat16` simulates its precision (bit-exact with PyTorch's conversion), and bfloat16
  safetensors checkpoints load as float32.
* Apple-silicon (Metal) GPUs are not supported.
* AMD GPUs: CuPy's ROCm build exposes the same API, and `gpu.platform()` reports `backend: "rocm"` when it is
  installed. **This path has not been run on AMD hardware**, so treat it as untested.

`gpu.platform()` says what this machine has: `{"backend": "cuda" | "rocm" | None, "devices", "runtime_version",
"detected": [...]}`. `detected` lists hardware seen even without a usable backend, for example `"nvidia"`
(the driver or `nvidia-smi`), `"amd-rocm"` or `"apple-metal"`. `gpu.utilization()` returns per-GPU busy time, memory,
temperature and power through NVML (`pip install nvidia-ml-py`). It works without CuPy, so a monitoring process
can watch GPUs that another process uses, and `axyvora dashboard` shows it. It returns `[]` where there is no
NVIDIA driver.

### Testing status

`tests/test_gpu.py` contains a CPU/GPU consistency suite (forward and backward of 21 ops in float32 and
float16, a full training run compared parameter-by-parameter, the memory API, and the generated CUDA kernels).
It runs on any machine with CUDA and is skipped — with an explicit "hardware-gated" reason — elsewhere. The
`GPU` GitHub workflow (`.github/workflows/gpu.yml`) runs it on a self-hosted NVIDIA runner and fails if any
GPU test is skipped there. **These GPU tests have not been run during development of this release** (no NVIDIA
hardware was available); the generated kernel expressions are validated on CPU by evaluating the same
expression tree emitted as NumPy code.
