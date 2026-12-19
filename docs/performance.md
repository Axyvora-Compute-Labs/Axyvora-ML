# Performance

## Where the time goes

Each primitive runs as one or a few NumPy calls. Total time is roughly *Σ(kernel time) + per-op Python
overhead* (a few microseconds per op). Large matrix multiplies are executed by NumPy's BLAS and are close to
optimal; element-wise chains allocate temporaries; convolutions use an im2col + GEMM formulation.

## Start-up time

`import axyvora` loads NumPy and the standard library, and nothing else: about 0.15 s with the default
install (Apple M2 in Low Power Mode; Python alone takes 0.03 s of it). SciPy, Numba, JAX, Dask,
pandas, ONNX Runtime and the other optional libraries are imported the first time the code that needs
them runs, and subpackages when they are first used, so a script, a CLI command or a model server
pays only for what it calls. `python benchmarks/run_benchmarks.py --only startup/import` measures it;
`tests/test_facets.py` fails if an import starts loading an optional library.

## Benchmarks

`python benchmarks/run_benchmarks.py` (results below: 4-vCPU x86-64 VM, Python 3.13, NumPy 2.5 with OpenBLAS,
PyTorch 2.15 CPU as a reference; median times):

| Workload | Axyvora ML | PyTorch CPU |
|---|---|---|
| MLP train step 128×784→512→256→10, Adam | 4.6 ms | 2.3 ms |
| same, functional step eager → `ax.jit` | 6.8 → 5.7 ms | — |
| small functional MLP step (64×8→32→32→3) eager → `ax.jit` | 0.77 → 0.36 ms | — |
| CNN train step 32×1×28×28 (2 conv + pool + fc) | 24.7 ms | 6.0 ms |
| Transformer encoder layer train step 16×64×128 | 25.7 ms | 7.8 ms |
| MLP inference batch 1 / 64 (`InferenceSession`) | 0.12 / 0.39 ms | — |

Your numbers will differ with CPU, BLAS library and thread settings; run the script on your hardware.

## Tips

* **Use float32** (the default). float64 doubles memory traffic.
* **Batch work.** Per-op overhead is amortised over larger tensors.
* **`ax.jit`** compiled functions skip Python-level model code and autograd bookkeeping — most useful for
  small models, RL policies and functional training steps.
* **Install SciPy** (`pip install "axyvora-ml[fast]"`) for a faster exact `erf` (GELU), or use
  `nn.GELU(approximate="tanh")`.
* **BLAS threads**: for many small matrices, `OMP_NUM_THREADS=1` (or `OPENBLAS_NUM_THREADS=1`) per process
  and running several processes can beat one multi-threaded process.
* **Recurrent models** loop over time in Python. Keep hidden sizes reasonably large relative to the sequence
  length, or prefer convolutions / attention for long sequences.
* **Serving**: enable micro-batching (`--max-batch-size`) to turn many small requests into fewer GEMMs, and
  use `InferenceSession(precompute=True)` (the default).

## Profiling

```python
with ax.utils.profile() as prof:
    loss = model(x).sum()
    loss.backward()
print(prof.table(sort_by="total"))
```

The profiler times every primitive (forward and backward ops), reports calls, total / average / max time,
share of time and output bytes, plus the Python overhead outside ops.

## Engine optimisations already in place

* Gradients are summed in place into engine-owned buffers.
* Gradients of slices (`x[t]`, `chunk`, …) are scattered directly into one buffer instead of materialising a
  zero tensor per slice — O(T) instead of O(T²) memory traffic for RNN-style code.
* Max pooling keeps its output when a gradient can follow; the backward routes the gradient with it
  instead of pooling again (forward + backward 1.2x faster), with bitwise the same gradients.
* Fused primitives: `Linear` (one GEMM for any batch rank), `ReluBackward`, `GeluBackward`, `LogSoftmax`,
  `Softmax`, `LogSumExp`.
* Convolutions build NHWC column buffers from contiguous shifted views and run a single GEMM (batched GEMM for
  grouped convolutions); non-overlapping pooling uses tiled views.
* Exported graphs are constant-folded, dead-code-eliminated and executed with liveness-based buffer freeing.
