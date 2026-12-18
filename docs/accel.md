# Accelerated execution and benchmarking (`axyvora.accel`)

`axyvora.accel` puts every way of running a model behind one function, tells you what stops a
model from being compiled, keeps inference and training under a memory limit, and measures all of
it with one benchmark harness.

```python
import axyvora as ax

fast = ax.accel.optimize(model, "compile", "reduce-overhead", example_inputs=x)  # Axyvora graph compiler
ort = ax.accel.optimize(model, "onnxruntime", example_inputs=x)                  # ONNX Runtime kernels
best = ax.accel.optimize(model, "auto", example_inputs=x)                        # measure all, keep the fastest
y = fast(x)                                      # same outputs as model(x): checked against eager on `x`

print(ax.accel.explain(model, x))                # graph breaks: where, why, how to fix
lean = ax.accel.optimize(model, "compile", memory_limit="256MB", example_inputs=big_batch)  # micro-batches
plan = ax.accel.plan_training_memory(model, loss_fn, (xb, yb), "512MB")         # checkpointing/accumulation
```

```bash
python -m axyvora.accel backends                      # what can run here, and why not
python benchmarks/bench.py --model mlp,cnn,transformer --backends eager,compile,onnxruntime,torch-compile \
    --batch 1,8,32,128 --out results/accel           # the same as: axyvora accel bench ...
```

## Architecture

```text
src/axyvora/accel/
  base.py       Backend / Runner plugin interface, registry, optimize(), OptimizedModel, accuracy check
  native.py     Axyvora models: eager, jit, compile (default | reduce-overhead | max-autotune),
                export (the .axm serving path), onnxruntime
  external.py   PyTorch models: torch-eager, torch-compile, torchscript, torch-onnxrt, tensorrt;
                Keras models: tf-eager, tf-xla. Optional: missing packages make a backend unavailable.
  explain.py    graph-break analysis (Axyvora recording tracer; torch._dynamo.explain)
  memory.py     measured peak memory, micro-batching under a limit, training memory planner
  models.py     benchmark models (mlp, cnn, transformer) with weight-identical PyTorch twins
  stats.py      timing methodology (warm-up, rounds, per-call percentiles)
  bench.py      the sweep, environment capture, JSON / CSV / Markdown / plots
  cli.py        python -m axyvora.accel {bench,explain,backends,models}; also `axyvora accel ...`
src/axyvora/compiler/pyexec.py   CodegenExecutor: generated straight-line executor (reduce-overhead)
benchmarks/bench.py              runs the CLI from a source checkout
tests/test_accel.py              37 tests: backends, parity, graph breaks, memory limits, harness, CLI
```

```mermaid
flowchart LR
    M["model<br/>(Axyvora / PyTorch / Keras)"] --> O["optimize(model, backend, mode,<br/>memory_limit, example_inputs)"]
    O --> E["explain(): graph breaks<br/>+ suggested fixes"]
    O --> R["registry → Backend.build()"]
    R --> RU["Runner<br/>prepare · call · to_numpy · sync"]
    RU --> OM["OptimizedModel<br/>drop-in callable"]
    OM --> A["accuracy check<br/>vs eager fp32"]
    OM --> MEM["memory plan<br/>(micro-batches, measured)"]
    B["BenchConfig"] --> H["run_benchmark()"]
    H --> O
    H --> T["time_calls(): warm-up,<br/>rounds, p50/p95/p99"]
    H --> P["peak memory<br/>(tracemalloc / CUDA)"]
    H --> OUT["results.json · results.csv<br/>summary.md · plots"]
```

**The plugin interface.** A `Backend` declares `name`, `framework` (which models it accepts),
`modes`, `precisions` and `requires` (importable modules). `availability(device)` returns `None` or
the reason it cannot run (missing package, no GPU), so a missing optional dependency is never an
import error: `backends()` lists it as unavailable and the harness records it as *skipped*.
`build(model, example, mode=, dynamic=, precision=, device=)` returns a `Runner`, which converts
inputs once (`prepare`), runs (`__call__`), converts outputs back to NumPy (`to_numpy`) and waits for
the device (`sync`; GPU runners also time with CUDA events). Add your own:

```python
class MyBackend(ax.accel.Backend):
    name, framework, requires = "my-backend", "axyvora", ("my_runtime",)

    def build(self, model, example, *, mode, dynamic, precision, device):
        return MyRunner(...)        # an ax.accel.Runner

ax.accel.register_backend(MyBackend)
```

## Backends

| Backend | Models | Modes | Precisions | What it does |
|---|---|---|---|---|
| `eager` | Axyvora | default | fp32, fp16 | op by op under `no_grad`: the baseline |
| `jit` | Axyvora | default | fp32, fp16 | `ax.jit`: trace once per input *shape*, replay the graph; data-dependent branches become guards |
| `compile` | Axyvora | default, reduce-overhead, max-autotune | fp32, fp16 | `ax.compile`: CSE, BatchNorm/affine folding, norm and attention fusion, element-wise fusion; one graph for every batch size. `reduce-overhead` adds the generated executor; `max-autotune` measures pass pipelines and kernel settings |
| `export` | Axyvora | default, plain | fp32, fp16 | `ax.export` → `.axm` → `InferenceSession`: exactly what `axyvora serve` runs |
| `onnxruntime` | Axyvora | default, basic | fp32, fp16 | `ax.onnx.export` → ONNX Runtime (CPU; CUDA with `onnxruntime-gpu`) |
| `torch-eager` | PyTorch | default | fp32, fp16, bf16 | `inference_mode` baseline for the torch backends |
| `torch-compile` | PyTorch | default, reduce-overhead, max-autotune, max-autotune-no-cudagraphs | fp32, fp16, bf16 | TorchDynamo + TorchInductor (C++ on CPUs, Triton on GPUs) |
| `torchscript` | PyTorch | default | fp32, fp16, bf16 | `torch.jit.trace` + `freeze` + `optimize_for_inference`; unavailable with PyTorch releases that no longer have `torch.jit.trace` (2.16) |
| `torch-onnxrt` | PyTorch | default | fp32 | `torch.onnx.export` (TorchScript exporter) + ONNX Runtime |
| `tensorrt` | PyTorch | default | fp32, fp16 | Torch-TensorRT, NVIDIA GPUs only |
| `tf-eager`, `tf-xla` | Keras | default | fp32 | eager, and `tf.function(jit_compile=True)` |

NumPy has no bfloat16 arithmetic, so `bf16` is for the torch backends. NumPy has no float16 matrix
product either: Axyvora multiplies float16 matrices on the float32 BLAS and rounds the result back to
float16, and elementwise float16 ops are emulated, so `fp16` is not faster than `fp32` on CPUs. It
halves the stored weights, not the per-call peak (see [Measured results](#measured-results)). The native backends run on the CPU.
`tensorrt`, `tf-*` and every GPU path are implemented but **not exercised by this repository's test
machine** (no NVIDIA GPU, no TensorFlow); they are reported as unavailable there.

`optimize()` options: `dynamic=True` (default) builds one graph for all batch sizes (`False`: one per
input shape); `check=True` compares outputs with eager on `example_inputs` and raises `AccuracyError`
beyond the tolerance (fp32 1e-4, fp16 1e-2, bf16 5e-2 relative to the largest reference value;
`check="warn"` only logs); `explain` reports graph breaks (on by default for graph-capturing backends
when examples are given). `backend="auto"` measures every available backend for the model's framework
and returns the fastest one whose outputs match eager (`.candidates` lists the measurements).

## Graph breaks

A *graph break* is anything that keeps a model from being captured as one static graph.
`ax.accel.explain(model, *example_inputs)` finds them, with the source line and a fix:

```text
axyvora model: 1 graph(s), 1 break(s)
  [data-dependent] models/router.py:42: if h.sum().item() > 0:
      a traced value was converted to Python
      affects: jit (one specialisation per value), compile, export, onnxruntime
      fix: ... select with ax.where(cond, a, b) instead of `if`, take loop bounds from shapes ...
```

| Kind | Typical cause | Consequence | Fix |
|---|---|---|---|
| data-dependent | `if t.sum() > 0`, `.item()`, `int(t)` as a loop bound | `jit` traces one specialisation per value (then runs eagerly); `compile`/`export`/ONNX fail | `ax.where`; bounds from shapes; move reads out of `forward` |
| in-place | `t.add_()`, `t[i] = v`, BatchNorm statistics in training mode | capture stops | out-of-place ops, `x.at[i].set(v)`, `model.eval()` |
| export / dynamic-batch | a batch size baked into the code (`reshape(32, -1)`) | export fails, or only static shapes work | `reshape(x.shape[0], -1)`; meanwhile `dynamic=False` |
| onnx | an op without an ONNX translator | `onnxruntime` fails | `ax.onnx.register_op`, or the `export`/`compile` backends |
| graph-break (torch) | anything `torch._dynamo.explain` reports | Dynamo splits the graph, falls back to Python in between | per reason: `torch.where`/`torch.cond`, `capture_scalar_outputs`, remove prints, `allow_in_graph` |

`python -m axyvora.accel explain --model package.module:factory [--framework torch]` prints the
same report for your model.

## Memory limits

Peak memory is **measured**: NumPy reports every allocation to `tracemalloc`, so the peak of a call
is exact for the NumPy-backed backends (`eager`, `jit`, `compile`, `export`). ONNX Runtime and
PyTorch on CPUs allocate outside Python's allocator, so their peak is not reported (`–`) and
`memory_limit` is refused for them; on CUDA the harness uses `torch.cuda.max_memory_allocated`.

**Inference** — `optimize(..., memory_limit="256MB")`: the call is probed at two small batch sizes, a
linear fit gives the largest micro-batch that should fit, and the micro-batched call is then measured
at the example batch size; the micro-batch shrinks until the measured peak (weights + backend
constants + inputs + activations + outputs) is under the limit, else `MemoryLimitError` explains
what does not fit. This is the batch-splitting idea of memory-safe compilation (XLA, NeurIPS 2022)
applied at the model boundary. Measured on a 512-2048-2048-16 MLP at batch 4096 (`eager`):

| limit | plan | measured peak |
|---|---|---|
| none | one call | 188 MiB (weights 20 + inputs 8 + call 160) |
| 100 MiB | 3 micro-batches of 1374 | 82 MiB |
| 60 MiB | 7 micro-batches of 606 | 52 MiB |

The outputs are identical, and the time per batch moved from 169 ms (2 chunks) to 177 ms (7 chunks)
in that run. `compile` keeps its own copy of the weights (20 MiB more for this model): the report
counts it.

**Training** — `plan_training_memory(model, loss_fn, (inputs..., target), limit)` measures candidate
strategies — activation checkpointing (recompute activations in the backward pass; applies to
`nn.Sequential` and transformer stacks) and gradient accumulation over 2, 4, 8, ... micro-batches —
and keeps the fastest one under the limit. A strategy with more overhead must be at least 5% faster
than a simpler one that fits, so timing noise does not pick it; `plan.step(optimizer, x, y)` trains
with the chosen one. Gradients
with accumulation equal the full-batch gradients (tested). Measured for `nn.Sequential` of
8 × (`Linear(256, 256)`, `GELU`) and `Linear(256, 10)` at batch 512 with cross-entropy; the peaks
include the 6.05 MiB of weights and optimizer state:

| limit | chosen | measured peak | ms per step |
|---|---|---|---|
| 64 MB | plain | 19.1 MiB | 11.0 |
| 18 MiB | 2 micro-batches | 14.6 MiB | 11.9 |
| 14 MiB | 4 micro-batches (checkpointing also fits, 13.6 MiB, but takes 18.9 ms) | 12.4 MiB | 14.3 |
| 11 MiB | checkpointing + 4 micro-batches | 10.4 MiB | 24.1 |

## The benchmark harness

```bash
python benchmarks/bench.py --model mlp,cnn,transformer \
    --backends eager,jit,compile,export,onnxruntime,torch-eager,torch-compile,torchscript \
    --modes compile=default,reduce-overhead --batch 1,8,32,128 --precision fp32 \
    --rounds 5 --min-time 0.5 --out results/accel --plot
```

| Flag | Meaning |
|---|---|
| `--model` | `mlp`, `cnn` (alias `resnet`), `transformer` (alias `bert`), or `package.module:factory` returning a `ModelSpec` or `(model, make_inputs)` |
| `--backends` | names from `backends`; aliases `inductor`, `onnxrt`/`ort`, `trt`, `xla`, `ts` |
| `--modes BACKEND=M1,M2` | modes per backend (repeatable); default: the backend's first mode |
| `--batch`, `--precision` | the sweep: batch sizes; `fp32`, `fp16`, `bf16` |
| `--rounds`, `--min-time`, `--warmup` | timing: rounds, seconds of timed calls per cell, warm-up calls |
| `--static` | one graph per shape (default: dynamic batch) |
| `--memory-limit` | run the NumPy-backed backends under a limit (micro-batching) |
| `--threads`, `--seed`, `--device` | BLAS/torch threads, seed for weights and inputs, `cpu`/`cuda` |
| `--config FILE.json` | the same settings as a file (keys are `BenchConfig` fields); flags override it |
| `--quick` | smoke run: 2 rounds, 0.1 s per cell, batches 1 and 8 |

**Methodology.** Models are built from a fixed seed; inputs use `seed + batch`. Each
backend/mode/precision is built once (on the smallest batch size ≥ 2) and then called at every batch
size. Per cell: the first call is timed on its own (`first_call_ms`: warm-up cost, including
re-tracing for backends that specialise on shapes), then `--warmup` untimed calls, then `--rounds`
rounds of calls (calibrated so all rounds together last `--min-time` seconds). Every call is timed on
its own with `perf_counter_ns` after `sync()` (`torch.cuda.synchronize`, or CUDA events on GPUs). The
environment (versions, BLAS, CPU count, load average, macOS Low Power Mode, git commit, seed) is
saved with the results, and warnings are printed when the machine is loaded or throttled.

**Reading the results.** `summary.md` has one table per model (p50 latency per batch size with the
speed-up over eager of the *same framework*, compile time, max relative error, peak memory, graph
breaks) and a geometric-mean table. `results.csv` / `results.json` hold every metric per cell:

| Column | Meaning |
|---|---|
| `compile_s` | building: tracing, passes, export, session creation; for `torch-compile` also Inductor's code generation |
| `first_call_ms` | the first call at that batch size |
| `p50_ms`, `p95_ms`, `p99_ms`, `mean_ms ± std_ms` | per-call latency over every timed call |
| `round_mean_ms ± round_std_ms` | spread of the per-round means: a large value means the machine was not steady |
| `throughput ± throughput_std` | samples per second (from the round means) |
| `peak_mb`, `weights_mb` | extra memory of one call; parameters and buffers |
| `max_abs_err`, `max_rel_err`, `accuracy_ok` | against eager fp32 of the same framework; `max_rel = max abs diff / max abs reference` |
| `graph_breaks`, `graphs` | breaks found by `explain`; graphs compiled so far (recompilations + 1) |
| `speedup`, `speedup_vs_axyvora_eager` | eager p50 / this p50 (`torch-*` against `torch-eager`), and against Axyvora eager |

Compare two versions of the code with `benchmarks/compare.py --ab REF` (interleaved runs), not with
two separate sweeps.

## Measured results

Measured on an Apple M2 (8 cores, NumPy on Accelerate) with macOS Low Power Mode on, with
axyvora 0.1.0 plus this module, PyTorch 2.15.0 and ONNX Runtime 1.32.0. Absolute times hold for that
machine in that state only. Each number comes from a single sweep, so treat differences under
about 5% as noise.

**fp32, every backend.** The three models at batch sizes 1, 8, 32 and 128 (12 cells per backend),
5 rounds and 0.5 s of timed calls per cell. Every backend stayed within the fp32 tolerance (largest
relative error 8.8e-7).

| backend / mode | geomean vs eager of its framework | geomean vs Axyvora eager |
|---|---:|---:|
| `onnxruntime` | **1.99×** | 1.99× |
| `compile` reduce-overhead | 1.10× | 1.10× |
| `compile` default | 1.09× | 1.09× |
| `export` | 1.09× | 1.09× |
| `jit` | 1.01× | 1.01× |
| `torchscript` | **1.29×** | 3.00× |
| `torch-compile` | 1.00× | 2.32× |
| `torch-onnxrt` | 0.88× | 2.04× |
| `torch-eager` | 1.00× | 2.32× |

p50 latency in ms:

| model, batch | eager | compile (reduce-overhead) | onnxruntime | torch-eager | torch-compile | torchscript |
|---|---:|---:|---:|---:|---:|---:|
| mlp, 1 | 0.0838 | 0.0734 | 0.0348 | 0.0474 | 0.0576 | 0.0241 |
| mlp, 128 | 1.09 | 1.08 | 0.595 | 0.358 | 0.380 | 0.304 |
| cnn, 1 | 2.83 | 2.15 | 1.60 | 1.36 | 1.24 | 0.840 |
| cnn, 128 | 332 | 310 | 196 | 204 | 150 | 151 |
| transformer, 1 | 1.45 | 1.16 | 0.569 | 0.611 | 0.598 | 0.498 |
| transformer, 128 | 104 | 102 | 48.6 | 26.0 | 26.2 | 26.9 |

What this shows, including where nothing was gained:

- **For Axyvora models on CPUs, `onnxruntime` is the fast path:** 1.2–2.6× over eager in every cell.
- **`compile` helps where per-op overhead dominates:** 1.14–1.32× at batch 1 and 1.01–1.07× at
  batch 128, where the time goes to GEMMs and convolutions that it does not change. The generated
  executor of `reduce-overhead` adds about 1% over `default` (at best the MLP at batch 1:
  0.0766 → 0.0734 ms).
- **`jit` gained nothing here** (1.01×): 1.11–1.14× at batch 1 on the CNN and the transformer, but
  0.88–0.99× on the MLP.
- **`torch-compile` gained nothing overall on this CPU** (1.00×): 1.09–1.36× on the CNN, 1.0× on the
  transformer and 0.62–0.94× on the small MLP. `torchscript` (`freeze` + `optimize_for_inference`)
  was the best PyTorch backend here (1.29×).
- **`torch-onnxrt` was slower than torch eager** (0.88×), mostly on the transformer at batch ≥ 8
  (0.45–0.57×). We did not investigate why.
- **PyTorch eager is 2.3× faster than Axyvora eager** (geomean; 1.2–4.3× per cell, widest on the
  transformer at batch ≥ 32). ONNX Runtime closes the gap in 6 of the 12 cells (MLP at batch ≤ 32,
  CNN at batch ≥ 32, transformer at batch 1); in the others PyTorch is up to 2.1× faster.
- **Peak memory:** `compile` lowered the measured peak of one CNN call at batch 128 from 242 to
  226 MB (BatchNorm folded into the convolutions) and the transformer's from 92 to 84 MB.

**fp16 and bf16.** All three models at batch 1 and 32, with `eager`, `compile`, `onnxruntime`,
`torch-eager` and `torch-compile`. This sweep ran with a load average of 10 on 8 cores (the harness
printed a warning), so only ratios measured in the same sweep are quoted. Every cell stayed within
its precision's tolerance (largest relative error: fp16 1.6e-3, bf16 6.1e-3).

| backend | precision | geomean vs fp32 eager of its framework |
|---|---|---:|
| `onnxruntime` | fp32 | 2.06× |
| `onnxruntime` | fp16 | 1.68× |
| `compile` | fp16 | 0.51× |
| `eager` | fp16 | 0.46× |
| `torch-compile` | fp16 | 0.26× |
| `torch-compile` | bf16 | 0.23× |
| `torch-eager` | bf16 | 0.15× |
| `torch-eager` | fp16 | 0.14× |

On this CPU, **no backend was faster in fp16 or bf16 than in fp32** over the sweep. The closest was
ONNX Runtime: 1.68× in fp16 against 2.06× in fp32 (in single cells of two runs fp16 beat its fp32 by
5–11%). Nor did fp16 lower the per-call peak: 66.3 MB against 60.5 MB for the CNN and 25.5 against
23.0 MB for the transformer at batch 32 in `eager`. Normalisation and softmax compute in float32,
and the float16 matrix product works on float32 copies of its operands. What fp16 halves is the
weights at rest. Axyvora's fp16 used
to be much worse: NumPy has no float16 matrix product, so an fp16 model ran 30–90× slower than fp32
(the MLP at batch 32 took 33.3 ms against 0.36 ms). Float16 products now run on the float32 BLAS,
and the result is rounded back to float16. Measured with the old and new path interleaved in one
process, fp16 eager became 8× (MLP, batch 1) to 62× (MLP, batch 32) faster, and 21–28× faster on
the CNN and the transformer, with the same outputs. PyTorch's float16 CPU path was slow on the CNN
too: 129 ms at batch 1 in `torch-eager` fp16, against 2.0 ms in fp32 and 2.9 ms in `torch-compile`
fp16.

## Pitfalls

- **Graph breaks.** A break is not an error for `jit` and `torch-compile` — they fall back to Python
  around it — but it costs speed and, for data-dependent branches, one compilation per distinct value.
  The export paths (`export`, `onnxruntime`, serving) need zero breaks. Run `explain` first.
- **Recompilation.** Backends that specialise on shapes recompile for every new input shape:
  `jit` always (its cache keeps 64 signatures), `compile`/`export`/`onnxruntime` only with
  `dynamic=False`, `torch-compile` with `dynamic=False` until `torch._dynamo.config.recompile_limit`
  (8 by default; then it runs eagerly). Watch the `graphs` column; serve with a dynamic batch, or
  pad requests to a few fixed sizes.
- **First-run compile overhead.** Building costs `compile_s` once per model and the first call at a
  new shape costs `first_call_ms`. In the fp32 sweep above `torch-compile` took 2.0 s (MLP), 0.36 s (CNN) and
  0.22 s (transformer) to build with a warm cache. Inductor caches compiled code on disk, and the
  first compile on this machine, with an empty cache, took 13.7 s. `compile` took 0.01–0.14 s. Build and warm up before serving traffic, and never time the first call.
- **fp16 / bf16 accuracy drift.** Lower precision changes results: compare against fp32 eager
  (the harness does) and check `max_rel_err` and `accuracy_ok`, not just speed. In the sweep above
  fp16 stayed within 1.6e-3 of fp32 and bf16 within 6.1e-3. The error is relative to the largest
  output, so few small outputs look worse: in another fp16 run, the transformer's two logits at
  batch 1 reached 1.1e-2, over the 1e-2 fp16 tolerance. Judge drift with your application's own
  metric as well. On CPUs, fp16 halves the weights, but over the sweep every backend measured was
  slower in it than in fp32, and the per-call peak was not lower.
- **Noisy machines.** Background load, thermal throttling and power-saving modes inflate times and
  their spread. Check `round_std_ms` and the warnings in `summary.md`; compare versions with
  `benchmarks/compare.py --ab`, which interleaves them.
- **Threads.** ONNX Runtime, PyTorch and the BLAS behind NumPy each pick their own thread counts;
  pass `--threads N` when a fair per-core comparison matters.
- **Small models.** The bundled models are deliberately small so the sweep runs in minutes on a
  laptop; per-call overheads weigh more than they would in ResNet-50 or BERT-base. Benchmark your own
  models with `--model package.module:factory`.
