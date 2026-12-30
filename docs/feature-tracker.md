# Feature tracker

What Axyvora ML implements, measured against the capabilities of a full machine-learning platform
such as TensorFlow. Each row points at the module that implements the feature and the tests that
check it. **Done** means implemented and tested on this repository's CI. **Partial** means
implemented, with the gap named. **Pending** means not implemented yet.

Last updated: 2026-12-28. Measured results for the features added in this round are at the end,
from `benchmarks/features.py`.

| Status | Count |
|---|---|
| Done | 100 |
| Partial | 10 |
| Pending | 1 |

## 1. Core execution

| Feature | Status | Where | Notes |
|---|---|---|---|
| Eager execution | Done | `axyvora` (`Tensor`, `ops`) | define-by-run, the default |
| Static graph execution | Done | `ax.export` → `InferenceSession`, `ax.compile` | whole-program graphs with a dynamic batch dimension |
| Function compilation with decorators | Done | `@ax.jit`, `ax.compile(fn)` | `jit` traces per input signature with guards; `compile` optimises the graph |
| Automatic differentiation | Done | `autograd`, `func` (`grad`, `vjp`, `jvp`, `jacrev`, `hessian`, `vmap`) | any order; `gradcheck` |
| Gradient tapes | Done | `ax.GradientTape` (`autograd/tape.py`), `tests/test_tape.py` | TensorFlow-style tape over the autograd engine: `watch`, persistent tapes, nested sources, `jacobian`, `stop_recording` |
| Dynamic computational graphs | Done | autograd | the graph is rebuilt on every call; Python control flow works |
| Sparse tensors | Done | `ax.sparse` | COO and CSR, differentiable sparse-dense products |
| Ragged tensors | Done | `ax.ragged`, `tests/test_ragged.py` | values + row splits; differentiable row reductions (gradient-checked), padding/masks, `map_values`, ragged batching |
| JIT compilation | Done | `ax.jit`, `ax.compile`, `compiler` (CUDA/Triton code generation) | |

## 2. Graph optimisation

| Feature | Status | Where | Notes |
|---|---|---|---|
| Automatic operator fusion | Done | `compiler.passes`: `fuse_elementwise`, `fuse_normalization`, `fuse_attention`, `fold_affine_into_linear` | |
| Kernel fusion | Done | `compiler` (fused element-wise kernels; generated CUDA/Triton kernels on GPUs) | GPU code generation is not exercised on the CPU-only test machine |
| Constant folding | Done | `deploy._fold_constants` (every export, `compile`) | |
| Dead-code elimination | Done | `deploy` optimiser, `compiler.passes` | |
| Common-subexpression elimination | Done | `compiler.passes.eliminate_common_subexpressions` | |
| Execution scheduling | Done | `compiler.schedule.schedule_for_memory`, `tests/test_schedule.py` | memory-aware topological order |
| Memory optimisation | Done | `compiler.schedule.plan_memory`; `CodegenExecutor` frees dead values; `accel` memory limits | static liveness plan with peak-bytes report |
| Graph profiling | Done | `CompiledModel` profiling, `utils.Profiler`, `compiler.schedule.plan_memory` | per-node time and memory |

## 3. Neural-network development

| Feature | Status | Where | Notes |
|---|---|---|---|
| Sequential API | Done | `nn.Sequential` | |
| Functional API | Done | `nn.Input`, `nn.Model`, `tests/test_functional_model.py` | Keras-style graphs of layers: several inputs and outputs, shared layers, nested models |
| Model subclassing | Done | `nn.Module` | |
| CNN, RNN, LSTM, GRU layers | Done | `nn` (`Conv1d/2d`, `ConvTranspose`, pooling, `RNN`, `LSTM`, `GRU` and cells) | |
| Transformer and attention layers | Done | `nn.Transformer*`, `MultiheadAttention`, fused attention op | |
| Embedding layers | Done | `nn.Embedding`, `recommender` sparse embeddings | |
| Advanced normalisation | Done | `LayerNorm`, `RMSNorm`, `GroupNorm`, `InstanceNorm2d`, `BatchNorm`, `nn.utils.weight_norm`, `nn.utils.spectral_norm` | |
| Custom loss functions | Done | any differentiable function; 20+ built-in losses | |
| AdamW, RMSprop, SGD | Done | `optim` (and Adam, NAdam, RAdam, Lion, LBFGS, ...) | |
| Learning-rate scheduling | Done | `optim.lr_scheduler` | |
| Custom training loops | Done | autograd + optimizers; `Trainer` for the standard loop | |

## 4. Data processing

| Feature | Status | Where | Notes |
|---|---|---|---|
| Scalable dataset API | Done | `data.Dataset`, `data.Pipeline`, `tests/test_pipeline.py` | `Pipeline`: `map`, `filter`, `shuffle`, `batch`, `padded_batch`, `ragged_batch`, `prefetch`, `cache`, `repeat`, `take`, `interleave` |
| Parallel data loading | Done | `DataLoader(num_workers=, worker_type="thread"/"process")`, `Pipeline.map(num_parallel_calls=)` | |
| Batching and prefetching | Done | `DataLoader(prefetch_factor=)`, `Pipeline.batch/prefetch` | |
| Dataset caching | Done | `Pipeline.cache()` (memory or files) | |
| Streaming datasets | Done | `data.StreamingDataset`, `ShardedDataset`, `Pipeline.from_generator` | |
| Image augmentation | Done | `data.transforms` (crops, flips, colour jitter, erasing, noise); `nn.preprocessing` random layers | |
| Text vectorisation | Done | `nn.preprocessing.TextVectorization` | int, multi-hot, count and TF-IDF outputs, n-grams |
| Tokenisation | Done | `data.CharTokenizer`, `WordTokenizer`, `BPETokenizer`; `llm` Hugging Face tokenizers | |
| Preprocessing layers | Done | `nn.preprocessing`, `tests/test_preprocessing.py` | `Normalization`, `Rescaling`, `Discretization`, `CategoryEncoding`, `Hashing`, `StringLookup`, `IntegerLookup`, `TextVectorization`, random image layers |

## 5. Hardware acceleration

| Feature | Status | Where | Notes |
|---|---|---|---|
| Automatic CPU/GPU detection | Done | `hardware.inventory`, `hardware.choose_device`, `gpu.is_available` | |
| CUDA acceleration | Partial | `gpu`, `backend` (CuPy), `compiler` CUDA/Triton code generation | implemented, but not exercised by CI (no NVIDIA GPU) |
| AMD GPU backend | Partial | `gpu.platform()` detects ROCm builds of CuPy | runs through CuPy's HIP build; never run on AMD hardware here |
| Mixed-precision execution | Done | `amp` (autocast, loss scaling, `MixedPrecisionOptimizer`) | |
| FP16, BF16, INT8 | Partial | fp16 everywhere; int8 in `quantization` and `firmware`; bf16 in `accel` torch backends and `dtypes.round_to_bfloat16` | NumPy has no bfloat16 arithmetic |
| SIMD optimisation | Partial | delegated to NumPy's SIMD kernels and the BLAS | no hand-written SIMD |
| Hardware-specific kernel dispatch | Partial | `backend` (array module per device), float16 GEMMs on the float32 BLAS, `compiler.autotune`, `accel` backends | no per-CPU-feature kernel registry |
| Memory pooling | Done | `memory.CachingAllocator` | |
| Optional CPU accelerators | Done | `numeric` (`numexpr_backend`, `bottleneck_backend`, `scipy_backend`, `numba_backend`, `cython_backend`, `pythran_backend`), `tests/test_numeric_backends.py` | NumExpr, Bottleneck, SciPy's FFT, Numba (JIT, threads), Cython, Pythran (AOT), all optional and detected at run time. Automatic selection uses thresholds measured in `benchmarks/numeric.py` and falls back to NumPy with a `NumericFallbackWarning`; the compiling backends run only when asked for |
| Unified array backends | Done | `numeric` (`backend_of`, `to_backend`, `use_backend`, `set_backend`, `last_dispatch`), `tests/test_numeric.py` | one API over NumPy, CuPy, JAX and Dask arrays and the CPU accelerators. The array's library picks the backend; mixing libraries raises instead of converting; conversions share memory where the libraries allow it and raise under `copy=False` where they would copy |
| CuPy GPU arrays | Partial | `numeric.cupy_backend`, `tests/test_numeric_gpu.py` | conversions, operations, random numbers, memory pools, device detection, CPU fallback; never run on an NVIDIA GPU here (the tests skip without CuPy) |
| JAX interoperability | Done | `numeric.jax_backend`, `numeric.optimize`, `tests/test_numeric_jax.py` | `grad`, `jit`, `vmap`, `pmap`, sharding and gradient-based optimisers (Adam, L-BFGS) on JAX arrays; sharding and `pmap` tested over 4 simulated CPU devices |
| JAX on GPUs and TPUs | Partial | `numeric.jax_backend` (`devices`, `shard`) | device selection and sharding are written for any JAX device; no GPU or TPU was available to run them |

## 6. Distributed computing

| Feature | Status | Where | Notes |
|---|---|---|---|
| Multi-GPU execution | Partial | `distributed` process groups + `gpu` | one process per device; no NCCL |
| Multi-node training | Done | `distributed.init_process_group(master_addr=, master_port=)` | TCP process group |
| Data parallelism | Done | `distributed.DistributedDataParallel`, `DistributedSampler` | |
| Model parallelism | Done | tensor parallelism (`distributed.tensor_parallel`) and pipeline parallelism (`distributed.pipeline_parallel`) | |
| Pipeline parallelism | Done | `distributed.pipeline_parallel`, `tests/test_pipeline_parallel.py` | GPipe and 1F1B schedules, balanced splits, gradients equal to one process; one pipeline per group |
| Gradient synchronisation | Done | `all_reduce` in `DistributedDataParallel` | |
| Distributed checkpointing | Done | `distributed.save_sharded` / `load_sharded`, `tests/test_distributed_checkpoint.py` | per-rank shards + manifest, atomic, resharding on load |
| Fault-tolerant training | Done | `distributed.launch(max_restarts=)`, `train.TrainingCheckpoint` (exact resume) | |
| Out-of-core arrays | Done | `numeric.dask_backend`, `tests/test_numeric_dask.py` | lazy, chunked Dask arrays; memory-mapped files are read chunk by chunk, never copied whole into RAM; local clusters |
| Multi-machine Dask clusters | Partial | `numeric.dask_backend` with any `distributed.Client` | uses only Dask's client API; tested with local clusters, never across machines |
| Labelled arrays | Done | `numeric.labeled` (xarray), `tests/test_numeric_dask.py` | Dask-backed Datasets and climate-style steps (anomalies, trends); refuses JAX arrays rather than convert them silently |

## 7. Visualisation and monitoring

| Feature | Status | Where | Notes |
|---|---|---|---|
| TensorBoard-like dashboard | Done | `tracking.dashboard` (`axyvora dashboard`), TensorBoard event files | live scalars and histograms in the browser, no dependencies |
| Real-time training metrics | Done | `TrackingCallback`, `TensorBoardCallback`, the dashboard | |
| Computational graph visualisation | Done | `viewer` (`axyvora view`) | `.axm` and `.onnx` |
| Model architecture visualisation | Done | `utils.summary`, `viewer` | |
| Weight and gradient histograms | Done | `SummaryWriter.add_histogram`, dashboard | |
| GPU utilisation monitoring | Partial | `gpu.utilization()` (NVML), dashboard tiles, `energy` (NVML power), `gpu.memory_*` | implemented through NVML; never run on an NVIDIA GPU here |
| Memory profiling | Done | `accel.measure_peak`, `gpu.memory_summary`, `compiler.schedule.plan_memory` | |
| Experiment tracking | Done | `tracking.Tracker`, `ModelRegistry` | |
| Training performance analysis | Done | `utils.Profiler`, `accel` benchmarks, `hardware.measure` | |
| Parameter statistics and weight inspection | Done | `audit.stats`, `audit.to_html` (`axyvora audit`), `tests/test_audit.py` | exact float64 statistics of every tensor, streamed in chunks; per-module totals; findings (NaN/Inf, dead units, all-zero matrices, extreme values, int8 error, tied weights); a self-contained HTML explorer; `--fail-on critical` as a release gate |
| Model diffs | Done | `audit.diff` (`axyvora audit --diff`), `tests/test_audit.py` | per-tensor relative and largest change, share of values changed, added, removed and reshaped tensors |

## 8. Production and deployment

| Feature | Status | Where | Notes |
|---|---|---|---|
| Production inference server | Done | `serving.ModelServer`, `axyvora serve` | CORS for browser clients is opt-in (`cors_origins`) |
| HTTP and gRPC APIs | Done | `serving` (`GrpcServer`, `GrpcClient`) | gRPC needs `grpcio` |
| Dynamic batching | Done | `serving` micro-batching | |
| Model versioning | Done | `ModelServer.add_version`, traffic splits | |
| Model hot reloading | Done | `ModelServer.reload`, `ModelRepository.poll` | |
| Model quantisation | Done | `quantization` (int8 weights and activations) | |
| Lightweight edge runtime | Done | `axyvora-runtime` wheel, `firmware` (C99 for microcontrollers) | |
| Browser and Node.js inference | Done | `deploy.to_javascript` (`_javascript.py`), `tests/test_javascript.py` | dependency-free module with a small interpreter: MLPs, CNNs (1-D, 2-D and transposed convolutions, pooling, BatchNorm), residual and other branching graphs, norms, attention and Transformer encoders, embeddings, LSTM / GRU, every `nn` activation; checked in Node against the model; ops that would mix the samples of a batch are refused; plain JavaScript without SIMD, 2-6x slower than NumPy (faster: ONNX + onnxruntime-web, not bundled) |
| Model checkpointing | Done | `ax.save`/`load`, `ModelCheckpoint`, `TrainingCheckpoint`, safetensors | |
| ONNX import and export | Done | `onnx` (no `onnx` package needed) | |
| Model serialisation | Done | `serialization`, `.axm` | |
| Model registry | Done | `tracking.ModelRegistry` | |
| Reproducible model files | Done | `SOURCE_DATE_EPOCH` in `.axm` export and `.axfw` bundles (`serialization.source_date_epoch`), `tests/test_jit_export.py`, `tests/test_firmware.py` | the same weights give byte-identical files; the six use cases reproduced every artifact's SHA-256 run to run (macOS, quick mode) |
| Verified and offline installation | Done | `supplychain` (`install.sh`, `install.ps1`, `axyvora bundle`, `axyvora sbom`), `tests/test_supplychain.py` | SHA-256 and attestation checks, wheel-only installs, hash-pinned offline bundles for any platform, CycloneDX 1.5 SBOMs (schema-checked); `install.ps1` runs only in CI, under Windows PowerShell 5.1 and PowerShell 7 |
| Model cards | Done | `usecases.Report.model_card` (`--card`), `tests/test_usecases.py` | intended use, out-of-scope uses, data, every gate with its evidence, limitations, artifacts with SHA-256, versions and seeds |
| Fast start-up | Done | `import axyvora` loads only NumPy; optional libraries load on first use (`tests/test_facets.py`); `benchmarks/workloads.py` (`startup/import`) | `import axyvora` 109 ms and `import axyvora.numeric` 123 ms with the default install (Apple M2, Low Power Mode) |
| Upgrades that keep models and code working | Done | `tests/test_compat_models.py`, `tests/test_api_compat.py`; `tools/make_compat_fixtures.py`, `tools/api_snapshot.py` | models exported by 0.2.0 and 0.3.0 give those releases' outputs; the 1,084 public names of 0.3.0 keep compatible signatures |
| Linux, macOS and Windows, on x86-64 and ARM | Done | `ci.yml` (test suite and installers on each), `docs/compatibility.md` | checked by hand too: Linux on ARM in Docker, Rocky Linux 9, macOS with Python 3.9 to 3.15 and x86-64 under Rosetta; Windows only in CI |

## 9. Developer ecosystem

| Feature | Status | Where | Notes |
|---|---|---|---|
| Python API | Done | PyTorch-style modules, JAX-style transforms, TensorFlow-style tape and functional models | |
| C++ integration | Done | `library.cpp_op`, `tests/test_cpp_op.py`; `deploy.to_cpp` (`_cpp.py`, `tests/test_cpp_export.py`); `firmware` (C99) | C++ kernels become operators with gradients (system compiler, cached); `deploy.to_cpp` runs models from C++: it writes a self-contained C++17 header with `predict` and `Session` that covers what the JavaScript export covers. Both run on CI, as does the extending guide's `cpp_op` example, with GCC 13.3 (Ubuntu 24.04), GCC 15.2 (the latest Ubuntu), Apple clang 21 (macOS) and MinGW-w64 GCC 15.2 (Windows); the AddressSanitizer and UBSan build runs on Linux and macOS, not on Windows |
| JavaScript bindings | Done | `deploy.to_javascript` (inference in the page), `serving.javascript_client` and `axyvora js-client` (`serving/_js_client.py`, `tests/test_js_client.py`) | a dependency-free client for the HTTP API: JSON, KServe v2 binary tensors for every datatype, admin calls, timeouts, cancellation, typed errors. The server's opt-in CORS lets pages on other origins call it. Tested in Node against a live server, not in a browser |
| Custom operator development | Done | `library.custom_op`, `opcheck`, ONNX domains | |
| Plugin-based backend architecture | Done | `backend` array modules, `plugins` entry points, `accel.register_backend` | |
| Model conversion tools | Done | ONNX import/export, Hugging Face checkpoints, safetensors, PyTorch state dicts | |
| Decompiling exported models | Done | `audit.decompile`, `audit.compile_model` (`axyvora decompile`, `axyvora compile`), `tests/test_audit.py` | an `.axm` or `.onnx` file becomes an `nn.Module` (`model.py`, one operation per line with its shape) checked to compute exactly what the file computes, dynamic sizes included; trainable, and compiles back with the same parameter names |
| CLI tools | Done | `axyvora` (`serve`, `js-client`, `convert`, `inspect`, `view`, `predict`, `benchmark`, `dashboard`, `accel`, `firmware`, `hft`, `suite`, `init`, `audit`, `decompile`, `compile`, `installers`, `bundle`, `sbom`) | |
| API documentation | Done | `API_REFERENCE.md`, the guides in `docs/` | |
| Profiling utilities | Done | `utils.Profiler`, `utils.Timer`, `accel` | |
| Symbolic mathematics | Done | `numeric.symbolic` (SymPy), `tests/test_numeric_symbolic.py` | expressions for `numeric.evaluate`, functions for NumPy, NumExpr, JAX, CuPy and Dask, and symbolic gradients that cross-check autodiff |

## 10. Quantum machine learning

Not part of TensorFlow itself (TensorFlow Quantum is a separate package).

| Feature | Status | Where | Notes |
|---|---|---|---|
| Differentiable circuits | Done | `ax.quantum` (`Circuit`, `Param`), `tests/test_quantum.py` | exact CPU simulation, adjoint gradients, any-order derivatives, shots; checked against brute-force matrices, Qiskit and PennyLane |
| Hybrid layers | Done | `quantum.layers` | `VariationalLayer`, `QuantumLayer`; `.axm`, ONNX (12 qubits), serving |
| Quantum algorithms | Done | `quantum.algorithms`, `quantum.library` | VQE, QAOA, quantum natural gradient, kernel classifier, QFT, Grover |
| Time evolution and analysis | Done | `quantum.library.trotter`, `quantum.analysis`, `gradient_variance`, `tests/test_quantum_analysis.py` | first and second order, differentiable in time; entropy, fidelity, purity, classical shadows, barren plateaus; checked against dense matrices |
| Noise and OpenQASM | Done | `quantum.noise`, `quantum.qasm` | density-matrix channels, zero-noise extrapolation, OpenQASM 2/3 export and 2 import; no hardware tested |

## 11. Classical machine learning

| Feature | Status | Where | Notes |
|---|---|---|---|
| Histogram gradient boosting | Done | `ml.boosting`, `tests/test_ml_advanced.py` | missing values, weights, quantiles, early stopping; the trees of scikit-learn on equal bins; 100 trees on 40,000 x 20 in 4.0 s (scikit-learn: 1.3 s); no categorical splits |
| Conformal prediction and calibration | Done | `ml.uncertainty`, `metrics.calibration_error` | coverage tested over repeated draws |
| Gaussian processes, mixtures, isolation forests | Done | `ml.uncertainty`, `ml.density` | checked against scikit-learn |
| Imputation and mixed tables | Done | `ml.preprocessing` (`SimpleImputer`, `ColumnTransformer`) | positions, or names of a data frame |

## Pending

| Feature | Why it is not done |
|---|---|
| NCCL collectives for multi-GPU | needs NVIDIA hardware to build and test |

## Measured results for this round

From `python benchmarks/features.py` on the development machine: an 8-core arm64 Mac running in
Low Power Mode, so absolute times are inflated and the ratios are what matter. Rerun the script to
get numbers for your machine.

| Feature | Baseline | Result |
|---|---|---|
| `GradientTape` + `apply_gradients` training step | `backward()` + `step()`: 0.80 ms | 0.87 ms (1.09x) |
| `tape.batch_jacobian` (32x4 wrt 32x8) | full `func.jacrev`: 5.0 ms | 0.23 ms |
| Ragged mean of embeddings, skewed lengths (4% fill) | padding + mask: 91 ms | 3.9 ms (23.5x faster) |
| Same, uniform lengths 32-64 (76% fill) | padding + mask: 11.5 ms | 9.1 ms (1.27x faster) |
| `Pipeline.from_tensor_slices().batch(128)`, 20k rows | `DataLoader`: 3.3 ms per epoch | 0.54 ms |
| `Pipeline.map`, 8 threads, 2 ms of I/O per item | serial: 340 items/s | 2,700 items/s (8.0x) |
| `Pipeline.map`, 4 threads, CPU-bound SVD | serial | 1.2x (the GIL and BLAS threads limit it) |
| `TextVectorization` | | adapt 107k docs/s, vectorize 70k docs/s |
| `compile(schedule="memory")`, 6-branch model | 14.0 MiB peak (tracemalloc) | 5.3 MiB, same results, 0.93x the time |
| `save_sharded` / `load_sharded`, 48 MB, 1 rank | `ax.save` 0.5-0.96 GB/s (varies between runs), `ax.load` 3.2 GB/s | 1.0 GB/s, 6.2 GB/s |
| `to_javascript` MLP in Node, batch 1 / 64 | NumPy session: 26 us / 92 us | 80-82 us / 3.7 ms (slower: no BLAS) |
| `to_javascript` MNIST-size CNN in Node, batch 1 / 32 | NumPy session: 195-197 us / 1.95 ms | 381-385 us / 12.1-12.3 ms |
| `javascript_client` from Node to a local server, MLP 784-256-10, batch 1 / 64 | JSON `predict()`: 1.02 ms / 29.0-29.2 ms (Python client: 1.36 ms / 49.3-49.6 ms) | binary `infer()`: 0.52-0.57 ms / 0.85-0.87 ms |
| `to_cpp` header (clang -O2), 64-256-256-10 MLP, batch 1 / 64 | NumPy session: 25.6 us / 92 us; JS export 81 us / 3.6 ms | 11.7-12.1 us / 274-277 us (slower than BLAS at batch 64) |
| `to_cpp` header, MNIST-size CNN, batch 1 / 32 | NumPy session: 195-227 us / 1.94-2.02 ms | 68-96 us / 2.08-2.12 ms |
| `cpp_op` swish, 1M float32 | NumPy expression 3.35 ms; built-in `silu` 2.6 ms | 2.96 ms; first build 1.4 s, cached load 1 ms |
| Functional `nn.Model` forward | `nn.Sequential`: 28.5 us | 31.3 us (1.10x) |
| `Module.__call__` symbolic-call hook | `nn.Linear(4, 4)` call: 5.6 us | +0.03 to 0.17 us per call across runs, when nothing is being built |
| Dashboard metrics API, 200k logged values | | first load 1.2 s, then 0.6 ms per poll |
| `numeric` dispatch, `nanmean` of 16 values | `np.nanmean`: 10.4-10.5 us | `backend="numpy"`: 14.0-14.2 us (+3.6-3.7 us per call); automatic (Bottleneck): 4.4 us |
| Dropout forward + backward, 16x4x32x32, p = 0.1 | mask from float64 uniforms + two multiplies: 0.69 ms | one pre-scaled 16-bit mask op: 0.26 ms (2.65x) |
| 12-layer d=64 Transformer encoder training step, batch 16x32, dropout 0.1 | previous dropout: 55.3-55.6 ms | 41.4-41.6 ms (1.34x); one run during a slow spell measured 1.16x (69.1 to 59.5 ms) |
| Same training step as `ax.jit(ax.func.value_and_grad(loss))` | eager autograd: 41.1-41.4 ms | 33.9-34.0 ms (1.21-1.22x); the first call traces the graph in 123-132 ms |
| `numeric.evaluate`, 2^20 values | NumPy expression: 17.5 ms | NumExpr, chosen automatically: 3.1-3.4 ms (5.2-5.7x) |
| `numeric.move_mean`, window 20, 4 x 2^16 values | exact NumPy reference: 17.5-17.7 ms | Bottleneck, chosen automatically: 0.41 ms (43x) |
| `numeric.fft`, 1024 x 1024 | `np.fft.fft`: 6.0-6.1 ms | SciPy, chosen automatically: 0.93 ms (6.5x) |
| `numeric.nanstd`, 2^22 values | automatic choice (NumPy): 13.7-13.9 ms | `backend="numba"`: 5.0-5.1 ms (2.7-2.8x); opt-in because it compiles |
| Pipeline parallelism, 4 processes, 8 x `Linear(1024)` MLP | one process: 32.1 MiB of parameters, 49.1 MiB peak | 8.0 MiB of parameters and 22.8 MiB peak per rank (1F1B; 27.9 MiB with GPipe), but 0.48-1.04x the speed: slower or equal on one CPU |
| `audit.stats`, 16.8M parameters (16 x 1024x1024 float32) | NumPy float64 mean, std, min, max and zeros per tensor: 49-50 ms, 8 MiB peak | 399 ms, 34 MiB peak (8x the time: it also finds problems, builds histograms, measures int8 error and hashes each tensor); mean and std equal NumPy's float64 to 6e-16 |
| `audit.diff`, the same 16.8M parameters | NumPy relative change per tensor: 5 ms | 57-71 ms (also the largest change, the share of values changed, and added, removed or reshaped tensors) |
| `audit.decompile` and `compile_model`, 2-layer Transformer encoder (74 operations) | | 31-34 ms and 13-15 ms; the decompiled and recompiled models give exactly the original outputs |

Four results changed the code during this round:

* `Pipeline` batching first measured 9.5x slower than `DataLoader`. `batch()` now slices whole
  batches from `from_tensor_slices`.
* The JavaScript dense kernel was register-blocked: batch 1 went from 139 to 77 us, and batch 64
  from 9.1 to 3.8 ms. The later general interpreter (CNNs, attention, ...) costs about 5% at batch 1
  on that MLP (81 us) and is about 5% faster at batch 64, measured side by side; passing each
  convolution group its own weight views instead of an offset made batch 64 about 7% faster.
* `nn.Model` got a fast path for single-input layer calls: its overhead over `Sequential` went from
  1.27x to 1.10x.
* `audit.stats` first measured 1,054 ms on 16.8M parameters, three quarters of it in `np.histogram`
  sorting the values because the bins were given as edges; given as a count and a range, NumPy bins
  by arithmetic with identical counts, and `stats` takes 399 ms.

### Round of 2026-12-18: start-up, pooling, platforms

From `python benchmarks/compare.py --ab origin/main` (interleaved rounds against the previous code,
the default install, the same Apple M2 in Low Power Mode) and, for pooling, the same kind of
interleaved script; every round agreed on the direction.

| Feature | Baseline | Result |
|---|---|---|
| `import axyvora`, fresh interpreter (`startup/import`) | 303 ms | 109 ms (2.8x) |
| `import axyvora.numeric`, fresh interpreter | 460 ms | 123 ms (3.7x) |
| Max pooling 2x2, forward + backward, 32x32x28x28 / 32x64x14x14 after ReLU | 3.84 / 2.38 ms | 3.15 / 1.89 ms (1.22x / 1.26x), bitwise the same gradients |

Three results changed the code: `scipy.special` was 194 ms of the 279 ms `import axyvora` cost
(imported for one float64 function); `numeric/_kernels.py` imported Numba for every user of
`axyvora.numeric`; and the max-pooling backward computed the pooling again. Three ideas were measured
and dropped: a NumExpr GELU (4.2 to 6.4 ms against 3.56 ms for the NumPy kernel, and it returned
float64), an arg-max pooling backward (3 times slower), and other ReLU-backward formulations (faster at
one shape, slower at the other).

Measurements also changed `axyvora.numeric` while it was built ([numeric-benchmarks.md](numeric-benchmarks.md)
has the final numbers):

* NumExpr was first chosen from 2^16 elements; it measured 2.4x NumPy at 2^14, so the threshold
  moved down to 2^14. SciPy's FFT was first kept for batches of 2^18 elements, on the assumption that
  one transform cannot gain; one 2^12-point transform measured 1.5x, so single transforms now go to
  SciPy from 2^12 points and batches from 2^14 elements.
* Bottleneck keeps float32 sums in float32: a 20-value moving mean was off by 8e-5. Float32 running
  sums now run in float64 blocks (8 % to 29 % slower), and float32 `nan*` sums go to NumPy.
* NumExpr and Numba compared float32 arrays with float64 constants, which NumPy does not do; Python
  numbers next to float32 data are now float32 constants, and the tests require NumPy's exact
  results for those expressions.
* JAX copied unaligned NumPy arrays on import even under `copy=False`; that now raises.
* `dask.array.from_array` copied every input and read memory-mapped files whole; inputs are now
  read chunk by chunk.
* Thread workers in a local Dask cluster paused on a memory limit meant for one worker; the limit is
  now off for thread workers unless given.

Quantum circuits (2026-12-28, `benchmarks/features.py --only quantum`, against PennyLane 0.45.1 in alternation):
value and gradient of a two-layer strongly entangling circuit take 0.36 ms at 4 qubits, 1.5 ms at 12 and 227 ms at 20
(`lightning.qubit`: 3.4, 10.3 and 1,178 ms), and 2.9 ms at 8 qubits with a batch of 32 (52 ms on `default.qubit`, the
faster of the two there).
