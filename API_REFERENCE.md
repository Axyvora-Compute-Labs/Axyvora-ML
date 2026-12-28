# API reference

Generated from the code by `python tools/gen_api_reference.py` — every public name (each module's
`__all__`) with its signature and the first line of its docstring. Use `help(obj)` for full docs and the
[guides](docs/index.md) for explanations and examples.

## Modules

* [`axyvora`](#axyvora) — Top level: tensors, creation and math ops, transforms, I/O
* [`axyvora.nn`](#axyvorann) — Layers, containers and losses
* [`axyvora.nn.functional`](#axyvorannfunctional) — Functional versions of layers and losses
* [`axyvora.nn.init`](#axyvoranninit) — Parameter initialisation
* [`axyvora.nn.preprocessing`](#axyvorannpreprocessing) — Keras-style preprocessing layers: normalisation, lookups, text, images
* [`axyvora.nn.utils`](#axyvorannutils) — Gradient clipping, weight and spectral norm
* [`axyvora.autograd`](#axyvoraautograd) — Gradient computation and custom functions
* [`axyvora.func`](#axyvorafunc) — JAX-style function transforms
* [`axyvora.jit`](#axyvorajit) — Tracing compiler
* [`axyvora.sparse`](#axyvorasparse) — Sparse COO/CSR tensors and differentiable sparse-dense products
* [`axyvora.ragged`](#axyvoraragged) — Ragged tensors: variable-length rows without padding
* [`axyvora.library`](#axyvoralibrary) — Custom operator SDK: define, check, export and distribute ops
* [`axyvora.plugins`](#axyvoraplugins) — Entry-point plugins: custom ops, CLI commands and extensions
* [`axyvora.scaffold`](#axyvorascaffold) — Project templates behind `axyvora init`
* [`axyvora.optim`](#axyvoraoptim) — Optimizers
* [`axyvora.optim.lr_scheduler`](#axyvoraoptimlr_scheduler) — Learning-rate schedulers
* [`axyvora.optim.functional`](#axyvoraoptimfunctional) — Optax-style functional optimizers
* [`axyvora.optim.swa_utils`](#axyvoraoptimswa_utils) — Weight averaging: EMA, SWA, BatchNorm update
* [`axyvora.data`](#axyvoradata) — Datasets, loaders, tokenizers
* [`axyvora.train`](#axyvoratrain) — Trainer and callbacks
* [`axyvora.tune`](#axyvoratune) — Hyperparameter search: grid, random, TPE, evolution, ASHA, parallel trials
* [`axyvora.distill`](#axyvoradistill) — Knowledge distillation: logit and feature losses, Distiller
* [`axyvora.prune`](#axyvoraprune) — Pruning: magnitude, N:M, gradual, structured channel pruning
* [`axyvora.nas`](#axyvoranas) — Neural architecture search: constrained search, one-shot supernets
* [`axyvora.gnn`](#axyvoragnn) — Graph neural networks: GCN, GraphSAGE, GAT, pooling
* [`axyvora.timeseries`](#axyvoratimeseries) — Time-series forecasting: baselines, DLinear, N-BEATS, backtesting
* [`axyvora.online`](#axyvoraonline) — Online learning: drift detection, streaming learners, prequential evaluation
* [`axyvora.rl`](#axyvorarl) — Reinforcement learning: environments, replay buffer, DQN, PPO
* [`axyvora.federated`](#axyvorafederated) — Federated (FedAvg/FedProx, secure aggregation, DP) and split learning
* [`axyvora.multimodal`](#axyvoramultimodal) — Vision Transformer, text encoder, CLIP
* [`axyvora.quantum`](#axyvoraquantum) — Quantum machine learning: circuits, hybrid layers, VQE, QAOA, kernels, noise
* [`axyvora.quantum.library`](#axyvoraquantumlibrary) — Ready-made circuits and Hamiltonians
* [`axyvora.quantum.qasm`](#axyvoraquantumqasm) — OpenQASM export and import
* [`axyvora.synthetic`](#axyvorasynthetic) — Synthetic tabular data, SMOTE, fidelity / utility / privacy metrics
* [`axyvora.deploy`](#axyvoradeploy) — Export to .axm and the inference runtime
* [`axyvora.onnx`](#axyvoraonnx) — ONNX export and import
* [`axyvora.llm`](#axyvorallm) — LLM inference: models, KV-cache, generation, Hugging Face checkpoints
* [`axyvora.finetune`](#axyvorafinetune) — LoRA adapters, freezing, pretrained loading
* [`axyvora.amp`](#axyvoraamp) — Mixed-precision training
* [`axyvora.compiler`](#axyvoracompiler) — Graph compiler, fused kernels, profiling
* [`axyvora.gpu`](#axyvoragpu) — CUDA device and memory management
* [`axyvora.distributions`](#axyvoradistributions) — Probability distributions and KL divergence
* [`axyvora.ode`](#axyvoraode) — Differentiable ODE solvers
* [`axyvora.explain`](#axyvoraexplain) — Attributions and adversarial robustness
* [`axyvora.privacy`](#axyvoraprivacy) — Differentially private training and accounting
* [`axyvora.distributed`](#axyvoradistributed) — Multi-process data-parallel training
* [`axyvora.recommender`](#axyvorarecommender) — Sparse embeddings, feature columns, recommender models, ranking metrics
* [`axyvora.tracking`](#axyvoratracking) — Experiment tracking, TensorBoard, model registry, drift, reports
* [`axyvora.quantization`](#axyvoraquantization) — Post-training int8 weight quantization
* [`axyvora.serialization`](#axyvoraserialization) — Checkpoints and safetensors
* [`axyvora.serving`](#axyvoraserving) — HTTP model server and client
* [`axyvora.viewer`](#axyvoraviewer) — Interactive model graph viewer
* [`axyvora.llm.engine`](#axyvorallmengine) — LLM serving engine: paged KV cache, prefix caching, continuous batching
* [`axyvora.llm.speculative`](#axyvorallmspeculative) — Speculative decoding
* [`axyvora.distributed.tensor_parallel`](#axyvoradistributedtensor_parallel) — Tensor (model) parallelism
* [`axyvora.distributed.pipeline_parallel`](#axyvoradistributedpipeline_parallel) — Pipeline parallelism (GPipe, 1F1B)
* [`axyvora.compiler.autotune`](#axyvoracompilerautotune) — Compiler autotuning
* [`axyvora.memory`](#axyvoramemory) — Caching memory allocator
* [`axyvora.hardware`](#axyvorahardware) — Hardware inventory and measured scheduling decisions
* [`axyvora.vectordb`](#axyvoravectordb) — Vector database: flat, IVF and HNSW indexes
* [`axyvora.rag`](#axyvorarag) — Retrieval-augmented generation
* [`axyvora.watermark`](#axyvorawatermark) — Text and weight watermarks, lineage records
* [`axyvora.energy`](#axyvoraenergy) — Energy and carbon accounting
* [`axyvora.metrics`](#axyvorametrics) — Evaluation metrics
* [`axyvora.ml`](#axyvoraml) — Classical machine learning
* [`axyvora.random`](#axyvorarandom) — PRNG keys and sampling
* [`axyvora.tree`](#axyvoratree) — Pytrees
* [`axyvora.linalg`](#axyvoralinalg) — Linear algebra
* [`axyvora.utils`](#axyvorautils) — Profiling and model summaries
* [`axyvora.backend`](#axyvorabackend) — Devices and array backends
* [`axyvora.dtypes`](#axyvoradtypes) — Data types
* [`axyvora.firmware`](#axyvorafirmware) — C99 firmware for microcontrollers: int8, budgets, host verification, bundles
* [`axyvora.hft`](#axyvorahft) — High-frequency trading: order books, features, backtests, fast inference, risk
* [`axyvora.suite`](#axyvorasuite) — Suites: curated toolkits per team, doctor checks and environment files
* [`axyvora.accel`](#axyvoraaccel) — Compiler-accelerated execution: optimize() over every backend, graph-break reports, memory limits, benchmarks
* [`axyvora.numeric`](#axyvoranumeric) — Numerical backends behind one interface: NumPy, Numba, Cython, Pythran, NumExpr, Bottleneck, CuPy, JAX and Dask, with device detection, explicit conversion and automatic selection
* [`axyvora.usecases`](#axyvorausecases) — End-to-end use cases with quality gates: fraud detection, demand forecasting, predictive maintenance
* [`axyvora.supplychain`](#axyvorasupplychain) — Verified installs: installers, offline (air-gapped) bundles with hash-pinned locks, checksums and SBOMs
* [`axyvora.audit`](#axyvoraaudit) — Model audit: parameter statistics and health findings, version diffs, decompile .axm/.onnx to editable Python and compile it back, an HTML parameter explorer

## axyvora

Top level: tensors, creation and math ops, transforms, I/O.

| Name | Signature | Summary |
|---|---|---|
| `abs` | `abs(x: Any) -> Tensor` |  |
| `absolute` | `absolute(x: Any) -> Tensor` |  |
| `add` | `add(a: Any, b: Any) -> Tensor` |  |
| `all` | `all(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor` |  |
| `allclose` | `allclose(a: Any, b: Any, rtol: float = 1e-05, atol: float = 1e-08) -> bool` |  |
| `amax` | `amax(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor` | Maximum along ``axis`` (values only, NumPy/JAX semantics; see :func:`argmax`). |
| `amin` | `amin(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor` |  |
| `any` | `any(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor` |  |
| `arange` | `arange(start: Any, stop: Any = None, step: Any = 1, dtype: Any = None, device: Any = None) -> Tensor` |  |
| `arctan` | `arctan(x: Any) -> Tensor` |  |
| `argmax` | `argmax(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor` |  |
| `argmin` | `argmin(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor` |  |
| `argsort` | `argsort(x: Any, axis: int = -1, descending: bool = False, **kw: Any) -> Tensor` |  |
| `array_equal` | `array_equal(a: Any, b: Any) -> bool` |  |
| `as_tensor` | `as_tensor(data: Any, dtype: Any = None, device: Any = None) -> "Tensor"` | Convert ``data`` to a Tensor, sharing memory whenever possible. |
| `atan` | `atan(x: Any) -> Tensor` |  |
| `bernoulli_like` | `bernoulli_like(x: Tensor, p: float, key: Any = None) -> Tensor` | 0/1 mask shaped like ``x`` with ``P(1) = p``. |
| `binary_args` | `binary_args(a: Any, b: Any) -> tuple[Tensor, Tensor]` |  |
| `bmm` | `bmm(a: Any, b: Any) -> Tensor` |  |
| `bool_` | `bool_(/, *args, **kwargs)` | Boolean type (True or False), stored as a byte. |
| `broadcast_tensors` | `broadcast_tensors(*xs: Any) -> list[Tensor]` |  |
| `broadcast_to` | `broadcast_to(x: Any, shape: Sequence[int]) -> Tensor` |  |
| `cast` | `cast(x: Any, dtype: Any) -> Tensor` |  |
| `cat` | `cat(tensors: Sequence[Any], axis: int = 0, **kw: Any) -> Tensor` |  |
| `ceil` | `ceil(x: Any) -> Tensor` |  |
| `checkpoint` | `checkpoint(fn: Callable[..., Tensor], *args: Tensor) -> Tensor` | Gradient checkpointing: trade compute for memory. |
| `chunk` | `chunk(x: Any, chunks: int, axis: int = 0, **kw: Any) -> list[Tensor]` | PyTorch ``chunk``: split into ``chunks`` pieces of size ``ceil(n / chunks)``. |
| `clamp` | `clamp(x: Any, min: Any = None, max: Any = None) -> Tensor` |  |
| `clip` | `clip(x: Any, min: Any = None, max: Any = None) -> Tensor` |  |
| `complex128` | `complex128(/, *args, **kwargs)` | Complex number type composed of two double-precision floating-point numbers, compatible with Python :class:`complex`. |
| `complex64` | `complex64(/, *args, **kwargs)` | Complex number type composed of two single-precision floating-point numbers. |
| `concatenate` | `concatenate(tensors: Sequence[Any], axis: int = 0, **kw: Any) -> Tensor` |  |
| `copy` | `copy(x: Any) -> Tensor` |  |
| `cos` | `cos(x: Any) -> Tensor` |  |
| `cumsum` | `cumsum(x: Any, axis: Optional[int] = None, **kw: Any) -> Tensor` |  |
| `Device` | `Device(spec: "DeviceLike" = cpu) -> None` | A compute device, e.g. ``Device("cpu")`` or ``Device("cuda:0")``. |
| `device` | `device(spec: "DeviceLike" = cpu) -> None` | A compute device, e.g. ``Device("cpu")`` or ``Device("cuda:0")``. |
| `diag` | `diag(x: Any) -> Tensor` |  |
| `div` | `div(a: Any, b: Any) -> Tensor` |  |
| `divide` | `divide(a: Any, b: Any) -> Tensor` |  |
| `dot` | `dot(a: Any, b: Any) -> Tensor` |  |
| `double` | `double(/, *args, **kwargs)` | Double-precision floating-point number type, compatible with Python :class:`float` and C ``double``. |
| `einsum` | `einsum(subscripts: str, *operands: Any) -> Tensor` |  |
| `empty` | `empty(*shape: Any, dtype: Any = None, device: Any = None, requires_grad: bool = False) -> Tensor` |  |
| `empty_like` | `empty_like(x: Any, dtype: Any = None, requires_grad: bool = False) -> Tensor` |  |
| `enable_grad` | `enable_grad() -> None` | Enable gradient recording inside a ``no_grad`` region. |
| `encode_index` | `encode_index(index: Any) -> tuple[tuple, list[Tensor]]` | Split an indexing expression into a hashable spec and tensor operands. |
| `eq` | `eq(a: Any, b: Any) -> Tensor` |  |
| `equal` | `equal(a: Any, b: Any) -> Tensor` |  |
| `erf` | `erf(x: Any) -> Tensor` |  |
| `exp` | `exp(x: Any) -> Tensor` |  |
| `exp2` | `exp2(x: Any) -> Tensor` |  |
| `expand_dims` | `expand_dims(x: Any, axis: int) -> Tensor` |  |
| `expm1` | `expm1(x: Any) -> Tensor` |  |
| `export` | `export(model: Any, example_inputs: Any, path: Optional[str] = None, *, input_names: Optional[Sequence[str]] = Non...)` | Trace ``model`` (a Module or function) into a portable :class:`ExportedProgram`. |
| `ExportedProgram` | `ExportedProgram(graph: Graph, weights: dict[str, np.ndarray], const_names: dict[int, str], inputs: list[TensorSpec], outpu...)` | A self-contained, serialisable inference graph with its weights. |
| `eye` | `eye(n: int, m: Optional[int] = None, k: int = 0, dtype: Any = None, device: Any = None) -> Tensor` |  |
| `flatten` | `flatten(x: Any, start_dim: int = 0, end_dim: int = -1) -> Tensor` |  |
| `FLAVOR` | `FLAVOR` | constant: `'full'` |
| `flip` | `flip(x: Any, axis: Any = None, **kw: Any) -> Tensor` |  |
| `float16` | `float16(/, *args, **kwargs)` | Half-precision floating-point number type. |
| `float32` | `float32(/, *args, **kwargs)` | Single-precision floating-point number type, compatible with C ``float``. |
| `float64` | `float64(/, *args, **kwargs)` | Double-precision floating-point number type, compatible with Python :class:`float` and C ``double``. |
| `floor` | `floor(x: Any) -> Tensor` |  |
| `floor_divide` | `floor_divide(a: Any, b: Any) -> Tensor` |  |
| `from_numpy` | `from_numpy(arr: np.ndarray) -> Tensor` | Wrap a NumPy array without copying (dtype preserved). |
| `full` | `full(shape: Any, fill_value: Any, dtype: Any = None, device: Any = None, requires_grad: bool = False) -> Tensor` |  |
| `full_like` | `full_like(x: Any, fill_value: Any, dtype: Any = None) -> Tensor` |  |
| `functional_call` | `functional_call(module: Any, params: dict, args: Any = (), kwargs: Optional[dict] = None) -> Any` | Call ``module`` with its parameters/buffers temporarily replaced by ``params``. |
| `gather` | `gather(x: Any, axis: int, index: Any) -> Tensor` | PyTorch argument order for :func:`take_along_axis`. |
| `ge` | `ge(a: Any, b: Any) -> Tensor` |  |
| `get_default_dtype` | `get_default_dtype() -> np.dtype` | Return the default floating point dtype (``float32`` unless changed). |
| `getitem` | `getitem(x: Tensor, index: Any) -> Tensor` |  |
| `grad` | `grad(fun: Callable[..., Any], argnums: ArgNums = 0, has_aux: bool = False, create_graph: Optional[bool] = None)...)` | Return a function computing the gradient of scalar-valued ``fun``. |
| `GradientTape` | `GradientTape(persistent: bool = False, watch_accessed_variables: bool = True) -> None` | Record operations in a ``with`` block and differentiate them afterwards. |
| `greater` | `greater(a: Any, b: Any) -> Tensor` |  |
| `greater_equal` | `greater_equal(a: Any, b: Any) -> Tensor` |  |
| `gt` | `gt(a: Any, b: Any) -> Tensor` |  |
| `half` | `half(/, *args, **kwargs)` | Half-precision floating-point number type. |
| `hessian` | `hessian(fun: Callable[..., Any], argnums: ArgNums = 0) -> Callable[..., Any]` | Hessian of scalar ``fun``: shape ``in.shape + in.shape``. |
| `hstack` | `hstack(tensors: Sequence[Any]) -> Tensor` |  |
| `identity` | `identity(x: Any) -> Tensor` |  |
| `index_select` | `index_select(x: Any, axis: int, index: Any) -> Tensor` |  |
| `index_update` | `index_update(x: Tensor, index: Any, value: Any, mode: str = set) -> Tensor` |  |
| `inference_mode` | `inference_mode() -> None` | Disable gradient recording (context manager or decorator). |
| `InferenceSession` | `InferenceSession(source: Union[str, bytes, ExportedProgram], precompute: bool = True, optimize: bool = False, passes: Optio...)` | Run an exported model: ``InferenceSession("model.axm").run(x)``. |
| `inner` | `inner(a: Any, b: Any) -> Tensor` |  |
| `int16` | `int16(/, *args, **kwargs)` | Signed integer type, compatible with C ``short``. |
| `int32` | `int32(/, *args, **kwargs)` | Signed integer type, compatible with C ``int``. |
| `int64` | `int64(/, *args, **kwargs)` | Signed integer type, compatible with C ``long``. |
| `int8` | `int8(/, *args, **kwargs)` | Signed integer type, compatible with C ``char``. |
| `is_cuda_available` | `is_cuda_available() -> bool` | Return ``True`` if the experimental CuPy CUDA backend can be used. |
| `is_grad_enabled` | `is_grad_enabled() -> bool` | Return ``True`` if operations are currently recorded for autograd. |
| `isfinite` | `isfinite(x: Any) -> Tensor` |  |
| `isinf` | `isinf(x: Any) -> Tensor` |  |
| `isnan` | `isnan(x: Any) -> Tensor` |  |
| `jacfwd` | `jacfwd(fun: Callable[..., Any], argnums: ArgNums = 0) -> Callable[..., Any]` | Jacobian with the same layout as :func:`jacrev` (computed in reverse mode). |
| `jacobian` | `jacobian(fun: Callable[..., Any], argnums: ArgNums = 0) -> Callable[..., Any]` | Jacobian via reverse mode: result shape ``out.shape + in.shape``. |
| `jacrev` | `jacrev(fun: Callable[..., Any], argnums: ArgNums = 0) -> Callable[..., Any]` | Jacobian via reverse mode: result shape ``out.shape + in.shape``. |
| `jit` | `jit(fun: Optional[Callable[..., Any]] = None, *, static_argnums: Union[int, Sequence[int]] = (), max_cache_siz...)` | Compile ``fun`` by tracing it into a graph of primitive ops. |
| `jvp` | `jvp(fun: Callable[..., Any], primals: Sequence[Any], tangents: Sequence[Any]) -> tuple[Any, Any]` | Forward-mode Jacobian-vector product ``(f(x), J(x) @ v)``. |
| `le` | `le(a: Any, b: Any) -> Tensor` |  |
| `less` | `less(a: Any, b: Any) -> Tensor` |  |
| `less_equal` | `less_equal(a: Any, b: Any) -> Tensor` |  |
| `linear` | `linear(x: Any, weight: Tensor, bias: Optional[Tensor] = None) -> Tensor` | ``x @ weight.T + bias`` as one fused primitive. |
| `linspace` | `linspace(start: float, stop: float, num: int = 50, dtype: Any = None, device: Any = None) -> Tensor` |  |
| `load` | `load(path: str) -> Any` | Load an object saved with :func:`save` (never unpickles). |
| `load_model` | `load_model(path: Union[str, bytes], precompute: bool = True, optimize: bool = False, **onnx_options: Any) -> Inferenc...)` | Load a model file for inference. |
| `load_safetensors` | `load_safetensors(path: str, return_metadata: bool = False) -> Any` | Read a safetensors file into ``{name: Tensor}`` (bfloat16 is widened to float32). |
| `log` | `log(x: Any) -> Tensor` |  |
| `log10` | `log10(x: Any) -> Tensor` |  |
| `log1p` | `log1p(x: Any) -> Tensor` |  |
| `log2` | `log2(x: Any) -> Tensor` |  |
| `log_softmax` | `log_softmax(x: Any, axis: int = -1, **kw: Any) -> Tensor` |  |
| `logical_and` | `logical_and(a: Any, b: Any) -> Tensor` |  |
| `logical_not` | `logical_not(x: Any) -> Tensor` |  |
| `logical_or` | `logical_or(a: Any, b: Any) -> Tensor` |  |
| `logical_xor` | `logical_xor(a: Any, b: Any) -> Tensor` |  |
| `logsumexp` | `logsumexp(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor` |  |
| `long` | `long(/, *args, **kwargs)` | Signed integer type, compatible with C ``long``. |
| `lt` | `lt(a: Any, b: Any) -> Tensor` |  |
| `manual_seed` | `manual_seed(seed: int) -> None` | Seed the global generator used by ``ax.randn``, initialisers, dropout, ... |
| `masked_fill` | `masked_fill(x: Tensor, mask: Any, value: Any) -> Tensor` |  |
| `matmul` | `matmul(a: Any, b: Any) -> Tensor` |  |
| `max` | `max(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor` | Maximum along ``axis`` (values only, NumPy/JAX semantics; see :func:`argmax`). |
| `maximum` | `maximum(a: Any, b: Any) -> Tensor` |  |
| `mean` | `mean(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor` |  |
| `min` | `min(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor` |  |
| `minimum` | `minimum(a: Any, b: Any) -> Tensor` |  |
| `mm` | `mm(a: Any, b: Any) -> Tensor` |  |
| `mod` | `mod(a: Any, b: Any) -> Tensor` |  |
| `moveaxis` | `moveaxis(x: Any, source: Any, destination: Any) -> Tensor` |  |
| `mul` | `mul(a: Any, b: Any) -> Tensor` |  |
| `multiply` | `multiply(a: Any, b: Any) -> Tensor` |  |
| `nan_to_num` | `nan_to_num(x: Any, nan: float = 0.0, posinf: Optional[float] = None, neginf: Optional[float] = None) -> Tensor` |  |
| `ne` | `ne(a: Any, b: Any) -> Tensor` |  |
| `neg` | `neg(x: Any) -> Tensor` |  |
| `negative` | `negative(x: Any) -> Tensor` |  |
| `no_grad` | `no_grad() -> None` | Disable gradient recording (context manager or decorator). |
| `nonzero` | `nonzero(x: Any) -> tuple[Tensor, ...]` | Eager-only: indices of non-zero entries (data-dependent shape). |
| `norm` | `norm(x: Any, ord: Any = None, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor` | Vector p-norms / Frobenius norm (differentiable; the gradient of the norm of a zero vector is 0). |
| `norm_axis` | `norm_axis(axis: Any, ndim: int) -> Optional[tuple[int, ...]]` | Normalise ``axis`` (None, int or sequence) to ``None`` or a sorted tuple. |
| `norm_dim` | `norm_dim(axis: int, ndim: int) -> int` |  |
| `not_equal` | `not_equal(a: Any, b: Any) -> Tensor` |  |
| `one_hot` | `one_hot(indices: Any, num_classes: int, dtype: Any = None) -> Tensor` |  |
| `ones` | `ones(*shape: Any, dtype: Any = None, device: Any = None, requires_grad: bool = False) -> Tensor` |  |
| `ones_like` | `ones_like(x: Any, dtype: Any = None, requires_grad: bool = False) -> Tensor` |  |
| `outer` | `outer(a: Any, b: Any) -> Tensor` |  |
| `pad` | `pad(x: Any, pad_width: Any, value: float = 0.0) -> Tensor` | NumPy-style constant padding: ``pad_width`` is int, ``(b, a)`` or per-axis pairs. |
| `Parameter` | `Parameter(data: Any = None, requires_grad: bool = True, dtype: Any = None) -> None` | A tensor that is a learnable parameter of a :class:`axyvora.nn.Module`. |
| `permute` | `permute(x: Any, axes: Sequence[int]) -> Tensor` |  |
| `pick_axis` | `pick_axis(axis: Any, kwargs: dict, default: Any = None) -> Any` | Support both NumPy ``axis=`` and PyTorch ``dim=`` keywords. |
| `pick_keepdims` | `pick_keepdims(keepdims: bool, kwargs: dict) -> bool` |  |
| `pow` | `pow(a: Any, b: Any) -> Tensor` |  |
| `power` | `power(a: Any, b: Any) -> Tensor` |  |
| `prod` | `prod(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor` |  |
| `rand` | `rand(*shape: Any, dtype: Any = None, device: Any = None, key: Any = None, requires_grad: bool = False) -> Tensor` | Uniform samples in ``[0, 1)``. |
| `rand_like` | `rand_like(x: Tensor, key: Any = None) -> Tensor` |  |
| `randint` | `randint(low: int, high: Optional[int] = None, size: Any = (), dtype: Any = <class numpy.int64>, device: Any = None...)` |  |
| `randn` | `randn(*shape: Any, dtype: Any = None, device: Any = None, key: Any = None, requires_grad: bool = False) -> Tensor` | Standard normal samples. |
| `randn_like` | `randn_like(x: Tensor, key: Any = None) -> Tensor` |  |
| `randperm` | `randperm(n: int, key: Any = None, device: Any = None) -> Tensor` |  |
| `ravel` | `ravel(x: Any, start_dim: int = 0, end_dim: int = -1) -> Tensor` |  |
| `reciprocal` | `reciprocal(x: Any) -> Tensor` |  |
| `relu` | `relu(x: Any) -> Tensor` |  |
| `remainder` | `remainder(a: Any, b: Any) -> Tensor` |  |
| `repeat` | `repeat(x: Any, repeats: int, axis: Optional[int] = None) -> Tensor` | NumPy ``repeat`` (a.k.a. ``repeat_interleave``) with an integer count. |
| `repeat_interleave` | `repeat_interleave(x: Any, repeats: int, axis: Optional[int] = None) -> Tensor` | NumPy ``repeat`` (a.k.a. ``repeat_interleave``) with an integer count. |
| `reshape` | `reshape(x: Any, shape: Any) -> Tensor` |  |
| `round` | `round(x: Any, decimals: int = 0) -> Tensor` |  |
| `rsqrt` | `rsqrt(x: Any) -> Tensor` |  |
| `RUNTIME_EXCLUDED` | `RUNTIME_EXCLUDED` |  |
| `save` | `save(obj: Any, path: str) -> None` | Save a nested structure of tensors/arrays/numbers/strings to ``path``. |
| `save_safetensors` | `save_safetensors(tensors: dict[str, Any], path: str, metadata: Optional[dict[str, str]] = None, bf16: bool = False) -> None` | Write a ``{name: tensor}`` mapping in safetensors format. |
| `scalar_like` | `scalar_like(value: Any, ref: Tensor) -> Tensor` | Wrap a Python/NumPy scalar or array as a constant tensor next to ``ref``. |
| `scatter_add` | `scatter_add(x: Any, axis: int, index: Any, src: Any) -> Tensor` | ``out = x.copy(); out[..., index[i], ...] += src[i]`` along ``axis`` (PyTorch semantics). |
| `seed_everything` | `seed_everything(seed: int) -> None` | Seed Axyvora, NumPy's legacy global RNG and Python's ``random`` module. |
| `set_default_dtype` | `set_default_dtype(dtype: Any) -> None` | Set the default floating point dtype (must be a floating type). |
| `set_grad_enabled` | `set_grad_enabled(mode: bool) -> None` | Set gradient recording to ``mode`` (context manager or decorator). |
| `sigmoid` | `sigmoid(x: Any) -> Tensor` |  |
| `sign` | `sign(x: Any) -> Tensor` |  |
| `sin` | `sin(x: Any) -> Tensor` |  |
| `softmax` | `softmax(x: Any, axis: int = -1, **kw: Any) -> Tensor` |  |
| `sort` | `sort(x: Any, axis: int = -1, descending: bool = False, **kw: Any) -> Tensor` |  |
| `split` | `split(x: Any, indices_or_sections: Any, axis: int = 0, **kw: Any) -> list[Tensor]` | NumPy ``split``: an int (equal sections) or a list of split indices. |
| `sqrt` | `sqrt(x: Any) -> Tensor` |  |
| `square` | `square(x: Any) -> Tensor` |  |
| `squeeze` | `squeeze(x: Any, axis: Any = None, **kw: Any) -> Tensor` |  |
| `stack` | `stack(tensors: Sequence[Any], axis: int = 0, **kw: Any) -> Tensor` |  |
| `std` | `std(x: Any, axis: Any = None, keepdims: bool = False, ddof: int = 0, **kw: Any) -> Tensor` |  |
| `stop_gradient` | `stop_gradient(x: Any) -> Tensor` | Identity whose output is cut from the autograd graph (``jax.lax.stop_gradient``). |
| `sub` | `sub(a: Any, b: Any) -> Tensor` |  |
| `subtract` | `subtract(a: Any, b: Any) -> Tensor` |  |
| `sum` | `sum(x: Any, axis: Any = None, keepdims: bool = False, **kw: Any) -> Tensor` |  |
| `swapaxes` | `swapaxes(x: Any, a: int, b: int) -> Tensor` |  |
| `take` | `take(x: Any, indices: Any, axis: Optional[int] = None) -> Tensor` |  |
| `take_along_axis` | `take_along_axis(x: Any, indices: Any, axis: int) -> Tensor` |  |
| `tan` | `tan(x: Any) -> Tensor` |  |
| `tanh` | `tanh(x: Any) -> Tensor` |  |
| `Tensor` | `Tensor(data: Any, dtype: Any = None, requires_grad: bool = False, device: Any = None) -> None` | An n-dimensional array with automatic differentiation support. |
| `tensor` | `tensor(data: Any, dtype: Any = None, device: Any = None, requires_grad: bool = False) -> "Tensor"` | Create a new tensor (always copies ``data``). |
| `tensordot` | `tensordot(a: Any, b: Any, axes: Any = 2) -> Tensor` |  |
| `tile` | `tile(x: Any, reps: Any) -> Tensor` |  |
| `to_device` | `to_device(x: Tensor, device: Any) -> Tensor` |  |
| `to_tensor` | `to_tensor(value: Any) -> Tensor` |  |
| `topk` | `topk(x: Any, k: int, axis: int = -1, largest: bool = True, **kw: Any) -> tuple[Tensor, Tensor]` | Return ``(values, indices)`` of the ``k`` largest (or smallest) entries. |
| `trace` | `trace(x: Any) -> Tensor` |  |
| `transpose` | `transpose(x: Any, axes: Optional[Sequence[int]] = None) -> Tensor` | NumPy ``transpose``: reverse the axes, or permute them by ``axes``. |
| `tril` | `tril(x: Any, k: int = 0) -> Tensor` |  |
| `triu` | `triu(x: Any, k: int = 0) -> Tensor` |  |
| `true_divide` | `true_divide(a: Any, b: Any) -> Tensor` |  |
| `trunc` | `trunc(x: Any) -> Tensor` |  |
| `TYPE_CHECKING` | `TYPE_CHECKING` | constant: `False` |
| `uint8` | `uint8(/, *args, **kwargs)` | Unsigned integer type, compatible with C ``unsigned char``. |
| `unflatten` | `unflatten(x: Any, dim: int, sizes: Sequence[int]) -> Tensor` |  |
| `unsqueeze` | `unsqueeze(x: Any, axis: int) -> Tensor` |  |
| `value_and_grad` | `value_and_grad(fun: Callable[..., Any], argnums: ArgNums = 0, has_aux: bool = False, create_graph: Optional[bool] = None)...)` | Return ``f(*args) -> (value, grads)`` (or ``((value, aux), grads)`` with ``has_aux``). |
| `var` | `var(x: Any, axis: Any = None, keepdims: bool = False, ddof: int = 0, **kw: Any) -> Tensor` |  |
| `vjp` | `vjp(fun: Callable[..., Any], *primals: Any, has_aux: bool = False) -> tuple` | Return ``(out, vjp_fn)`` (plus ``aux``) where ``vjp_fn(cotangent)`` gives one gradient per primal. |
| `vmap` | `vmap(fun: Callable[..., Any], in_axes: Any = 0, out_axes: int = 0, method: str = auto) -> Callable[..., Any]` | Vectorising map: apply ``fun`` to slices along ``in_axes`` and stack the results. |
| `vstack` | `vstack(tensors: Sequence[Any]) -> Tensor` |  |
| `where` | `where(condition: Any, x: Any, y: Any) -> Tensor` |  |
| `zeros` | `zeros(*shape: Any, dtype: Any = None, device: Any = None, requires_grad: bool = False) -> Tensor` |  |
| `zeros_like` | `zeros_like(x: Any, dtype: Any = None, requires_grad: bool = False) -> Tensor` |  |

## axyvora.nn

Layers, containers and losses.

| Name | Signature | Summary |
|---|---|---|
| `AdaptiveAvgPool1d` | `AdaptiveAvgPool1d(output_size: Any) -> None` | Base class for all neural-network modules. |
| `AdaptiveAvgPool2d` | `AdaptiveAvgPool2d(output_size: Any) -> None` | Base class for all neural-network modules. |
| `Add` | `Add() -> None` | Sum of several inputs of the same shape: ``nn.Add()([a, b, c])`` or ``nn.Add()(a, b)``. |
| `AvgPool1d` | `AvgPool1d(kernel_size: Any, stride: Any = None, padding: Any = 0) -> None` | Base class for all neural-network modules. |
| `AvgPool2d` | `AvgPool2d(kernel_size: Any, stride: Any = None, padding: Any = 0) -> None` | Base class for all neural-network modules. |
| `BatchNorm1d` | `BatchNorm1d(num_features: int, eps: float = 1e-05, momentum: Optional[float] = 0.1, affine: bool = True, track_running...)` | Batch norm over ``(N, C)`` or ``(N, C, L)`` inputs. |
| `BatchNorm2d` | `BatchNorm2d(num_features: int, eps: float = 1e-05, momentum: Optional[float] = 0.1, affine: bool = True, track_running...)` | Batch norm over ``(N, C, H, W)`` inputs. |
| `BCELoss` | `BCELoss(weight: Optional[Tensor] = None, reduction: str = mean) -> None` | Base class for all neural-network modules. |
| `BCEWithLogitsLoss` | `BCEWithLogitsLoss(weight: Optional[Tensor] = None, reduction: str = mean, pos_weight: Optional[Tensor] = None) -> None` | Base class for all neural-network modules. |
| `Bilinear` | `Bilinear(in1_features: int, in2_features: int, out_features: int, bias: bool = True) -> None` | Base class for all neural-network modules. |
| `CELU` | `CELU(alpha: float = 1.0) -> None` | Base class for all neural-network modules. |
| `Concatenate` | `Concatenate(axis: int = -1) -> None` | Join inputs along ``axis`` (default: the last): ``nn.Concatenate()([a, b])``. |
| `Conv1d` | `Conv1d(in_channels: int, out_channels: int, kernel_size: Any, stride: Any = 1, padding: Any = 0, dilation: Any = ...)` | 1-D convolution over ``(N, C, L)`` inputs. |
| `Conv2d` | `Conv2d(in_channels: int, out_channels: int, kernel_size: Any, stride: Any = 1, padding: Any = 0, dilation: Any = ...)` | 2-D convolution over ``(N, C, H, W)`` inputs. |
| `ConvTranspose1d` | `ConvTranspose1d(in_channels: int, out_channels: int, kernel_size: Any, stride: Any = 1, padding: Any = 0, dilation: Any = ...)` | Base class for all neural-network modules. |
| `ConvTranspose2d` | `ConvTranspose2d(in_channels: int, out_channels: int, kernel_size: Any, stride: Any = 1, padding: Any = 0, dilation: Any = ...)` | Transposed 2-D convolution (a.k.a. fractionally-strided / "deconvolution"). |
| `CosineEmbeddingLoss` | `CosineEmbeddingLoss(margin: float = 0.0, reduction: str = mean) -> None` | Base class for all neural-network modules. |
| `CrossEntropyLoss` | `CrossEntropyLoss(weight: Optional[Tensor] = None, ignore_index: int = -100, reduction: str = mean, label_smoothing: float =...)` | Softmax cross-entropy on logits; targets are class indices or probabilities. |
| `Dropout` | `Dropout(p: float = 0.5) -> None` | Base class for all neural-network modules. |
| `Dropout2d` | `Dropout2d(p: float = 0.5) -> None` | Base class for all neural-network modules. |
| `ELU` | `ELU(alpha: float = 1.0) -> None` | Base class for all neural-network modules. |
| `Embedding` | `Embedding(num_embeddings: int, embedding_dim: int, padding_idx: Optional[int] = None, _weight: Optional[Any] = None,...)` | Lookup table mapping integer ids to dense vectors. |
| `Flatten` | `Flatten(start_dim: int = 1, end_dim: int = -1) -> None` | Base class for all neural-network modules. |
| `FocalLoss` | `FocalLoss(alpha: float = 0.25, gamma: float = 2.0, reduction: str = mean) -> None` | Sigmoid focal loss for imbalanced binary / multi-label classification. |
| `GaussianNLLLoss` | `GaussianNLLLoss(full: bool = False, eps: float = 1e-06, reduction: str = mean) -> None` | Base class for all neural-network modules. |
| `GELU` | `GELU(approximate: str = none) -> None` | Base class for all neural-network modules. |
| `GlobalAvgPool2d` | `GlobalAvgPool2d() -> None` | ``(N, C, H, W) -> (N, C)``. |
| `GLU` | `GLU(dim: int = -1) -> None` | Base class for all neural-network modules. |
| `GroupNorm` | `GroupNorm(num_groups: int, num_channels: int, eps: float = 1e-05, affine: bool = True) -> None` | Base class for all neural-network modules. |
| `GRU` | `GRU(*args: Any, **kwargs: Any) -> None` | Gated recurrent unit. Returns ``output, h_n``. |
| `GRUCell` | `GRUCell(input_size: int, hidden_size: int, bias: bool = True) -> None` | Base class for all neural-network modules. |
| `Hardsigmoid` | `Hardsigmoid() -> None` | piece-wise linear sigmoid |
| `Hardswish` | `Hardswish() -> None` | x * hardsigmoid(x) |
| `Hardtanh` | `Hardtanh(min_val: float = -1.0, max_val: float = 1.0) -> None` | Base class for all neural-network modules. |
| `HingeEmbeddingLoss` | `HingeEmbeddingLoss(margin: float = 1.0, reduction: str = mean) -> None` | Base class for all neural-network modules. |
| `HuberLoss` | `HuberLoss(reduction: str = mean, delta: float = 1.0) -> None` | Base class for all neural-network modules. |
| `Identity` | `Identity(*args: Any, **kwargs: Any) -> None` | Base class for all neural-network modules. |
| `Input` | `Input(shape: Any, dtype: Any = None, name: Optional[str] = None, batch_size: Optional[int] = None) -> SymbolicTe...)` | A model input: ``shape`` excludes the batch dimension; use ``None`` for dynamic sizes. |
| `InstanceNorm2d` | `InstanceNorm2d(num_features: int, eps: float = 1e-05, affine: bool = False) -> None` | Base class for all neural-network modules. |
| `KLDivLoss` | `KLDivLoss(reduction: str = mean, log_target: bool = False) -> None` | Base class for all neural-network modules. |
| `L1Loss` | `L1Loss(reduction: str = mean) -> None` | Base class for all neural-network modules. |
| `Lambda` | `Lambda(fn: Callable[..., Any], name: Optional[str] = None) -> None` | Wrap a function as a layer: ``nn.Lambda(lambda x: x.mean(1))(h)`` or ``nn.Lambda(f)(a, b)``. |
| `LayerNorm` | `LayerNorm(normalized_shape: Union[int, Sequence[int]], eps: float = 1e-05, elementwise_affine: bool = True, bias: bo...)` | Base class for all neural-network modules. |
| `LeakyReLU` | `LeakyReLU(negative_slope: float = 0.01) -> None` | Base class for all neural-network modules. |
| `Linear` | `Linear(in_features: int, out_features: int, bias: bool = True, dtype: Any = None) -> None` | ``y = x @ W.T + b`` with ``W`` of shape ``(out_features, in_features)``. |
| `LogSigmoid` | `LogSigmoid() -> None` | log(sigmoid(x)) |
| `LogSoftmax` | `LogSoftmax(dim: int = -1) -> None` | Base class for all neural-network modules. |
| `LSTM` | `LSTM(*args: Any, **kwargs: Any) -> None` | Long short-term memory. Returns ``output, (h_n, c_n)``. |
| `LSTMCell` | `LSTMCell(input_size: int, hidden_size: int, bias: bool = True) -> None` | Base class for all neural-network modules. |
| `MarginRankingLoss` | `MarginRankingLoss(margin: float = 0.0, reduction: str = mean) -> None` | Base class for all neural-network modules. |
| `MaxPool1d` | `MaxPool1d(kernel_size: Any, stride: Any = None, padding: Any = 0) -> None` | Base class for all neural-network modules. |
| `MaxPool2d` | `MaxPool2d(kernel_size: Any, stride: Any = None, padding: Any = 0) -> None` | Base class for all neural-network modules. |
| `Mish` | `Mish() -> None` | x * tanh(softplus(x)) |
| `MLP` | `MLP(in_features: int, hidden: Any, out_features: int, activation: Union[str, Callable] = relu, dropout: float ...)` | Multi-layer perceptron: ``MLP(in, [hidden...], out, activation="relu", dropout=0.0)``. |
| `Model` | `Model(inputs: Any, outputs: Any, name: Optional[str] = None) -> None` | A graph of layers from symbolic ``inputs`` to ``outputs`` (each a tensor, list or dict). |
| `Module` | `Module() -> None` | Base class for all neural-network modules. |
| `ModuleDict` | `ModuleDict(modules: Optional[Dict[str, Module]] = None) -> None` | A dict of sub-modules. |
| `ModuleList` | `ModuleList(modules: Optional[Iterable[Module]] = None) -> None` | A list of sub-modules that are registered (their parameters are visible). |
| `MoE` | `MoE(d_model: int, d_hidden: int, num_experts: int = 8, top_k: int = 2, activation: str = gelu, gated: bool = F...)` | Sparse Mixture-of-Experts FFN: ``(..., d_model) -> (..., d_model)``. |
| `moe_aux_loss` | `moe_aux_loss(model: Module) -> Tensor` | Sum of ``aux_loss`` over every :class:`MoE` layer of ``model`` (from the last forward pass). |
| `MSELoss` | `MSELoss(reduction: str = mean) -> None` | Base class for all neural-network modules. |
| `MultiheadAttention` | `MultiheadAttention(embed_dim: int, num_heads: int, dropout: float = 0.0, bias: bool = True, kdim: Optional[int] = None, vdim:...)` | Multi-head attention (Vaswani et al., 2017). |
| `NLLLoss` | `NLLLoss(weight: Optional[Tensor] = None, ignore_index: int = -100, reduction: str = mean) -> None` | Base class for all neural-network modules. |
| `Parameter` | `Parameter(data: Any = None, requires_grad: bool = True, dtype: Any = None) -> None` | A tensor that is a learnable parameter of a :class:`axyvora.nn.Module`. |
| `ParameterDict` | `ParameterDict(values: Optional[Dict[str, Any]] = None) -> None` | Base class for all neural-network modules. |
| `ParameterList` | `ParameterList(values: Optional[Iterable[Any]] = None) -> None` | Base class for all neural-network modules. |
| `PixelShuffle` | `PixelShuffle(upscale_factor: int) -> None` | Base class for all neural-network modules. |
| `PoissonNLLLoss` | `PoissonNLLLoss(log_input: bool = True, reduction: str = mean) -> None` | Base class for all neural-network modules. |
| `PositionalEncoding` | `PositionalEncoding(d_model: int, max_len: int = 5000, dropout: float = 0.0, batch_first: bool = True) -> None` | Sinusoidal positional encoding added to ``(N, L, E)`` (or ``(L, N, E)``) inputs. |
| `PReLU` | `PReLU(num_parameters: int = 1, init: float = 0.25) -> None` | Leaky ReLU with a learnable slope (one shared or one per channel). |
| `ReLU` | `ReLU() -> None` | max(0, x) |
| `ReLU6` | `ReLU6() -> None` | min(max(0, x), 6) |
| `RMSNorm` | `RMSNorm(normalized_shape: Union[int, Sequence[int]], eps: float = 1e-06, elementwise_affine: bool = True) -> None` | Root-mean-square normalisation (used by LLaMA-style transformers). |
| `RNN` | `RNN(input_size: int, hidden_size: int, num_layers: int = 1, bias: bool = True, batch_first: bool = False, drop...)` | Elman RNN: ``h_t = tanh(W_ih x_t + b_ih + W_hh h_{t-1} + b_hh)``. |
| `RNNCell` | `RNNCell(input_size: int, hidden_size: int, bias: bool = True, nonlinearity: str = tanh) -> None` | Base class for all neural-network modules. |
| `SELU` | `SELU() -> None` | Scaled ELU (self-normalising networks) |
| `Sequential` | `Sequential(*args: Any) -> None` | Chain modules: ``Sequential(Linear(4, 8), ReLU(), Linear(8, 1))``. |
| `Sigmoid` | `Sigmoid() -> None` | 1 / (1 + exp(-x)) |
| `SiLU` | `SiLU() -> None` | x * sigmoid(x) |
| `SmoothL1Loss` | `SmoothL1Loss(reduction: str = mean, beta: float = 1.0) -> None` | Base class for all neural-network modules. |
| `Softmax` | `Softmax(dim: int = -1) -> None` | Base class for all neural-network modules. |
| `Softmin` | `Softmin(dim: int = -1) -> None` | Base class for all neural-network modules. |
| `Softplus` | `Softplus(beta: float = 1.0, threshold: float = 20.0) -> None` | Base class for all neural-network modules. |
| `Softsign` | `Softsign() -> None` | x / (1 + \|x\|) |
| `Swish` | `Swish() -> None` | x * sigmoid(x) |
| `SymbolicTensor` | `SymbolicTensor(shape: tuple, dtype: Any, name: Optional[str], node: Any, examples: tuple) -> None` | A placeholder made by :func:`Input` or by calling a layer on placeholders. |
| `Tanh` | `Tanh() -> None` | tanh(x) |
| `Threshold` | `Threshold(threshold: float, value: float) -> None` | Base class for all neural-network modules. |
| `Transformer` | `Transformer(d_model: int = 512, nhead: int = 8, num_encoder_layers: int = 6, num_decoder_layers: int = 6, dim_feedforw...)` | Encoder-decoder Transformer with PyTorch's constructor signature. |
| `TransformerDecoder` | `TransformerDecoder(decoder_layer: TransformerDecoderLayer, num_layers: int, norm: Optional[Module] = None) -> None` | Base class for all neural-network modules. |
| `TransformerDecoderLayer` | `TransformerDecoderLayer(d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1, activation: Union[str, Callab...)` | Masked self-attention, cross-attention over ``memory`` and feed-forward. |
| `TransformerEncoder` | `TransformerEncoder(encoder_layer: TransformerEncoderLayer, num_layers: int, norm: Optional[Module] = None) -> None` | Base class for all neural-network modules. |
| `TransformerEncoderLayer` | `TransformerEncoderLayer(d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1, activation: Union[str, Callab...)` | Self-attention + feed-forward block (post-norm by default, ``norm_first`` for pre-norm). |
| `TripletMarginLoss` | `TripletMarginLoss(margin: float = 1.0, p: float = 2.0, reduction: str = mean) -> None` | Base class for all neural-network modules. |
| `Unflatten` | `Unflatten(dim: int, unflattened_size: Sequence[int]) -> None` | Base class for all neural-network modules. |
| `Upsample` | `Upsample(size: Any = None, scale_factor: Any = None, mode: str = nearest, align_corners: bool = False) -> None` | Base class for all neural-network modules. |

## axyvora.nn.functional

Functional versions of layers and losses.

| Name | Signature | Summary |
|---|---|---|
| `adaptive_avg_pool1d` | `adaptive_avg_pool1d(x: Tensor, output_size: int) -> Tensor` |  |
| `adaptive_avg_pool2d` | `adaptive_avg_pool2d(x: Tensor, output_size: IntOrPair) -> Tensor` |  |
| `avg_pool1d` | `avg_pool1d(x: Tensor, kernel_size: int, stride: Optional[int] = None, padding: int = 0) -> Tensor` |  |
| `avg_pool2d` | `avg_pool2d(x: Tensor, kernel_size: IntOrPair, stride: Optional[IntOrPair] = None, padding: IntOrPair = 0) -> Tensor` |  |
| `batch_norm` | `batch_norm(x: Tensor, running_mean: Optional[Tensor], running_var: Optional[Tensor], weight: Optional[Tensor] = None,...)` | Batch normalisation over all axes except the channel axis (1). |
| `bilinear` | `bilinear(x1: Tensor, x2: Tensor, weight: Tensor, bias: Optional[Tensor] = None) -> Tensor` |  |
| `binary_cross_entropy` | `binary_cross_entropy(input: Tensor, target: Any, weight: Optional[Tensor] = None, reduction: str = mean) -> Tensor` |  |
| `binary_cross_entropy_with_logits` | `binary_cross_entropy_with_logits(input: Tensor, target: Any, weight: Optional[Tensor] = None, reduction: str = mean, pos_weight: Optional[T...)` |  |
| `celu` | `celu(x: Tensor, alpha: float = 1.0) -> Tensor` |  |
| `conv1d` | `conv1d(x: Tensor, weight: Tensor, bias: Optional[Tensor] = None, stride: int = 1, padding: Any = 0, dilation: int...)` | 1-D convolution. ``x``: ``(N, C, L)``, ``weight``: ``(O, C/groups, K)``. |
| `conv2d` | `conv2d(x: Tensor, weight: Tensor, bias: Optional[Tensor] = None, stride: IntOrPair = 1, padding: Any = 0, dilatio...)` | 2-D convolution. ``x``: ``(N, C, H, W)``, ``weight``: ``(O, C/groups, KH, KW)``. |
| `conv_transpose1d` | `conv_transpose1d(x: Tensor, weight: Tensor, bias: Optional[Tensor] = None, stride: int = 1, padding: int = 0, output_paddin...)` |  |
| `conv_transpose2d` | `conv_transpose2d(x: Tensor, weight: Tensor, bias: Optional[Tensor] = None, stride: IntOrPair = 1, padding: IntOrPair = 0, o...)` | Transposed 2-D convolution; ``weight``: ``(C_in, C_out/groups, KH, KW)``. |
| `cosine_embedding_loss` | `cosine_embedding_loss(x1: Tensor, x2: Tensor, y: Any, margin: float = 0.0, reduction: str = mean) -> Tensor` |  |
| `cosine_similarity` | `cosine_similarity(a: Tensor, b: Tensor, dim: int = 1, eps: float = 1e-08) -> Tensor` |  |
| `cross_entropy` | `cross_entropy(input: Tensor, target: Any, weight: Optional[Tensor] = None, ignore_index: int = -100, reduction: str = me...)` | Cross entropy between logits ``input`` (class axis 1) and class indices or probabilities. |
| `dropout` | `dropout(x: Tensor, p: float = 0.5, training: bool = True, key: Any = None) -> Tensor` | Inverted dropout: zero entries with probability ``p`` and rescale by ``1/(1-p)``. |
| `dropout2d` | `dropout2d(x: Tensor, p: float = 0.5, training: bool = True, key: Any = None) -> Tensor` | Drop whole channels of an ``(N, C, H, W)`` tensor. |
| `elu` | `elu(x: Tensor, alpha: float = 1.0) -> Tensor` |  |
| `embedding` | `embedding(ids: Any, weight: Tensor, padding_idx: Optional[int] = None) -> Tensor` | Rows of ``weight`` by id. Ids outside of ``[0, len(weight))`` raise ``IndexError``; the row ``padding_idx`` (counted from the end if negative) is looked up like any other but gets no gradient. |
| `gaussian_nll_loss` | `gaussian_nll_loss(input: Tensor, target: Any, var: Tensor, eps: float = 1e-06, reduction: str = mean, full: bool = False) ->...)` |  |
| `gelu` | `gelu(x: Tensor, approximate: str = none) -> Tensor` |  |
| `global_avg_pool2d` | `global_avg_pool2d(x: Tensor) -> Tensor` | ``(N, C, H, W) -> (N, C)``. |
| `glu` | `glu(x: Tensor, dim: int = -1) -> Tensor` |  |
| `group_norm` | `group_norm(x: Tensor, num_groups: int, weight: Optional[Tensor] = None, bias: Optional[Tensor] = None, eps: float = 1...)` |  |
| `hardsigmoid` | `hardsigmoid(x: Tensor) -> Tensor` |  |
| `hardswish` | `hardswish(x: Tensor) -> Tensor` |  |
| `hardtanh` | `hardtanh(x: Tensor, min_val: float = -1.0, max_val: float = 1.0) -> Tensor` |  |
| `hinge_embedding_loss` | `hinge_embedding_loss(x: Tensor, y: Any, margin: float = 1.0, reduction: str = mean) -> Tensor` |  |
| `huber_loss` | `huber_loss(input: Tensor, target: Any, reduction: str = mean, delta: float = 1.0) -> Tensor` |  |
| `instance_norm` | `instance_norm(x: Tensor, weight: Optional[Tensor] = None, bias: Optional[Tensor] = None, eps: float = 1e-05) -> Tensor` |  |
| `interpolate` | `interpolate(x: Tensor, size: Optional[IntOrPair] = None, scale_factor: Optional[Any] = None, mode: str = nearest, alig...)` | Resize ``(N, C, H, W)`` (or ``(N, C, L)``) tensors with nearest / bilinear sampling. |
| `kl_div` | `kl_div(input: Tensor, target: Any, reduction: str = mean, log_target: bool = False) -> Tensor` | KL(target \|\| exp(input)) with ``input`` given as log-probabilities. |
| `l1_loss` | `l1_loss(input: Tensor, target: Any, reduction: str = mean) -> Tensor` |  |
| `layer_norm` | `layer_norm(x: Tensor, normalized_shape: Union[int, Sequence[int]], weight: Optional[Tensor] = None, bias: Optional[Te...)` |  |
| `leaky_relu` | `leaky_relu(x: Tensor, negative_slope: float = 0.01) -> Tensor` |  |
| `linear` | `linear(x: Tensor, weight: Tensor, bias: Optional[Tensor] = None) -> Tensor` |  |
| `log_softmax` | `log_softmax(x: Tensor, dim: int = -1, axis: Optional[int] = None) -> Tensor` |  |
| `logsigmoid` | `logsigmoid(x: Tensor) -> Tensor` |  |
| `margin_ranking_loss` | `margin_ranking_loss(x1: Tensor, x2: Tensor, y: Any, margin: float = 0.0, reduction: str = mean) -> Tensor` |  |
| `max_pool1d` | `max_pool1d(x: Tensor, kernel_size: int, stride: Optional[int] = None, padding: int = 0) -> Tensor` |  |
| `max_pool2d` | `max_pool2d(x: Tensor, kernel_size: IntOrPair, stride: Optional[IntOrPair] = None, padding: IntOrPair = 0) -> Tensor` |  |
| `mish` | `mish(x: Tensor) -> Tensor` |  |
| `mse_loss` | `mse_loss(input: Tensor, target: Any, reduction: str = mean) -> Tensor` |  |
| `nll_loss` | `nll_loss(log_probs: Tensor, target: Any, weight: Optional[Tensor] = None, ignore_index: int = -100, reduction: str ...)` | Negative log-likelihood; class axis is 1 (or last for 1-D/2-D inputs). |
| `normalize` | `normalize(x: Tensor, p: float = 2.0, dim: int = 1, eps: float = 1e-12) -> Tensor` |  |
| `one_hot` | `one_hot(x: Any, num_classes: int = -1, dtype: Any = None) -> Tensor` |  |
| `pad` | `pad(x: Tensor, pad: Sequence[int], mode: str = constant, value: float = 0.0) -> Tensor` | PyTorch-style padding: ``pad=(left, right, top, bottom, ...)`` from the last dim. |
| `pairwise_distance` | `pairwise_distance(a: Tensor, b: Tensor, p: float = 2.0, eps: float = 1e-06) -> Tensor` |  |
| `pixel_shuffle` | `pixel_shuffle(x: Tensor, upscale_factor: int) -> Tensor` |  |
| `poisson_nll_loss` | `poisson_nll_loss(input: Tensor, target: Any, log_input: bool = True, eps: float = 1e-08, reduction: str = mean) -> Tensor` |  |
| `prelu` | `prelu(x: Tensor, weight: Tensor) -> Tensor` |  |
| `relu` | `relu(x: Tensor) -> Tensor` |  |
| `relu6` | `relu6(x: Tensor) -> Tensor` |  |
| `rms_norm` | `rms_norm(x: Tensor, normalized_shape: Union[int, Sequence[int]], weight: Optional[Tensor] = None, eps: float = 1e-0...)` |  |
| `scaled_dot_product_attention` | `scaled_dot_product_attention(q: Tensor, k: Tensor, v: Tensor, attn_mask: Optional[Tensor] = None, dropout_p: float = 0.0, is_causal: bo...)` | ``softmax(q @ k^T * scale + mask) @ v`` over the last two axes. |
| `selu` | `selu(x: Tensor) -> Tensor` |  |
| `sigmoid` | `sigmoid(x: Tensor) -> Tensor` |  |
| `sigmoid_focal_loss` | `sigmoid_focal_loss(logits: Tensor, targets: Any, alpha: float = 0.25, gamma: float = 2.0, reduction: str = mean) -> Tensor` | Focal loss for dense binary classification (Lin et al., 2017). |
| `silu` | `silu(x: Tensor) -> Tensor` |  |
| `smooth_l1_loss` | `smooth_l1_loss(input: Tensor, target: Any, reduction: str = mean, beta: float = 1.0) -> Tensor` |  |
| `softmax` | `softmax(x: Tensor, dim: int = -1, axis: Optional[int] = None) -> Tensor` |  |
| `softmin` | `softmin(x: Tensor, dim: int = -1) -> Tensor` |  |
| `softplus` | `softplus(x: Tensor, beta: float = 1.0, threshold: float = 20.0) -> Tensor` |  |
| `softsign` | `softsign(x: Tensor) -> Tensor` |  |
| `swish` | `swish(x: Tensor) -> Tensor` |  |
| `tanh` | `tanh(x: Tensor) -> Tensor` |  |
| `threshold` | `threshold(x: Tensor, threshold: float, value: float) -> Tensor` |  |
| `triplet_margin_loss` | `triplet_margin_loss(anchor: Tensor, positive: Tensor, negative: Tensor, margin: float = 1.0, p: float = 2.0, reduction: str = ...)` |  |
| `upsample` | `upsample(x: Tensor, size: Optional[IntOrPair] = None, scale_factor: Optional[Any] = None, mode: str = nearest, alig...)` | Resize ``(N, C, H, W)`` (or ``(N, C, L)``) tensors with nearest / bilinear sampling. |

## axyvora.nn.init

Parameter initialisation.

| Name | Signature | Summary |
|---|---|---|
| `calculate_gain` | `calculate_gain(nonlinearity: str, param: Optional[float] = None) -> float` |  |
| `constant_` | `constant_(t: Tensor, value: float) -> Tensor` |  |
| `eye_` | `eye_(t: Tensor) -> Tensor` |  |
| `kaiming_normal_` | `kaiming_normal_(t: Tensor, a: float = 0.0, mode: str = fan_in, nonlinearity: str = leaky_relu) -> Tensor` |  |
| `kaiming_uniform_` | `kaiming_uniform_(t: Tensor, a: float = 0.0, mode: str = fan_in, nonlinearity: str = leaky_relu) -> Tensor` |  |
| `normal_` | `normal_(t: Tensor, mean: float = 0.0, std: float = 1.0) -> Tensor` |  |
| `ones_` | `ones_(t: Tensor) -> Tensor` |  |
| `orthogonal_` | `orthogonal_(t: Tensor, gain: float = 1.0) -> Tensor` |  |
| `trunc_normal_` | `trunc_normal_(t: Tensor, mean: float = 0.0, std: float = 1.0, a: float = -2.0, b: float = 2.0) -> Tensor` | Normal(mean, std) truncated to ``[a, b]`` (absolute bounds, like PyTorch). |
| `uniform_` | `uniform_(t: Tensor, a: float = 0.0, b: float = 1.0) -> Tensor` |  |
| `xavier_normal_` | `xavier_normal_(t: Tensor, gain: float = 1.0) -> Tensor` |  |
| `xavier_uniform_` | `xavier_uniform_(t: Tensor, gain: float = 1.0) -> Tensor` |  |
| `zeros_` | `zeros_(t: Tensor) -> Tensor` |  |

## axyvora.nn.preprocessing

Keras-style preprocessing layers: normalisation, lookups, text, images.

| Name | Signature | Summary |
|---|---|---|
| `CategoryEncoding` | `CategoryEncoding(num_tokens: int, output_mode: str = multi_hot) -> None` | Integer ids to vectors: ``one_hot`` (adds a dimension), ``multi_hot`` or ``count`` (over the last one). |
| `CenterCrop` | `CenterCrop(height: int, width: int) -> None` | Crop the central ``(height, width)`` window. |
| `Discretization` | `Discretization(bin_boundaries: Optional[Sequence[float]] = None, num_bins: Optional[int] = None, output_mode: str = int) ...)` | Bucket numbers by boundaries: ``[0, 1, 2]`` gives buckets ``x<0``, ``0<=x<1``, ``1<=x<2``, ``x>=2``. |
| `Hashing` | `Hashing(num_bins: int, mask_value: Any = None, salt: Optional[int] = None, output_mode: str = int) -> None` | Hash strings or integers into ``num_bins`` buckets (the hashing trick for huge vocabularies). |
| `IntegerLookup` | `IntegerLookup(max_tokens: Optional[int] = None, num_oov_indices: int = 1, mask_token: Optional[int] = None, oov_token: i...)` | Arbitrary integer values (user ids, product codes) to contiguous ids, like :class:`StringLookup`. |
| `Normalization` | `Normalization(axis: Optional[Union[int, Sequence[int]]] = -1, mean: Any = None, variance: Any = None, invert: bool = Fal...)` | ``(x - mean) / sqrt(variance)`` per feature, with statistics from :meth:`adapt` or given directly. |
| `RandomBrightness` | `RandomBrightness(factor: Any, value_range: Sequence[float] = (0.0, 255.0), seed: Optional[int] = None) -> None` | Add a random offset in ``factor * (value_range[1] - value_range[0])`` to each image, then clip. |
| `RandomContrast` | `RandomContrast(factor: Any, value_range: Optional[Sequence[float]] = None, seed: Optional[int] = None) -> None` | Scale each image's deviation from its per-channel mean by a factor in ``[1 - lower, 1 + upper]``. |
| `RandomCrop` | `RandomCrop(height: int, width: int, seed: Optional[int] = None) -> None` | Crop a random ``(height, width)`` window from each image (centre crop in eval mode). |
| `RandomFlip` | `RandomFlip(mode: str = horizontal_and_vertical, seed: Optional[int] = None) -> None` | Flip each image with probability 1/2: ``"horizontal"``, ``"vertical"`` or ``"horizontal_and_vertical"``. |
| `RandomRotation` | `RandomRotation(factor: Any, fill_mode: str = constant, interpolation: str = bilinear, seed: Optional[int] = None, fill_va...)` | Rotate each image by a random angle in ``factor * [-2 pi, 2 pi]`` (positive: counter-clockwise). |
| `RandomTranslation` | `RandomTranslation(height_factor: Any, width_factor: Any, fill_mode: str = constant, interpolation: str = bilinear, seed: Opt...)` | Shift each image by up to ``height_factor * H`` rows and ``width_factor * W`` columns. |
| `RandomZoom` | `RandomZoom(height_factor: Any, width_factor: Any = None, fill_mode: str = constant, interpolation: str = bilinear, se...)` | Zoom each image by a random amount: ``height_factor=0.2`` samples zooms in ``[-20%, +20%]``. |
| `Rescaling` | `Rescaling(scale: float, offset: float = 0.0) -> None` | ``x * scale + offset`` (``Rescaling(1 / 255)`` maps pixels to [0, 1]). |
| `Resizing` | `Resizing(height: int, width: int, interpolation: str = bilinear) -> None` | Resize images to ``(height, width)`` with ``bilinear`` or ``nearest`` sampling. |
| `StringLookup` | `StringLookup(max_tokens: Optional[int] = None, num_oov_indices: int = 1, mask_token: Optional[str] = None, oov_token: s...)` | Strings to integer ids (and back with ``invert=True``). |
| `TextVectorization` | `TextVectorization(max_tokens: Optional[int] = None, standardize: Union[str, Callable[[str], str], None] = lower_and_strip_pu...)` | Raw strings to token ids (``output_mode="int"``) or bag-of-words vectors. |

## axyvora.nn.utils

Gradient clipping, weight and spectral norm.

| Name | Signature | Summary |
|---|---|---|
| `clip_grad_norm_` | `clip_grad_norm_(parameters: Params, max_norm: float, norm_type: float = 2.0, error_if_nonfinite: bool = False) -> Tensor` | Rescale gradients so their global norm is at most ``max_norm``. Returns the original norm. |
| `clip_grad_value_` | `clip_grad_value_(parameters: Params, clip_value: float) -> None` |  |
| `grad_norm` | `grad_norm(parameters: Params, norm_type: float = 2.0) -> float` | Global norm of all gradients (without modifying them). |
| `parameters_to_vector` | `parameters_to_vector(parameters: Iterable[Tensor]) -> Tensor` |  |
| `remove_spectral_norm` | `remove_spectral_norm(module: Any, name: str = weight) -> Any` | Replace the reparametrisation with a plain parameter holding the current normalised weight. |
| `remove_weight_norm` | `remove_weight_norm(module: Any, name: str = weight) -> Any` | Fold ``g * v / \|\|v\|\|`` back into a single parameter ``name``. |
| `spectral_norm` | `spectral_norm(module: Any, name: str = weight, n_power_iterations: int = 1, eps: float = 1e-12, dim: Optional[int] = Non...)` | Divide ``module.<name>`` by its largest singular value (Miyato et al., 2018). |
| `vector_to_parameters` | `vector_to_parameters(vec: Tensor, parameters: Iterable[Tensor]) -> None` |  |
| `weight_norm` | `weight_norm(module: Any, name: str = weight, dim: Optional[int] = 0) -> Any` | Reparametrise ``module.<name>`` as magnitude ``<name>_g`` times direction ``<name>_v`` (Salimans & Kingma, 2016). |

## axyvora.autograd

Gradient computation and custom functions.

| Name | Signature | Summary |
|---|---|---|
| `backward` | `backward(tensors: TensorOrTensors, grad_tensors: Any = None, retain_graph: Optional[bool] = None, create_graph: boo...)` | Accumulate gradients of ``tensors`` into the ``.grad`` of graph leaves. |
| `Context` | `Context(/, *args, **kwargs)` | Storage shared between ``forward`` and ``backward`` of one op call. |
| `enable_grad` | `enable_grad() -> None` | Enable gradient recording inside a ``no_grad`` region. |
| `Function` | `Function(/, *args, **kwargs)` | Base class for differentiable primitives (and user-defined custom ops). |
| `grad` | `grad(outputs: TensorOrTensors, inputs: TensorOrTensors, grad_outputs: Any = None, retain_graph: Optional[bool] ...)` | Compute and return d(outputs)/d(inputs) without touching ``.grad``. |
| `gradcheck` | `gradcheck(fn: Callable[..., Any], inputs: Sequence[Tensor], eps: float = 1e-06, atol: float = 1e-05, rtol: float = 0...)` | Compare autograd gradients of ``fn`` with central finite differences. |
| `gradgradcheck` | `gradgradcheck(fn: Callable[..., Any], inputs: Sequence[Tensor], eps: float = 1e-06, atol: float = 1e-05, rtol: float = 0...)` | Check second derivatives by gradchecking the (projected) first gradients. |
| `GradientTape` | `GradientTape(persistent: bool = False, watch_accessed_variables: bool = True) -> None` | Record operations in a ``with`` block and differentiate them afterwards. |
| `inference_mode` | `inference_mode() -> None` | Disable gradient recording (context manager or decorator). |
| `is_grad_enabled` | `is_grad_enabled() -> bool` | Return ``True`` if operations are currently recorded for autograd. |
| `no_grad` | `no_grad() -> None` | Disable gradient recording (context manager or decorator). |
| `set_grad_enabled` | `set_grad_enabled(mode: bool) -> None` | Set gradient recording to ``mode`` (context manager or decorator). |

## axyvora.func

JAX-style function transforms.

| Name | Signature | Summary |
|---|---|---|
| `checkpoint` | `checkpoint(fn: Callable[..., Tensor], *args: Tensor) -> Tensor` | Gradient checkpointing: trade compute for memory. |
| `checkpoint_sequential` | `checkpoint_sequential(functions: Any, segments: int, x: Tensor) -> Tensor` | Run ``functions`` (a sequence of callables or an ``nn.Sequential``) in ``segments`` checkpointed chunks. |
| `functional_call` | `functional_call(module: Any, params: dict, args: Any = (), kwargs: Optional[dict] = None) -> Any` | Call ``module`` with its parameters/buffers temporarily replaced by ``params``. |
| `grad` | `grad(fun: Callable[..., Any], argnums: ArgNums = 0, has_aux: bool = False, create_graph: Optional[bool] = None)...)` | Return a function computing the gradient of scalar-valued ``fun``. |
| `hessian` | `hessian(fun: Callable[..., Any], argnums: ArgNums = 0) -> Callable[..., Any]` | Hessian of scalar ``fun``: shape ``in.shape + in.shape``. |
| `jacfwd` | `jacfwd(fun: Callable[..., Any], argnums: ArgNums = 0) -> Callable[..., Any]` | Jacobian with the same layout as :func:`jacrev` (computed in reverse mode). |
| `jacobian` | `jacobian(fun: Callable[..., Any], argnums: ArgNums = 0) -> Callable[..., Any]` | Jacobian via reverse mode: result shape ``out.shape + in.shape``. |
| `jacrev` | `jacrev(fun: Callable[..., Any], argnums: ArgNums = 0) -> Callable[..., Any]` | Jacobian via reverse mode: result shape ``out.shape + in.shape``. |
| `jvp` | `jvp(fun: Callable[..., Any], primals: Sequence[Any], tangents: Sequence[Any]) -> tuple[Any, Any]` | Forward-mode Jacobian-vector product ``(f(x), J(x) @ v)``. |
| `stop_gradient` | `stop_gradient(x: Any) -> Tensor` | Identity whose output is cut from the autograd graph (``jax.lax.stop_gradient``). |
| `value_and_grad` | `value_and_grad(fun: Callable[..., Any], argnums: ArgNums = 0, has_aux: bool = False, create_graph: Optional[bool] = None)...)` | Return ``f(*args) -> (value, grads)`` (or ``((value, aux), grads)`` with ``has_aux``). |
| `vjp` | `vjp(fun: Callable[..., Any], *primals: Any, has_aux: bool = False) -> tuple` | Return ``(out, vjp_fn)`` (plus ``aux``) where ``vjp_fn(cotangent)`` gives one gradient per primal. |
| `vmap` | `vmap(fun: Callable[..., Any], in_axes: Any = 0, out_axes: int = 0, method: str = auto) -> Callable[..., Any]` | Vectorising map: apply ``fun`` to slices along ``in_axes`` and stack the results. |

## axyvora.jit

Tracing compiler.

| Name | Signature | Summary |
|---|---|---|
| `CompiledFunction` | `CompiledFunction(fun: Callable[..., Any], static_argnums: Sequence[int] = (), max_cache_size: int = 64, max_specializations...)` | Callable produced by :func:`jit`. Caches one graph per input signature. |
| `ConcretizationError` | `ConcretizationError(/, *args, **kwargs)` | A traced (input-dependent) value was converted to a concrete Python value. |
| `Executor` | `Executor(graph: Graph) -> None` | Runs a :class:`Graph` on raw arrays with liveness-based buffer freeing. |
| `Graph` | `Graph(nodes: list[Node], inputs: list[int], outputs: list[int], constants: dict[int, Any]) -> None` | A static dataflow graph of primitive ops over numbered values. |
| `jit` | `jit(fun: Optional[Callable[..., Any]] = None, *, static_argnums: Union[int, Sequence[int]] = (), max_cache_siz...)` | Compile ``fun`` by tracing it into a graph of primitive ops. |
| `Sym` | `Sym(terms: Iterable[tuple[int, Iterable[str]]]) -> None` | Integer expression ``sum(coef * prod(dims))`` over named dynamic dimensions. |
| `trace` | `trace(fun: Callable[..., Any], *args: Any, _guards: bool = False, **kwargs: Any) -> TraceResult` | Trace ``fun`` on example arguments into a :class:`Graph` (not yet optimised). |
| `Tracer` | `Tracer() -> None` |  |
| `TraceResult` | `TraceResult(/, *args, **kwargs)` | TraceResult(graph, out_def, statics, n_out, out_tensors, tracer, guards) |
| `TracingError` | `TracingError(/, *args, **kwargs)` | An operation that cannot be captured in a graph was used during tracing. |

## axyvora.sparse

Sparse COO/CSR tensors and differentiable sparse-dense products.

| Name | Signature | Summary |
|---|---|---|
| `coo_tensor` | `coo_tensor(indices: Any, values: Any, shape: Sequence[int], requires_grad: bool = False) -> SparseTensor` | COO sparse matrix from ``indices`` (``(2, nnz)``) and ``values`` (``(nnz,)``). |
| `csr_tensor` | `csr_tensor(crow_indices: Any, col_indices: Any, values: Any, shape: Sequence[int], requires_grad: bool = False) -> Sp...)` | CSR sparse matrix from row pointers, column indices and values (as ``scipy.sparse.csr_matrix``). |
| `eye` | `eye(n: int, dtype: Any = <class numpy.float32>) -> SparseTensor` |  |
| `from_dense` | `from_dense(x: Any, layout: str = coo) -> SparseTensor` | Sparse copy of the non-zeros of a 2-D array or tensor (values differentiable if ``x`` is). |
| `is_sparse` | `is_sparse(x: Any) -> bool` |  |
| `mm` | `mm(a: SparseTensor, b: Any) -> Tensor` | ``a @ b`` for sparse ``a`` (``(m, k)``) and dense ``b`` (``(k,)`` or ``(k, n)``). |
| `SparseTensor` | `SparseTensor(indices: Any, values: Any, shape: Sequence[int], layout: str = coo, coalesced: bool = False) -> None` | A 2-D sparse matrix: COO ``indices`` (``(2, nnz)``) + differentiable ``values`` (``(nnz,)``). |
| `spmm_available_backend` | `spmm_available_backend() -> str` |  |
| `sum` | `sum(a: SparseTensor, axis: Optional[int] = None) -> Tensor` | Sum of all entries, or per row (``axis=1``) / column (``axis=0``) as a dense vector. |

## axyvora.ragged

Ragged tensors: variable-length rows without padding.

| Name | Signature | Summary |
|---|---|---|
| `boolean_mask` | `boolean_mask(data: Any, mask: Any) -> RaggedTensor` | Row ``i`` keeps ``data[i, j]`` where ``mask[i, j]`` is true (``data``: ``(rows, cols, ...)``). |
| `concat` | `concat(rts: Sequence[RaggedTensor], axis: int = 0) -> RaggedTensor` | ``axis=0`` stacks the rows of several tensors; ``axis=1`` joins row ``i`` of each, end to end. |
| `constant` | `constant(rows: Sequence[Any], dtype: Any = None) -> RaggedTensor` | A ragged tensor from nested Python lists: ``constant([[1, 2], [], [3]])``. |
| `from_rows` | `from_rows(rows: Sequence[Any]) -> RaggedTensor` | Stack variable-length rows (Tensors keep their gradients) into one ragged tensor. |
| `is_ragged` | `is_ragged(x: Any) -> bool` |  |
| `map_values` | `map_values(fn: Callable[..., Any], rt: RaggedTensor, *more: Any) -> RaggedTensor` | Apply ``fn`` to the values of ``rt`` (and of further ragged arguments with the same rows). |
| `RaggedTensor` | `RaggedTensor(values: Any, row_splits: Any, validate: bool = True) -> None` | ``values`` (``(total, *inner)``) split into rows by ``row_splits`` (``(rows + 1,)``). |
| `reduce_max` | `reduce_max(rt: RaggedTensor, axis: Optional[int] = None) -> Any` | Maximum over ``axis``; an empty row gives ``-inf`` (the smallest integer for int values). |
| `reduce_mean` | `reduce_mean(rt: RaggedTensor, axis: Optional[int] = None) -> Any` | Mean over ``axis``; an empty row gives ``nan`` (0 / 0), as in TensorFlow. |
| `reduce_min` | `reduce_min(rt: RaggedTensor, axis: Optional[int] = None) -> Any` | Minimum over ``axis``; an empty row gives ``inf`` (the largest integer for int values). |
| `reduce_sum` | `reduce_sum(rt: RaggedTensor, axis: Optional[int] = None) -> Any` | Sum over ``axis``: 1 = within each row (``(rows, *inner)``), 0 = across rows, ``None`` = everything. |
| `softmax` | `softmax(rt: RaggedTensor, axis: int = 1) -> RaggedTensor` | Softmax within each row (attention over variable-length sets). |

## axyvora.library

Custom operator SDK: define, check, export and distribute ops.

| Name | Signature | Summary |
|---|---|---|
| `cpp_op` | `cpp_op(name: str, source: str, *, kind: str = elementwise, inputs: int = 1, attrs: Any = (), backward: Optional[b...)` | Compile C++ kernels into a custom op: autograd, ``ax.jit``, ``.axm`` export and :func:`opcheck` all work. |
| `CppOpError` | `CppOpError(/, *args, **kwargs)` | A C++ operator could not be compiled, loaded or called. |
| `custom_op` | `custom_op(name: str, fn: Optional[Callable] = None, *, backward: Optional[Callable] = None, onnx_domain: Optional[st...)` | Define a custom primitive named ``name`` (``"namespace::op"`` is the convention). |
| `CustomOp` | `CustomOp(name: str, forward: Callable[..., Any], backward: Optional[Callable] = None, onnx_domain: Optional[str] = ...)` | A user-defined primitive created by :func:`custom_op`. Call it like a function. |
| `find_cxx` | `find_cxx() -> Optional[str]` | The C++ compiler :func:`cpp_op` uses: ``$CXX``, else the first of c++, clang++, g++ on PATH. |
| `get_op` | `get_op(name: str) -> CustomOp` |  |
| `list_ops` | `list_ops() -> list[str]` | Names of the custom ops defined in this process. |
| `load_plugins` | `load_plugins(group: str = axyvora.ops) -> list[str]` | Import every module registered under the ``group`` entry point; returns the names loaded. |
| `opcheck` | `opcheck(op: CustomOp, *inputs: Any, rtol: float = 0.0001, atol: float = 1e-05, checks: tuple[str, ...] = (forward,...)` | Test a custom op on example ``inputs``; raise :class:`OpCheckError` on the first failure. |
| `OpCheckError` | `OpCheckError(/, *args, **kwargs)` | :func:`opcheck` found a problem with a custom operator. |

## axyvora.plugins

Entry-point plugins: custom ops, CLI commands and extensions.

| Name | Signature | Summary |
|---|---|---|
| `cli_commands` | `cli_commands() -> dict` | ``{command: configure}`` for the ``axyvora.cli`` plugins whose function loaded. |
| `discover` | `discover() -> dict` | ``{group: [{"name", "value", "package"}]}`` for every installed plugin (nothing is imported). |
| `entry_points` | `entry_points(group: str) -> list` | The ``importlib.metadata`` entry points installed in ``group`` (sorted by name). |
| `errors` | `errors() -> dict` | ``{"group:name": error message}`` for plugins that failed to load in this process. |
| `GROUPS` | `GROUPS` |  |
| `load` | `load(group: str = axyvora.plugins) -> dict` | Load every plugin in ``group``; returns ``{name: loaded object}`` for the ones that loaded. |
| `load_ops` | `load_ops() -> list` | Import every ``axyvora.ops`` plugin module; returns the names that loaded. |
| `PluginWarning` | `PluginWarning(/, *args, **kwargs)` | A plugin could not be loaded. |

## axyvora.scaffold

Project templates behind `axyvora init`.

| Name | Signature | Summary |
|---|---|---|
| `create` | `create(template: str, path: str, name: Optional[str] = None, force: bool = False) -> list` | Write ``template`` into the directory ``path``; returns the files written (relative, sorted). |
| `DEFAULT_TEMPLATE` | `DEFAULT_TEMPLATE` | constant: `'classifier'` |
| `project_names` | `project_names(name: str) -> dict` | ``{"project", "package", "title"}`` derived from a project name such as ``My-Search``. |
| `ScaffoldError` | `ScaffoldError(/, *args, **kwargs)` | A project could not be created (unknown template, bad name, non-empty target directory). |
| `template_files` | `template_files(template: str) -> list` | The paths a template writes, with tokens left in (``src/__PACKAGE__/train.py``, ...). |
| `TEMPLATES` | `TEMPLATES` |  |
| `templates` | `templates() -> dict` | ``{name: description}`` of the available templates. |

## axyvora.optim

Optimizers.

| Name | Signature | Summary |
|---|---|---|
| `Adadelta` | `Adadelta(params: Iterable[Any], lr: float = 1.0, rho: float = 0.9, eps: float = 1e-06, weight_decay: float = 0.0) -...)` | Base class: holds ``param_groups`` (lists of params + hyper-parameters) and per-parameter ``state``.  Sub-classes implement :meth:`_update`. |
| `Adagrad` | `Adagrad(params: Iterable[Any], lr: float = 0.01, lr_decay: float = 0.0, weight_decay: float = 0.0, initial_accumul...)` | Base class: holds ``param_groups`` (lists of params + hyper-parameters) and per-parameter ``state``.  Sub-classes implement :meth:`_update`. |
| `Adam` | `Adam(params: Iterable[Any], lr: float = 0.001, betas: tuple = (0.9, 0.999), eps: float = 1e-08, weight_decay: f...)` | Adam (Kingma & Ba, 2015) with optional AMSGrad and L2 weight decay. |
| `Adamax` | `Adamax(params: Iterable[Any], lr: float = 0.002, betas: tuple = (0.9, 0.999), eps: float = 1e-08, weight_decay: f...)` | Base class: holds ``param_groups`` (lists of params + hyper-parameters) and per-parameter ``state``.  Sub-classes implement :meth:`_update`. |
| `AdamW` | `AdamW(params: Iterable[Any], lr: float = 0.001, betas: tuple = (0.9, 0.999), eps: float = 1e-08, weight_decay: f...)` | Adam with decoupled weight decay (Loshchilov & Hutter, 2019). |
| `LBFGS` | `LBFGS(params: Iterable[Any], lr: float = 1.0, max_iter: int = 20, max_eval: Optional[int] = None, tolerance_grad...)` | Limited-memory BFGS. Requires a ``closure`` that re-computes the loss:: |
| `Lion` | `Lion(params: Iterable[Any], lr: float = 0.0001, betas: tuple = (0.9, 0.99), weight_decay: float = 0.0) -> None` | EvoLved Sign Momentum (Chen et al., 2023): memory-light, sign-based updates. |
| `NAdam` | `NAdam(params: Iterable[Any], lr: float = 0.002, betas: tuple = (0.9, 0.999), eps: float = 1e-08, weight_decay: f...)` | Adam with Nesterov momentum and momentum decay (PyTorch's formulation). |
| `Optimizer` | `Optimizer(params: ParamsT, defaults: dict) -> None` | Base class: holds ``param_groups`` (lists of params + hyper-parameters) and per-parameter ``state``.  Sub-classes implement :meth:`_update`. |
| `RAdam` | `RAdam(params: Iterable[Any], lr: float = 0.001, betas: tuple = (0.9, 0.999), eps: float = 1e-08, weight_decay: f...)` | Rectified Adam (Liu et al., 2020). |
| `RMSprop` | `RMSprop(params: Iterable[Any], lr: float = 0.01, alpha: float = 0.99, eps: float = 1e-08, weight_decay: float = 0....)` | Base class: holds ``param_groups`` (lists of params + hyper-parameters) and per-parameter ``state``.  Sub-classes implement :meth:`_update`. |
| `SGD` | `SGD(params: Iterable[Any], lr: float = 0.001, momentum: float = 0.0, dampening: float = 0.0, weight_decay: flo...)` | Stochastic gradient descent with optional (Nesterov) momentum and weight decay. |

## axyvora.optim.lr_scheduler

Learning-rate schedulers.

| Name | Signature | Summary |
|---|---|---|
| `CosineAnnealingLR` | `CosineAnnealingLR(optimizer: Optimizer, T_max: int, eta_min: float = 0.0, last_epoch: int = -1) -> None` | Base class. ``step()`` advances ``last_epoch`` and writes ``group['lr']``. |
| `ExponentialLR` | `ExponentialLR(optimizer: Optimizer, gamma: float, last_epoch: int = -1) -> None` | Base class. ``step()`` advances ``last_epoch`` and writes ``group['lr']``. |
| `LambdaLR` | `LambdaLR(optimizer: Optimizer, lr_lambda: Union[Callable, Sequence[Callable]], last_epoch: int = -1) -> None` | Base class. ``step()`` advances ``last_epoch`` and writes ``group['lr']``. |
| `LinearLR` | `LinearLR(optimizer: Optimizer, start_factor: float = 0.3333333333333333, end_factor: float = 1.0, total_iters: int ...)` | Base class. ``step()`` advances ``last_epoch`` and writes ``group['lr']``. |
| `LRScheduler` | `LRScheduler(optimizer: Optimizer, last_epoch: int = -1) -> None` | Base class. ``step()`` advances ``last_epoch`` and writes ``group['lr']``. |
| `MultiStepLR` | `MultiStepLR(optimizer: Optimizer, milestones: Sequence[int], gamma: float = 0.1, last_epoch: int = -1) -> None` | Base class. ``step()`` advances ``last_epoch`` and writes ``group['lr']``. |
| `OneCycleLR` | `OneCycleLR(optimizer: Optimizer, max_lr: Union[float, Sequence[float]], total_steps: int, pct_start: float = 0.3, ann...)` | 1cycle policy (Smith & Topin, 2018); call ``step()`` every batch. |
| `PolynomialLR` | `PolynomialLR(optimizer: Optimizer, total_iters: int = 5, power: float = 1.0, last_epoch: int = -1) -> None` | Base class. ``step()`` advances ``last_epoch`` and writes ``group['lr']``. |
| `ReduceLROnPlateau` | `ReduceLROnPlateau(optimizer: Optimizer, mode: str = min, factor: float = 0.1, patience: int = 10, threshold: float = 0.0001,...)` | Reduce the LR by ``factor`` when ``metric`` stops improving for ``patience`` epochs. |
| `StepLR` | `StepLR(optimizer: Optimizer, step_size: int, gamma: float = 0.1, last_epoch: int = -1) -> None` | Base class. ``step()`` advances ``last_epoch`` and writes ``group['lr']``. |
| `WarmupCosineLR` | `WarmupCosineLR(optimizer: Optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.0, last_epoch: int = -1...)` | Linear warm-up for ``warmup_steps`` then cosine decay to ``min_lr_ratio * lr`` (the standard transformer / LLM schedule; call ``step()`` every batch). |

## axyvora.optim.functional

Optax-style functional optimizers.

| Name | Signature | Summary |
|---|---|---|
| `adam` | `adam(learning_rate: Schedule, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-08, weight_decay: float = 0.0...)` | Adam; with ``weight_decay > 0`` this is AdamW (decoupled decay). |
| `adamw` | `adamw(learning_rate: Schedule, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-08, weight_decay: float = 0.0...)` |  |
| `add_decayed_weights` | `add_decayed_weights(weight_decay: float) -> GradientTransformation` |  |
| `apply_updates` | `apply_updates(params: Any, updates: Any) -> Any` | ``params + updates`` leaf-wise. |
| `chain` | `chain(*transforms: GradientTransformation) -> GradientTransformation` |  |
| `clip_by_global_norm` | `clip_by_global_norm(max_norm: float) -> GradientTransformation` |  |
| `constant_schedule` | `constant_schedule(value: float) -> Callable[[Tensor], float]` |  |
| `cosine_decay_schedule` | `cosine_decay_schedule(init_value: float, decay_steps: int, alpha: float = 0.0) -> Callable[[Tensor], Tensor]` |  |
| `exponential_decay` | `exponential_decay(init_value: float, decay_rate: float, transition_steps: int) -> Callable[[Tensor], Tensor]` |  |
| `global_norm` | `global_norm(tree: Any) -> Tensor` |  |
| `GradientTransformation` | `GradientTransformation(/, *args, **kwargs)` | GradientTransformation(init, update) |
| `lion` | `lion(learning_rate: Schedule, b1: float = 0.9, b2: float = 0.99, weight_decay: float = 0.0) -> GradientTransfor...)` |  |
| `rmsprop` | `rmsprop(learning_rate: Schedule, decay: float = 0.9, eps: float = 1e-08) -> GradientTransformation` |  |
| `scale` | `scale(step_size: float) -> GradientTransformation` |  |
| `scale_by_schedule` | `scale_by_schedule(schedule: Callable[[Tensor], Any]) -> GradientTransformation` |  |
| `sgd` | `sgd(learning_rate: Schedule, momentum: float = 0.0, nesterov: bool = False) -> GradientTransformation` |  |
| `warmup_cosine_decay_schedule` | `warmup_cosine_decay_schedule(init_value: float, peak_value: float, warmup_steps: int, decay_steps: int, end_value: float = 0.0) -> Call...)` |  |

## axyvora.optim.swa_utils

Weight averaging: EMA, SWA, BatchNorm update.

| Name | Signature | Summary |
|---|---|---|
| `AveragedModel` | `AveragedModel(model: Module, avg_fn: Optional[AvgFn] = None, multi_avg_fn: Optional[Callable] = None, use_buffers: bool ...)` | A copy of ``model`` whose parameters are a running average of ``model``'s. |
| `get_ema_avg_fn` | `get_ema_avg_fn(decay: float = 0.999) -> AvgFn` | ``avg = decay * avg + (1 - decay) * new`` for one array. |
| `get_ema_multi_avg_fn` | `get_ema_multi_avg_fn(decay: float = 0.999) -> Callable[[list, list, int], None]` | In-place EMA over lists of arrays (the fast path used by :class:`AveragedModel`). |
| `get_swa_avg_fn` | `get_swa_avg_fn() -> AvgFn` | Equal-weight running mean: ``avg + (new - avg) / (n + 1)``. |
| `get_swa_multi_avg_fn` | `get_swa_multi_avg_fn() -> Callable[[list, list, int], None]` |  |
| `SWALR` | `SWALR(optimizer: Optimizer, swa_lr: Any, anneal_epochs: int = 10, anneal_strategy: str = cos, last_epoch: int = ...)` | Anneal each group's learning rate to ``swa_lr`` over ``anneal_epochs``, then hold it. |
| `update_bn` | `update_bn(loader: Iterable, model: Module, device: Any = None) -> None` | Recompute BatchNorm running statistics with one pass over ``loader``. |

## axyvora.data

Datasets, loaders, tokenizers.

| Name | Signature | Summary |
|---|---|---|
| `AUTOTUNE` | `AUTOTUNE` | constant: `-1` |
| `BatchSampler` | `BatchSampler(sampler: Iterable[int], batch_size: int, drop_last: bool) -> None` |  |
| `BPETokenizer` | `BPETokenizer(merges: Sequence[Sequence[int]] = (), special_tokens: Sequence[str] = ()) -> None` | Byte-level byte-pair encoding: lossless on any UTF-8 text, no unknown tokens. |
| `CharTokenizer` | `CharTokenizer(chars: Iterable[str], special_tokens: Sequence[str] = (<pad>, <unk>)) -> None` | One id per character. ``unk`` characters map to ``<unk>`` (if present). |
| `ConcatDataset` | `ConcatDataset(datasets: Iterable[Dataset]) -> None` | Map-style dataset: implement ``__getitem__`` and ``__len__``. |
| `DataLoader` | `DataLoader(dataset: Any, batch_size: Optional[int] = 1, shuffle: bool = False, sampler: Optional[Sampler] = None, bat...)` | Iterate over a dataset in (shuffled) mini-batches. |
| `Dataset` | `Dataset(/, *args, **kwargs)` | Map-style dataset: implement ``__getitem__`` and ``__len__``. |
| `default_collate` | `default_collate(batch: Any) -> Any` | Stack a list of samples into batched tensors (recursing into tuples/dicts). |
| `get_worker_info` | `get_worker_info() -> Optional[WorkerInfo]` | Information about the current data-loading worker process (``None`` in the main process). |
| `IterableDataset` | `IterableDataset(/, *args, **kwargs)` | Stream-style dataset: implement ``__iter__``. |
| `load_tokenizer` | `load_tokenizer(path: str) -> Any` | Load a tokenizer saved with ``.save(path)``. |
| `pad_sequences` | `pad_sequences(sequences: Sequence[Sequence[int]], max_len: Optional[int] = None, value: int = 0, padding: str = post, tr...)` | Pad / truncate variable-length id lists into a ``(N, max_len)`` array. |
| `Pipeline` | `Pipeline(make_iter: Callable[[], Iterator[Any]], cardinality: int = -2, name: str = source)` | A lazily evaluated sequence of elements, built from a source and chained transformations. |
| `random_split` | `random_split(dataset: Dataset, lengths: Sequence[Union[int, float]], seed: Optional[int] = None) -> list[Subset]` | Split into non-overlapping subsets; ``lengths`` may be counts or fractions. |
| `RandomSampler` | `RandomSampler(data_source: Any, replacement: bool = False, num_samples: Optional[int] = None, seed: Optional[int] = None...)` |  |
| `Sampler` | `Sampler(/, *args, **kwargs)` |  |
| `SequentialSampler` | `SequentialSampler(data_source: Any) -> None` |  |
| `ShardedDataset` | `ShardedDataset(shards: Union[str, Sequence[str]], reader: Optional[Callable[[str], Iterator[Any]]] = None, shuffle_shards...)` | Stream samples from shard files (see module docstring). |
| `StreamingDataset` | `StreamingDataset(source: Callable[[], Iterable[Any]], transform: Optional[Callable] = None, shuffle_buffer: int = 0, seed: ...)` | A re-iterable stream with worker/rank splitting, shuffle buffer and transform. |
| `Subset` | `Subset(dataset: Dataset, indices: Sequence[int]) -> None` | Map-style dataset: implement ``__getitem__`` and ``__len__``. |
| `SubsetRandomSampler` | `SubsetRandomSampler(indices: Sequence[int]) -> None` |  |
| `TensorDataset` | `TensorDataset(*arrays: Any) -> None` | Dataset wrapping arrays/tensors that share their first dimension. |
| `WeightedRandomSampler` | `WeightedRandomSampler(weights: Sequence[float], num_samples: int, replacement: bool = True) -> None` | Sample indices with probability proportional to ``weights`` (class balancing). |
| `WordTokenizer` | `WordTokenizer(vocab: Sequence[str], lower: bool = True) -> None` | Regex word tokenizer with a frequency-limited vocabulary. |
| `WorkerError` | `WorkerError(/, *args, **kwargs)` | An exception raised inside a worker, re-raised in the main process with the worker's traceback. |
| `write_shards` | `write_shards(data: Union[Sequence[np.ndarray], Sequence[dict], np.ndarray], directory: str, samples_per_shard: int, pre...)` | Write ``data`` as shards; returns the file paths. |

## axyvora.train

Trainer and callbacks.

| Name | Signature | Summary |
|---|---|---|
| `Callback` | `Callback(/, *args, **kwargs)` | Override any hook. ``trainer.stop_training = True`` ends training early. |
| `CSVLogger` | `CSVLogger(filename: str, append: bool = False) -> None` | Override any hook. ``trainer.stop_training = True`` ends training early. |
| `EarlyStopping` | `EarlyStopping(monitor: str = val_loss, patience: int = 5, mode: str = auto, min_delta: float = 0.0, restore_best_weights...)` | Override any hook. ``trainer.stop_training = True`` ends training early. |
| `History` | `History() -> None` | Override any hook. ``trainer.stop_training = True`` ends training early. |
| `LambdaCallback` | `LambdaCallback(on_epoch_end: Optional[Callable] = None, on_batch_end: Optional[Callable] = None) -> None` | Override any hook. ``trainer.stop_training = True`` ends training early. |
| `ModelCheckpoint` | `ModelCheckpoint(filepath: str, monitor: str = val_loss, mode: str = auto, save_best_only: bool = True, save_optimizer: boo...)` | Save the model (optionally with optimizer state) when ``monitor`` improves. |
| `TerminateOnNaN` | `TerminateOnNaN(/, *args, **kwargs)` | Override any hook. ``trainer.stop_training = True`` ends training early. |
| `Trainer` | `Trainer(model: Any, optimizer: Any = None, loss_fn: Optional[Callable] = None, metrics: Optional[Union[Sequence[st...)` | A batteries-included supervised training loop. |
| `TrainingCheckpoint` | `TrainingCheckpoint(path: str, every_n_epochs: int = 1) -> None` | Save the full training state (``Trainer.save``) every ``every_n_epochs`` for crash recovery. |
| `WeightAveraging` | `WeightAveraging(mode: str = ema, decay: float = 0.999, start_epoch: int = 0, apply_at_end: bool = True, bn_data: Any = Non...)` | Keep an average of the weights during training: EMA (``mode="ema"``) or SWA (``mode="swa"``). |

## axyvora.tune

Hyperparameter search: grid, random, TPE, evolution, ASHA, parallel trials.

| Name | Signature | Summary |
|---|---|---|
| `ASHA` | `ASHA(min_steps: int = 1, reduction_factor: int = 3, max_steps: Optional[int] = None) -> None` | Asynchronous successive halving: prune trials not in the top ``1/eta`` at each rung. |
| `choice` | `choice(values: Sequence[Any]) -> Domain` | One of ``values`` (categorical). |
| `EvolutionSampler` | `EvolutionSampler(population: int = 20, sample_size: int = 5, mutation_scale: float = 0.1) -> None` | Regularized evolution (Real et al. 2019, "aging evolution"), the strategy behind AmoebaNet. |
| `grid` | `grid(values: Sequence[Any]) -> Domain` | Like :func:`choice`; the grid sampler tries every value. |
| `GridSampler` | `GridSampler(domains: dict[str, Domain]) -> None` | Every combination of the categorical (``choice`` / ``grid`` / list) parameters, in order. |
| `loguniform` | `loguniform(low: float, high: float) -> Domain` | Float whose logarithm is uniform in ``[log low, log high]`` (learning rates, weight decay). |
| `MedianStopping` | `MedianStopping(warmup_steps: int = 0, min_trials: int = 3) -> None` | Prune a trial whose value at a step is worse than the median of other trials at that step. |
| `randint` | `randint(low: int, high: int) -> Domain` | Integer in ``[low, high)``. |
| `RandomSampler` | `RandomSampler(/, *args, **kwargs)` |  |
| `run` | `run(objective: Callable[[Trial], Union[float, dict]], space: dict, num_samples: int = 20, *, mode: str = min, ...)` | Search ``space`` for the parameters that minimise (``mode="min"``) or maximise ``objective``. |
| `Study` | `Study(domains: dict[str, Domain], mode: str, metric: str, scheduler: Any) -> None` | The results of a search: ``trials``, ``best_trial``, ``best_params``, ``best_value``. |
| `TPESampler` | `TPESampler(n_startup: int = 10, gamma: float = 0.25, n_candidates: int = 24) -> None` | Tree-structured Parzen Estimator with independent per-parameter densities. |
| `Trial` | `Trial(number: int, params: dict, study: "Study", seed: Optional[int]) -> None` | One evaluation of the objective: ``trial.params``, ``trial.report(value, step)``. |
| `TrialPruned` | `TrialPruned(/, *args, **kwargs)` | Raised by :meth:`Trial.report` when the scheduler stops the trial. |
| `uniform` | `uniform(low: float, high: float) -> Domain` | Float uniformly distributed in ``[low, high]``. |

## axyvora.distill

Knowledge distillation: logit and feature losses, Distiller.

| Name | Signature | Summary |
|---|---|---|
| `DistillationTrainer` | `DistillationTrainer(distiller: Distiller, optimizer: Any, **kwargs: Any) -> None` | A :class:`~axyvora.train.Trainer` whose loss is :meth:`Distiller.loss` (metrics use the student). |
| `Distiller` | `Distiller(student: Module, teacher: Module, temperature: float = 4.0, alpha: float = 0.5, hard_loss: Optional[Callab...)` | Wraps ``student`` + frozen ``teacher``; ``forward`` returns the student's output. |
| `feature_loss` | `feature_loss(student_feat: Tensor, teacher_feat: Tensor, projector: Optional[Callable] = None) -> Tensor` |  |
| `kd_loss` | `kd_loss(student_logits: Tensor, teacher_logits: Tensor, temperature: float = 4.0) -> Tensor` | ``T^2 * KL(teacher \|\| student)`` on temperature-softened distributions (mean over the batch). |

## axyvora.prune

Pruning: magnitude, N:M, gradual, structured channel pruning.

| Name | Signature | Summary |
|---|---|---|
| `GradualPruning` | `GradualPruning(target: float, start_epoch: int = 0, end_epoch: int = 10, scope: str = global, every_n_steps: int = 50) ->...)` | Raise sparsity along ``s_t = target * (1 - (1 - t)^3)`` between ``start_epoch`` and ``end_epoch``. |
| `magnitude` | `magnitude(model: Module, amount: float, scope: str = layer, params: Optional[Iterable] = None) -> PruningMasks` | Mask the ``amount`` fraction of weights with the smallest magnitude (``scope``: layer / global). |
| `n_m_sparsity` | `n_m_sparsity(model: Module, n: int = 2, m: int = 4, params: Optional[Iterable] = None) -> PruningMasks` | Keep the ``n`` largest-magnitude weights in every group of ``m`` along the input axis. |
| `prunable_parameters` | `prunable_parameters(model: Module, types: Sequence[type] = (<class axyvora.nn.modules.layers.Linear>, <class axyvora.nn.module...)` | ``(name, weight)`` of every ``Linear`` / ``Conv2d`` weight in ``model``. |
| `prune_channels` | `prune_channels(model: Sequential, amount: float, example_input: Any = None, exclude_last: bool = True, round_to: int = 1)...)` | A copy of ``model`` with ``amount`` of the neurons / channels of each prunable layer removed. |
| `PruningMasks` | `PruningMasks(masks: dict[str, tuple[Parameter, np.ndarray]]) -> None` | Binary masks for some parameters; :meth:`apply` zeroes the pruned weights (and their gradients). |
| `sparsity_report` | `sparsity_report(model: Module) -> dict` | Fraction of exactly-zero weights per prunable tensor and overall. |

## axyvora.nas

Neural architecture search: constrained search, one-shot supernets.

| Name | Signature | Summary |
|---|---|---|
| `count_parameters` | `count_parameters(model: Module) -> int` |  |
| `ElasticMLP` | `ElasticMLP(in_features: int, out_features: int, max_width: int = 256, max_depth: int = 4, width_choices: Optional[Seq...)` | An MLP supernet with elastic depth (1..``max_depth`` hidden layers) and per-layer width. |
| `measure_latency` | `measure_latency(model: Module, example_input: Any, repeat: int = 20) -> float` | Median forward latency in milliseconds (eval mode, no grad). |
| `NASResult` | `NASResult(study: Any) -> None` | NASResult(study: 'Any') |
| `search` | `search(build: Callable[[dict], Module], space: dict, train_and_eval: Callable[[Module, Any], Any], num_samples: i...)` | Search architectures (see module docstring). ``strategy``: evolution, tpe, random or grid. |
| `search_subnets` | `search_subnets(supernet: ElasticMLP, evaluate: Callable[[Callable], float], num_samples: int = 100, max_params: Optional[...)` | Regularized evolution over sub-network configs, scored by ``evaluate(forward_fn) -> score``. |
| `train_supernet` | `train_supernet(supernet: ElasticMLP, data: Any, epochs: int = 10, lr: float = 0.002, batch_size: int = 64, n_random: int ...)` | Train with the sandwich rule: each batch updates the largest, the smallest and ``n_random`` sampled sub-networks (gradients accumulated), so every sub-network gets well-trained shared weights. |

## axyvora.gnn

Graph neural networks: GCN, GraphSAGE, GAT, pooling.

| Name | Signature | Summary |
|---|---|---|
| `add_self_loops` | `add_self_loops(edge_index: np.ndarray, num_nodes: int, edge_weight: Optional[np.ndarray] = None, fill: float = 1.0) -> tu...)` | One self-loop per node, with weight ``fill``; a weighted loop that is already there keeps its weight. |
| `batch_graphs` | `batch_graphs(graphs: Sequence[Graph]) -> Graph` | Disjoint union of several graphs; ``batch[i]`` is the graph of node ``i``. |
| `GATConv` | `GATConv(in_features: int, out_features: int, heads: int = 1, concat: bool = True, negative_slope: float = 0.2, sel...)` | Base class for all neural-network modules. |
| `gcn_norm` | `gcn_norm(g: Graph, self_loops: bool = True, dtype: Any = <class numpy.float32>) -> _sp.SparseTensor` | ``D^-1/2 (A [+ I]) D^-1/2`` as a sparse matrix (target rows, source columns); cached on the graph. |
| `GCNConv` | `GCNConv(in_features: int, out_features: int, bias: bool = True, self_loops: bool = True) -> None` | Base class for all neural-network modules. |
| `global_add_pool` | `global_add_pool(x: Tensor, batch: Optional[np.ndarray] = None, num_graphs: Optional[int] = None) -> Tensor` |  |
| `global_max_pool` | `global_max_pool(x: Tensor, batch: Optional[np.ndarray] = None, num_graphs: Optional[int] = None) -> Tensor` |  |
| `global_mean_pool` | `global_mean_pool(x: Tensor, batch: Optional[np.ndarray] = None, num_graphs: Optional[int] = None) -> Tensor` |  |
| `Graph` | `Graph(edge_index: np.ndarray, num_nodes: int, x: Any = None, y: Any = None, edge_weight: Optional[np.ndarray] = ...)` | Graph(edge_index: 'np.ndarray', num_nodes: 'int', x: 'Any' = None, y: 'Any' = None, edge_weight: 'Optional[np.ndarray]' = None, batch: 'Optional[np.ndarray]' = None, num_graphs: 'int' = 1) |
| `SAGEConv` | `SAGEConv(in_features: int, out_features: int, aggr: str = mean, root_weight: bool = True) -> None` | Base class for all neural-network modules. |
| `segment_softmax` | `segment_softmax(scores: Tensor, index: np.ndarray, n: int) -> Tensor` | Softmax of ``scores`` (``(E, ...)``) over entries that share the same ``index`` (``(E,)``). |
| `stochastic_block_model` | `stochastic_block_model(sizes: Sequence[int], p_in: float, p_out: float, n_features: int = 16, feature_noise: float = 1.0, seed: O...)` | A planted-partition graph: dense within blocks, sparse between; labels = blocks. |
| `to_undirected` | `to_undirected(edge_index: np.ndarray) -> np.ndarray` | Add reversed edges and drop duplicates. |

## axyvora.timeseries

Time-series forecasting: baselines, DLinear, N-BEATS, backtesting.

| Name | Signature | Summary |
|---|---|---|
| `backtest` | `backtest(forecast_fn: Callable[[np.ndarray], np.ndarray], series: Any, input_len: int, horizon: int, n_windows: int...)` | Rolling-origin evaluation of ``forecast_fn(history) -> (horizon,)`` on the end of ``series``. |
| `BacktestReport` | `BacktestReport(metrics: dict, per_window: list = <factory>) -> None` | BacktestReport(metrics: 'dict', per_window: 'list' = <factory>) |
| `DLinear` | `DLinear(input_len: int, horizon: int, kernel_size: int = 25) -> None` | Base class for all neural-network modules. |
| `HoltWinters` | `HoltWinters(season: Optional[int] = None, grid: int = 6, *, trend: bool = True, damped: bool = False) -> None` | Additive Holt-Winters exponential smoothing: level, optional (damped) trend, optional season. |
| `mae` | `mae(y: Any, p: Any) -> float` |  |
| `make_windows` | `make_windows(series: Any, input_len: int, horizon: int, stride: int = 1) -> tuple[np.ndarray, np.ndarray]` | Sliding ``(inputs, targets)`` pairs from a ``(T,)`` or ``(T, C)`` series. |
| `mape` | `mape(y: Any, p: Any, eps: float = 1e-08) -> float` |  |
| `mase` | `mase(y: Any, p: Any, y_train: Any, season: int = 1) -> float` | MAE scaled by the in-sample MAE of the seasonal naive forecast (< 1 beats it). |
| `naive_forecast` | `naive_forecast(history: np.ndarray, horizon: int) -> np.ndarray` |  |
| `NBeats` | `NBeats(input_len: int, horizon: int, n_blocks: int = 3, width: int = 256, layers: int = 4, normalize: bool = True...)` | Base class for all neural-network modules. |
| `rmse` | `rmse(y: Any, p: Any) -> float` |  |
| `seasonal_mean_forecast` | `seasonal_mean_forecast(history: np.ndarray, horizon: int, season: int, cycles: int = 4) -> np.ndarray` | The mean of the same seasonal position over the last ``cycles`` seasons (for daily retail data: the average of the same weekday over the last ``cycles`` weeks). Less noisy than the seasonal naive forecast and often hard to beat; ``cycles`` is capped by the history available. |
| `seasonal_naive_forecast` | `seasonal_naive_forecast(history: np.ndarray, horizon: int, season: int) -> np.ndarray` |  |
| `smape` | `smape(y: Any, p: Any) -> float` |  |

## axyvora.online

Online learning: drift detection, streaming learners, prequential evaluation.

| Name | Signature | Summary |
|---|---|---|
| `ADWIN` | `ADWIN(delta: float = 0.002, max_window: int = 5000, min_window: int = 32, clock: int = 16, direction: str = both...)` | Adaptive windowing drift detector over a stream of real values in ``[0, 1]`` (e.g. 0/1 errors). |
| `OnlineLearner` | `OnlineLearner(model: Any, optimizer: Any, loss_fn: Callable, replay_size: int = 0, batch_size: int = 16, detector: Any =...)` | Incremental training of a neural model on a stream (see module docstring). |
| `OnlineStandardScaler` | `OnlineStandardScaler(eps: float = 1e-08) -> None` |  |
| `PageHinkley` | `PageHinkley(delta: float = 0.005, threshold: float = 50.0, alpha: float = 0.9999, min_samples: int = 30)` | Page-Hinkley test for an increase in the mean (``threshold`` λ, tolerance ``delta``). |
| `prequential` | `prequential(learner: OnlineLearner, stream: Iterable, metric: str = accuracy, window: int = 200) -> dict` | Test-then-train evaluation: each example is predicted before it is learned. |
| `RunningStats` | `RunningStats() -> None` | Welford's streaming mean and variance (per feature). |

## axyvora.rl

Reinforcement learning: environments, replay buffer, DQN, PPO.

| Name | Signature | Summary |
|---|---|---|
| `CartPole` | `CartPole(max_steps: int = 500, seed: Optional[int] = None) -> None` | Cart-pole balancing (Gymnasium ``CartPole-v1`` dynamics and termination). |
| `DQN` | `DQN(obs_dim: int, n_actions: int, hidden: Sequence[int] = (128, 128), lr: float = 0.0005, gamma: float = 0.99,...)` |  |
| `evaluate` | `evaluate(env: Any, policy: Callable[[np.ndarray], int], episodes: int = 10, seed: int = 1000) -> float` | Mean undiscounted return of ``policy`` (greedy) over ``episodes``. |
| `GridWorld` | `GridWorld(size: int = 5, walls: Sequence[tuple[int, int]] = (), max_steps: int = 100, seed: Optional[int] = None) ->...)` | ``size x size`` grid, start top-left, goal bottom-right, optional walls; reward -0.01 per step, +1 at goal. |
| `mlp` | `mlp(sizes: Sequence[int], activation: Callable[[], Module] = <class axyvora.nn.modules.layers.Tanh>, out_gain:...)` |  |
| `PPO` | `PPO(obs_dim: int, n_actions: int, hidden: Sequence[int] = (64, 64), lr: float = 0.0003, gamma: float = 0.99, g...)` |  |
| `ReplayBuffer` | `ReplayBuffer(capacity: int, obs_dim: int, seed: Optional[int] = None) -> None` | Fixed-size ring buffer of ``(obs, action, reward, next_obs, done)`` transitions. |
| `SyncVectorEnv` | `SyncVectorEnv(env_fns: Sequence[Callable[[], Any]]) -> None` | ``n`` environments stepped together; finished ones reset automatically (Gymnasium autoreset). |

## axyvora.federated

Federated (FedAvg/FedProx, secure aggregation, DP) and split learning.

| Name | Signature | Summary |
|---|---|---|
| `Client` | `Client(client_id: int, data: tuple, byzantine: bool = False) -> None` | A data holder. ``data`` is an ``(x, y)`` tuple of arrays; ``byzantine`` clients send garbage (for tests). |
| `FederatedServer` | `FederatedServer(model_fn: Callable[[], Any], aggregator: str = fedavg, mu: float = 0.01, trim_fraction: float = 0.2, loss_...)` |  |
| `pack` | `pack(arrays: dict[str, np.ndarray]) -> bytes` | Serialise named arrays (the wire format: ``.npz`` without pickle). |
| `pairwise_masks` | `pairwise_masks(client_ids: Sequence[int], shapes: dict[str, tuple], round_seed: int, scale: float = 1.0) -> dict[int, dic...)` | Masks that cancel in the sum: client ``i`` adds ``m_ij`` for ``j > i`` and subtracts ``m_ji`` for ``j < i``. |
| `SplitClient` | `SplitClient(model: Any, optimizer: Any) -> None` | The data owner's half of a split model: computes and sends cut-layer activations. |
| `SplitServer` | `SplitServer(model: Any, optimizer: Any, loss_fn: Callable) -> None` | The server's half: finishes the forward pass, computes the loss, returns the activation gradient. |
| `unpack` | `unpack(data: bytes) -> dict[str, np.ndarray]` |  |

## axyvora.multimodal

Vision Transformer, text encoder, CLIP.

| Name | Signature | Summary |
|---|---|---|
| `char_tokenize` | `char_tokenize(texts: list, max_len: int) -> np.ndarray` | Byte-level ids (1..256; 0 = padding), padded / truncated to ``max_len`` (for small experiments). |
| `CLIP` | `CLIP(image_encoder: Module, text_encoder: Module, embed_dim: int = 64, image_dim: Optional[int] = None, text_di...)` | Base class for all neural-network modules. |
| `clip_loss` | `clip_loss(image_emb: Tensor, text_emb: Tensor, logit_scale: Any = 14.285714285714285) -> Tensor` | Symmetric InfoNCE: matched image-text pairs on the diagonal are the positives. |
| `PatchEmbed` | `PatchEmbed(img_size: int, patch_size: int, in_channels: int, dim: int) -> None` | Base class for all neural-network modules. |
| `TextEncoder` | `TextEncoder(vocab_size: int, dim: int = 128, depth: int = 2, heads: int = 4, max_len: int = 64, mlp_ratio: float = 2.0...)` | Base class for all neural-network modules. |
| `VisionTransformer` | `VisionTransformer(img_size: int = 32, patch_size: int = 4, in_channels: int = 3, dim: int = 128, depth: int = 4, heads: int ...)` | Base class for all neural-network modules. |

## axyvora.quantum

Quantum machine learning: circuits, hybrid layers, VQE, QAOA, kernels, noise.

| Name | Signature | Summary |
|---|---|---|
| `Angle` | `Angle(terms: dict) -> None` | A gate angle: a polynomial in the entries of :class:`Param` s, such as ``2 * w[0] + 1`` or ``x[0] * x[1]``. |
| `angle_encoding` | `angle_encoding(qc: Circuit, x: Any, rotation: str = y) -> Circuit` | One rotation per qubit, with the features as angles. |
| `Circuit` | `Circuit(n_qubits: int) -> None` | A quantum circuit on ``n_qubits`` qubits, all starting in ``\|0>``. |
| `CircuitError` | `CircuitError(/, *args, **kwargs)` | A circuit, observable or program is invalid. |
| `CircuitFunction` | `CircuitFunction(circuit: Circuit, measure: str, squeeze: bool, shots: Optional[int], seed: Optional[int], initial_state: b...)` | A circuit with a measurement: call it with one tensor per parameter (by name, or in order). |
| `classical_shadow` | `classical_shadow(circuit: Circuit, snapshots: int = 1000, seed: Optional[int] = None, **params: Any) -> ClassicalShadow` | Measure every qubit of ``circuit`` in a random basis, ``snapshots`` times (Huang, Kueng and Preskill 2020). |
| `ClassicalShadow` | `ClassicalShadow(bases: np.ndarray, bits: np.ndarray) -> None` | Measurements of one circuit in random bases, from which any observable can be estimated afterwards. |
| `entanglement_entropy` | `entanglement_entropy(state: Any, wires: Sequence[int]) -> float` | The von Neumann entropy, in bits, of the qubits ``wires``. |
| `fidelity` | `fidelity(a: Any, b: Any) -> float` | How alike two states are, from 0 to 1: ``\|<a\|b>\|**2``, and Uhlmann's fidelity for density matrices. |
| `fold` | `fold(circuit: Circuit, scale: int) -> Circuit` | The same computation with ``scale`` (odd) times as many gates: ``C (C^-1 C) (C^-1 C) ...``. |
| `gradient_variance` | `gradient_variance(function: CircuitFunction, samples: int = 200, seed: Optional[int] = None, **fixed: Any) -> dict` | The variance of every angle's gradient over random parameters: a test for barren plateaus. |
| `I` | `I(qubit: int = 0) -> Observable` | The identity (``qubit`` is accepted for symmetry and has no effect). |
| `kernel_matrix` | `kernel_matrix(feature_map: Circuit, a: Any, b: Any = None) -> np.ndarray` | The fidelity kernel ``\|<phi(a_i) \| phi(b_j)>\|**2`` of a circuit with one parameter, the data point. |
| `metric_tensor` | `metric_tensor(function: CircuitFunction, **params: Any) -> np.ndarray` | The Fubini-Study metric of a noiseless circuit's state with respect to all its parameters. |
| `minimize` | `minimize(function: CircuitFunction, params: Optional[dict] = None, steps: int = 200, lr: float = 0.1, optimizer: An...)` | Minimise a circuit's (single) expectation value over all its parameters, in float64. |
| `NoiseModel` | `NoiseModel(one_qubit: float = 0.0, two_qubit: float = 0.0, amplitude_damping: float = 0.0, phase_damping: float = 0.0...)` | Errors after every gate and before measurement. |
| `Observable` | `Observable(terms: Any = ()) -> None` | A linear combination of Pauli words; build it from :func:`X`, :func:`Y`, :func:`Z` and :func:`I`. |
| `Param` | `Param(name: str, shape: Union[int, Sequence[int]] = ()) -> None` | A named array of circuit parameters: ``w = Param("w", (2, 3))``, then ``w[0, 1]`` in a gate. |
| `pauli` | `pauli(word: str, wires: Optional[Sequence[int]] = None) -> Observable` | A Pauli word from letters: ``pauli("XZ", [0, 2])``, or ``pauli("XIZ")`` for qubits 0, 1, 2. |
| `purity` | `purity(state: Any) -> float` | ``Tr(rho**2)``: 1 for a pure state, ``1 / 2**n`` for the completely mixed one. |
| `qaoa` | `qaoa(edges: Sequence[tuple], n_nodes: Optional[int] = None, layers: int = 2, shots: int = 1024, seed: Optional[...)` | MaxCut with the quantum approximate optimisation algorithm. ``edges`` are ``(a, b)`` or ``(a, b, weight)``. |
| `QuantumKernelClassifier` | `QuantumKernelClassifier(feature_map: Any = None, alpha: float = 0.01, kernel: Optional[Callable] = None) -> None` | Classification by kernel ridge regression on a quantum kernel, one output per class. |
| `QuantumLayer` | `QuantumLayer(function: CircuitFunction, input: Optional[str] = x, weights: Optional[dict] = None) -> None` | A :class:`~axyvora.quantum.CircuitFunction` as a layer. |
| `reduced_density_matrix` | `reduced_density_matrix(state: Any, wires: Sequence[int]) -> np.ndarray` | The state of the qubits ``wires`` alone, in that order: the partial trace over all others. |
| `strongly_entangling` | `strongly_entangling(qc: Circuit, w: Any) -> Circuit` | Layers of any rotation on every qubit and a ring of ``cx`` gates with growing reach (Schuld et al., Phys. Rev. A 101, 2020). ``w`` has shape ``(layers, n_qubits, 3)``. |
| `VariationalLayer` | `VariationalLayer(n_qubits: int, layers: int = 2, encoding: str = y, ansatz: str = strong, reupload: bool = False, shots: Op...)` | ``n_qubits`` features in, one ``<Z>`` per qubit out, through a trainable circuit. |
| `vqe` | `vqe(hamiltonian: Observable, ansatz: Circuit, **options: Any) -> VQEResult` | Variational quantum eigensolver: the lowest energy the ``ansatz`` reaches, an upper bound of the ground-state energy (:meth:`.Observable.ground_state` gives the exact one for small systems). Options are those of :func:`minimize`. |
| `X` | `X(qubit: int) -> Observable` | Pauli X on ``qubit``. |
| `Y` | `Y(qubit: int) -> Observable` | Pauli Y on ``qubit``. |
| `Z` | `Z(qubit: int) -> Observable` | Pauli Z on ``qubit``: +1 for ``\|0>``, -1 for ``\|1>``. |
| `zero_noise_extrapolation` | `zero_noise_extrapolation(circuit: Circuit, observables: Any, model: NoiseModel, scales: Sequence[int] = (1, 3, 5), degree: int = 2)...)` | Expectation values extrapolated to zero gate noise: a differentiable function of the parameters. |
| `zz_feature_map` | `zz_feature_map(qc: Circuit, x: Any, reps: int = 2) -> Circuit` | The feature map of Havlicek et al. (Nature 567, 2019): ``H``, phases ``2 x_i`` and ``2 (pi - x_i)(pi - x_j)`` for every pair, repeated. |

## axyvora.quantum.library

Ready-made circuits and Hamiltonians.

| Name | Signature | Summary |
|---|---|---|
| `angle_encoding` | `angle_encoding(qc: Circuit, x: Any, rotation: str = y) -> Circuit` | One rotation per qubit, with the features as angles. |
| `entangle` | `entangle(qc: Circuit, pattern: str = ring, gate: str = cx, reach: int = 1) -> Circuit` | Two-qubit gates between qubits ``reach`` apart: ``linear``, ``ring`` (closed) or ``full`` (all pairs). |
| `grover` | `grover(n_qubits: int, marked: Iterable[str], iterations: Optional[int] = None) -> Circuit` | Grover search for the ``marked`` bit strings; the default number of iterations is the best one. |
| `heisenberg` | `heisenberg(n_qubits: int, j: float = 1.0, periodic: bool = False) -> Observable` | Heisenberg chain: ``j sum (X X + Y Y + Z Z)`` over neighbours. |
| `hydrogen` | `hydrogen() -> Observable` | Molecular hydrogen at 0.735 angstrom in the STO-3G basis on 2 qubits (parity mapping), in hartree. |
| `ising` | `ising(n_qubits: int, j: float = 1.0, field: float = 1.0, periodic: bool = False) -> Observable` | Transverse-field Ising chain: ``-j sum Z_i Z_(i+1) - field sum X_i``. |
| `maxcut` | `maxcut(edges: Sequence[tuple]) -> Observable` | The size of a cut, ``sum w (1 - Z_a Z_b) / 2`` over edges ``(a, b)`` or ``(a, b, weight)``. |
| `qft` | `qft(n_qubits: int) -> Circuit` | The quantum Fourier transform: ``\|j> -> sum_k exp(2 pi i j k / 2**n) \|k> / 2**(n/2)``. |
| `real_amplitudes` | `real_amplitudes(qc: Circuit, w: Any, pattern: str = ring) -> Circuit` | ``ry`` on every qubit and entangling ``cx`` gates, once per row of ``w`` ``(layers, n_qubits)``. |
| `strongly_entangling` | `strongly_entangling(qc: Circuit, w: Any) -> Circuit` | Layers of any rotation on every qubit and a ring of ``cx`` gates with growing reach (Schuld et al., Phys. Rev. A 101, 2020). ``w`` has shape ``(layers, n_qubits, 3)``. |
| `strongly_entangling_shape` | `strongly_entangling_shape(n_qubits: int, layers: int) -> tuple` | The shape of the weights of :func:`strongly_entangling`. |
| `trotter` | `trotter(qc: Circuit, hamiltonian: Observable, time: Any, steps: int = 1, order: int = 2) -> Circuit` | Time evolution ``exp(-i H time)``, split into ``steps`` products of one rotation per term of ``H``. |
| `zz_feature_map` | `zz_feature_map(qc: Circuit, x: Any, reps: int = 2) -> Circuit` | The feature map of Havlicek et al. (Nature 567, 2019): ``H``, phases ``2 x_i`` and ``2 (pi - x_i)(pi - x_j)`` for every pair, repeated. |

## axyvora.quantum.qasm

OpenQASM export and import.

| Name | Signature | Summary |
|---|---|---|
| `dumps` | `dumps(circuit: Circuit, version: int = 2, measure: bool = True, **params: Any) -> str` | OpenQASM ``version`` 2 or 3. Version 2 needs a value for every parameter; version 3 declares those without one as ``input float``. ``measure`` adds a final measurement of every qubit. |
| `loads` | `loads(text: str) -> Circuit` | Read OpenQASM 2.0: registers, the ``qelib1.inc`` gates, ``barrier`` and final measurements. |

## axyvora.synthetic

Synthetic tabular data, SMOTE, fidelity / utility / privacy metrics.

| Name | Signature | Summary |
|---|---|---|
| `distance_to_closest_record` | `distance_to_closest_record(real: dict, synthetic: dict, max_rows: int = 2000, seed: int = 0) -> dict` | Median distance from synthetic rows to their closest real row, vs real rows' own nearest-neighbour distance (standardised features). A ratio far below 1 suggests memorised (copied) records. |
| `fidelity_report` | `fidelity_report(real: dict, synthetic: dict) -> dict` | Per-column KS (numeric) / TVD (categorical), their means, and the correlation-matrix gap. |
| `GaussianCopula` | `GaussianCopula(categorical: Optional[Sequence[str]] = None) -> None` |  |
| `ks_statistic` | `ks_statistic(a: Any, b: Any) -> float` |  |
| `smote` | `smote(X: Any, y: Any, k: int = 5, target_counts: Optional[dict] = None, seed: int = 0) -> tuple` | Oversample minority classes up to the majority count (or ``target_counts``). |
| `tstr` | `tstr(real_train: dict, synthetic: dict, real_test: dict, target: str, model_fn: Callable[[], Any]) -> dict` | Train-on-synthetic-test-on-real vs train-on-real-test-on-real accuracy (``model_fn()``: sklearn-style). |

## axyvora.deploy

Export to .axm and the inference runtime.

| Name | Signature | Summary |
|---|---|---|
| `export` | `export(model: Any, example_inputs: Any, path: Optional[str] = None, *, input_names: Optional[Sequence[str]] = Non...)` | Trace ``model`` (a Module or function) into a portable :class:`ExportedProgram`. |
| `ExportedProgram` | `ExportedProgram(graph: Graph, weights: dict[str, np.ndarray], const_names: dict[int, str], inputs: list[TensorSpec], outpu...)` | A self-contained, serialisable inference graph with its weights. |
| `ExportError` | `ExportError(/, *args, **kwargs)` | Unspecified run-time error. |
| `InferenceSession` | `InferenceSession(source: Union[str, bytes, ExportedProgram], precompute: bool = True, optimize: bool = False, passes: Optio...)` | Run an exported model: ``InferenceSession("model.axm").run(x)``. |
| `load_model` | `load_model(path: Union[str, bytes], precompute: bool = True, optimize: bool = False, **onnx_options: Any) -> Inferenc...)` | Load a model file for inference. |
| `TensorSpec` | `TensorSpec(name: str, dtype: Any, shape: Sequence[Union[int, str]]) -> None` | Name, dtype and shape (ints, or strings naming dynamic dimensions) of a graph input/output. |
| `to_cpp` | `to_cpp(model: Any, example_inputs: Any = None, path: Optional[str] = None, *, quantize: Optional[str] = None, nam...)` | A self-contained C++17 header running ``model``: no dependencies beyond the standard library. |
| `to_javascript` | `to_javascript(model: Any, example_inputs: Any = None, path: Optional[str] = None, *, quantize: Optional[str] = None, mod...)` | A dependency-free JavaScript module running ``model`` in browsers, Node, Deno and Bun. |

## axyvora.onnx

ONNX export and import.

| Name | Signature | Summary |
|---|---|---|
| `export` | `export(model: Any, example_inputs: Any = None, path: Optional[str] = None, *, input_names: Optional[Sequence[str]...)` | Export a model to ONNX and return the serialised ``ModelProto``. |
| `IR_VERSION` | `IR_VERSION` | constant: `8` |
| `load` | `load(source: Union[str, bytes, os.PathLike]) -> OnnxModel` | Import an ONNX model (path or bytes) as a differentiable :class:`OnnxModel` module. |
| `load_program` | `load_program(source: Union[str, bytes, os.PathLike], dim_sizes: Optional[dict[str, int]] = None) -> Any` | Import an ONNX model as an :class:`~axyvora.deploy.ExportedProgram` (e.g. to save it as ``.axm``). |
| `load_session` | `load_session(source: Union[str, bytes, os.PathLike], dim_sizes: Optional[dict[str, int]] = None, precompute: bool = Tru...)` | Import an ONNX model as an :class:`~axyvora.deploy.InferenceSession` (see :func:`load_program`). |
| `OnnxExportError` | `OnnxExportError(/, *args, **kwargs)` | The graph contains something that cannot be expressed in ONNX. |
| `OnnxImportError` | `OnnxImportError(/, *args, **kwargs)` | The ONNX model uses an operator or feature Axyvora cannot import. |
| `OnnxModel` | `OnnxModel(model: dict, base_dir: str = ) -> None` | An ONNX graph evaluated with Axyvora primitives (differentiable, trainable). |
| `OPSET` | `OPSET` | constant: `17` |
| `register_op` | `register_op(op_name: str) -> Callable[[Translator], Translator]` | Register an ONNX lowering for an Axyvora op (including user-defined ``Function`` subclasses). |
| `supported_onnx_ops` | `supported_onnx_ops() -> list[str]` | ONNX operator types (default domain) that :func:`load` can import. |
| `supported_ops` | `supported_ops() -> list[str]` | Names of the Axyvora ops the ONNX exporter can translate. |
| `to_model_proto` | `to_model_proto(prog: Any, *, doc_string: str = , opset: int = 17, value_info: bool = True) -> dict` | Lower an :class:`~axyvora.deploy.ExportedProgram` to an ONNX ``ModelProto`` dict. |

## axyvora.llm

LLM inference: models, KV-cache, generation, Hugging Face checkpoints.

| Name | Signature | Summary |
|---|---|---|
| `apply_repetition_penalty` | `apply_repetition_penalty(logits: np.ndarray, sequences: np.ndarray, penalty: float) -> np.ndarray` |  |
| `apply_top_k` | `apply_top_k(logits: np.ndarray, k: int) -> np.ndarray` |  |
| `apply_top_p` | `apply_top_p(logits: np.ndarray, p: float) -> np.ndarray` |  |
| `axyvora_to_hf` | `axyvora_to_hf(state: dict[str, np.ndarray], config: LLMConfig) -> dict[str, np.ndarray]` | Inverse of :func:`hf_to_axyvora` (writes names Hugging Face ``transformers`` can load). |
| `BlockAllocator` | `BlockAllocator(num_blocks: int, enable_prefix_caching: bool = True) -> None` | Reference-counted block pool with a content-addressed prefix cache (LRU eviction). |
| `ByteLevelBPETokenizer` | `ByteLevelBPETokenizer(vocab: dict[str, int], merges: Sequence[Union[str, Sequence[str]]], added_tokens: Optional[dict[str, int]]...)` | Encode/decode text exactly like Hugging Face's GPT-2 byte-level BPE tokenizers. |
| `CausalLM` | `CausalLM(config: LLMConfig) -> None` | A decoder-only language model (GPT-2 or LLaMA family, see :class:`LLMConfig`). |
| `CompletedRequest` | `CompletedRequest(request_id: Any, prompt_ids: list, output_ids: list, finish_reason: str, adapter: Optional[str], num_cache...)` | CompletedRequest(request_id: 'Any', prompt_ids: 'list', output_ids: 'list', finish_reason: 'str', adapter: 'Optional[str]', num_cached_tokens: 'int', time_to_first_token: 'float', latency: 'float') |
| `DecoderBlock` | `DecoderBlock(config: LLMConfig) -> None` | Base class for all neural-network modules. |
| `from_pretrained` | `from_pretrained(path: Union[str, os.PathLike], dtype: Any = <class numpy.float32>, config: Optional[LLMConfig] = None) -> ...)` | Load a Hugging Face checkpoint directory into a :class:`CausalLM` (in eval mode). |
| `generate` | `generate(model: CausalLM, input_ids: Any, config: Optional[GenerationConfig] = None, attention_mask: Any = None, **...)` | Prompt + generated tokens, ``(batch, seq + new)`` (``(seq + new,)`` for a 1-D prompt). |
| `GenerationConfig` | `GenerationConfig(max_new_tokens: int = 32, do_sample: bool = False, temperature: float = 1.0, top_k: Optional[int] = None, ...)` | GenerationConfig(max_new_tokens: 'int' = 32, do_sample: 'bool' = False, temperature: 'float' = 1.0, top_k: 'Optional[int]' = None, top_p: 'Optional[float]' = None, repetition_penalty: 'float' = 1.0, eos_token_id: 'Optional[Union[int, Sequence[int]]]' = None, pad_token_id: 'int' = 0, seed: 'Optional[int]' = None, cache_dtype: 'Any' = None, logits_processors: 'Optional[Sequence[Any]]' = None) |
| `hf_to_axyvora` | `hf_to_axyvora(state: dict[str, np.ndarray], config: LLMConfig) -> dict[str, np.ndarray]` | Rename / reshape Hugging Face tensors to :class:`CausalLM` parameter names. |
| `KVCache` | `KVCache(config: LLMConfig, batch_size: int, capacity: int, dtype: Any = <class numpy.float32>) -> None` | Pre-allocated key/value buffers for incremental decoding. |
| `LLMConfig` | `LLMConfig(arch: str = llama, vocab_size: int = 32000, hidden_size: int = 512, num_layers: int = 8, num_heads: int = ...)` | LLMConfig(arch: 'str' = 'llama', vocab_size: 'int' = 32000, hidden_size: 'int' = 512, num_layers: 'int' = 8, num_heads: 'int' = 8, num_kv_heads: 'Optional[int]' = None, head_dim: 'Optional[int]' = None, intermediate_size: 'Optional[int]' = None, max_position_embeddings: 'int' = 2048, norm_eps: 'float' = 1e-05, activation: 'str' = 'silu', rope_theta: 'float' = 10000.0, rope_scaling: 'Optional[dict]' = None, tie_word_embeddings: 'bool' = False, attention_bias: 'bool' = False, qkv_bias: 'bool' = False, mlp_bias: 'bool' = False, bos_token_id: 'Optional[int]' = None, eos_token_id: 'Optional[Union[int, list]]' = None, pad_token_id: 'Optional[int]' = None, model_type: 'str' = '', extra: 'dict' = <factory>) |
| `LLMEngine` | `LLMEngine(model: CausalLM, block_size: int = 16, num_blocks: Optional[int] = None, max_num_seqs: int = 32, max_num_b...)` | Continuous-batching inference engine over a :class:`~axyvora.llm.CausalLM` (see module docstring). |
| `load_hf_state_dict` | `load_hf_state_dict(path: Union[str, os.PathLike]) -> dict[str, np.ndarray]` | All tensors of a checkpoint directory (single file or sharded). |
| `PagedKVCache` | `PagedKVCache(config: Any, num_blocks: int, block_size: int, dtype: Any = <class numpy.float32>, enable_prefix_caching: ...)` | Per-layer key/value pools of shape ``(num_blocks, kv_heads, block_size, head_dim)``. |
| `RequestOutput` | `RequestOutput(request_id: Any, new_token: int, finished: bool, finish_reason: Optional[str] = None) -> None` | RequestOutput(request_id: 'Any', new_token: 'int', finished: 'bool', finish_reason: 'Optional[str]' = None) |
| `sample_next` | `sample_next(logits: np.ndarray, sequences: np.ndarray, cfg: GenerationConfig, rng: np.random.Generator) -> np.ndarray` | Next token ids (``(batch,)``) from the last-position ``logits`` (``(batch, vocab)``). |
| `SamplingParams` | `SamplingParams(max_new_tokens: int = 32, do_sample: bool = False, temperature: float = 1.0, top_k: Optional[int] = None, ...)` | SamplingParams(max_new_tokens: 'int' = 32, do_sample: 'bool' = False, temperature: 'float' = 1.0, top_k: 'Optional[int]' = None, top_p: 'Optional[float]' = None, repetition_penalty: 'float' = 1.0, eos_token_id: 'Any' = 'model', seed: 'Optional[int]' = None) |
| `save_pretrained` | `save_pretrained(model: CausalLM, path: Union[str, os.PathLike]) -> None` | Write ``config.json`` + ``model.safetensors`` with Hugging Face names. |
| `SelfAttention` | `SelfAttention(config: LLMConfig) -> None` | Base class for all neural-network modules. |
| `speculative_generate` | `speculative_generate(target: CausalLM, draft: CausalLM, input_ids: Any, max_new_tokens: int = 32, num_speculative_tokens: int =...)` | Generate with speculative decoding. Returns ``(prompt + new tokens, stats)``. |
| `stream_generate` | `stream_generate(model: CausalLM, input_ids: Any, config: Optional[GenerationConfig] = None, attention_mask: Any = None, **...)` | Yield the next token of every sequence (``(batch,)`` int64) as soon as it is decided. |
| `stream_text` | `stream_text(model: CausalLM, tokenizer: Any, prompt: str, config: Optional[GenerationConfig] = None, **kwargs: Any) ->...)` | Yield decoded text increments for a single prompt (handles multi-byte characters split across tokens). |

## axyvora.finetune

LoRA adapters, freezing, pretrained loading.

| Name | Signature | Summary |
|---|---|---|
| `add_adapter` | `add_adapter(model: Module, adapter_name: str, **kwargs: Any) -> Module` | Alias of :func:`apply_lora` for adding a further named adapter. |
| `apply_lora` | `apply_lora(model: Module, targets: Union[str, Sequence[str]] = (q_proj, v_proj), r: int = 8, alpha: float = 16.0, dro...)` | Add a LoRA adapter to every ``Linear`` whose qualified name matches ``targets`` (in place). |
| `count_parameters` | `count_parameters(model: Module, trainable_only: bool = False) -> int` |  |
| `delete_adapter` | `delete_adapter(model: Module, adapter_name: str) -> None` |  |
| `disable_adapters` | `disable_adapters(model: Module) -> Iterator[None]` | Temporarily run the base model (e.g. for a reference / KL term). |
| `freeze` | `freeze(model: Module, patterns: Patterns = None) -> int` | Stop gradients for parameters whose name matches any regex in ``patterns`` (all if None). |
| `load_adapter` | `load_adapter(model: Module, path: Union[str, os.PathLike], adapter_name: str = default, activate: bool = True) -> Module` | Attach an adapter saved with :func:`save_adapter` to (a fresh copy of) its base model. |
| `load_pretrained` | `load_pretrained(model: Module, source: Union[str, dict], strict: bool = True, rename: Optional[Callable[[str], Optional[st...)` | Load weights from a ``.safetensors`` / ``ax.save`` checkpoint or a dict into ``model``. |
| `lora_modules` | `lora_modules(model: Module) -> Iterator[tuple[str, LoRALinear]]` |  |
| `lora_state_dict` | `lora_state_dict(model: Module, adapter_name: str = default) -> dict[str, np.ndarray]` | Adapter weights only, keyed by the base module's qualified name. |
| `LoRAConfig` | `LoRAConfig(r: int = 8, alpha: float = 16.0, dropout: float = 0.0, targets: Union[str, Sequence[str]] = (q_proj, v_pro...)` | Hyper-parameters of one adapter (JSON-serialisable). |
| `LoRALinear` | `LoRALinear(base: Linear, cfg: Optional[LoRAConfig] = None, adapter_name: str = default) -> None` | A frozen ``Linear`` plus any number of named low-rank adapters (one active at a time). |
| `mark_only_lora_trainable` | `mark_only_lora_trainable(model: Module) -> None` |  |
| `merge_and_unload` | `merge_and_unload(model: Module) -> Module` | Merge the active adapters and replace every ``LoRALinear`` by its plain ``Linear`` (in place). |
| `merge_lora` | `merge_lora(model: Module) -> None` |  |
| `multi_adapter_batch` | `multi_adapter_batch(model: Module, rows: Sequence[Optional[str]]) -> None` | Serve several LoRA adapters in one batch: ``rows`` names the adapter of each input row. |
| `save_adapter` | `save_adapter(model: Module, path: Union[str, os.PathLike], adapter_name: str = default) -> None` | Write ``adapter_config.json`` + ``adapter_model.safetensors`` to directory ``path``. |
| `set_adapter` | `set_adapter(model: Module, adapter_name: Optional[str]) -> None` | Activate ``adapter_name`` (``None`` = base model only). Layers it does not target run the base weights. |
| `trainable_parameters` | `trainable_parameters(model: Module) -> list` |  |
| `unfreeze` | `unfreeze(model: Module, patterns: Patterns = None) -> int` |  |
| `unmerge_lora` | `unmerge_lora(model: Module) -> None` |  |

## axyvora.amp

Mixed-precision training.

| Name | Signature | Summary |
|---|---|---|
| `autocast` | `autocast(dtype: Any = <class numpy.float16>, enabled: bool = True, lower_ops: Optional[Iterable[str]] = None, fp32_...)` | Op-level automatic mixed precision (``torch.autocast`` semantics). |
| `cast_model` | `cast_model(model: Any, dtype: Any = <class numpy.float16>) -> Any` | Cast every floating-point parameter and buffer of ``model`` to ``dtype`` (in place). |
| `FP32_OPS` | `FP32_OPS` |  |
| `GradScaler` | `GradScaler(init_scale: float = 65536.0, growth_factor: float = 2.0, backoff_factor: float = 0.5, growth_interval: int...)` | Dynamic loss scaling (see module docstring). |
| `LOWER_PRECISION_OPS` | `LOWER_PRECISION_OPS` |  |
| `MixedPrecisionOptimizer` | `MixedPrecisionOptimizer(model: Any, optimizer_cls: Callable[..., Any], dtype: Any = <class numpy.float16>, scaler: Optional[GradSc...)` | Train ``model`` in ``float16`` with ``float32`` master weights and loss scaling. |

## axyvora.compiler

Graph compiler, fused kernels, profiling.

| Name | Signature | Summary |
|---|---|---|
| `autotune` | `autotune(model: Any, *example_inputs: Any, dynamic_batch: bool = True, repeat: int = 5, rtol: float = 0.0001, atol:...)` | Compile ``model`` with every candidate configuration, time it on ``example_inputs``, return the fastest. |
| `CodegenExecutor` | `CodegenExecutor(graph: Graph) -> None` | Runs a :class:`~axyvora.jit.graph.Graph` through generated straight-line Python. |
| `compile` | `compile(model: Any, *, passes: Sequence[str] = (cse, fold_affine, fuse_normalization, fuse_attention, fuse_element...)` | Compile ``model`` (an ``nn.Module`` in eval mode, or a function of tensors) for fast inference. |
| `CompiledModel` | `CompiledModel(model: Any, passes: Sequence[str], dynamic_batch: bool, max_cache_size: int, executor: str = interpreter, ...)` | A model traced to an optimised graph per input signature (inference only, no autograd). |
| `DEFAULT_PASSES` | `DEFAULT_PASSES` |  |
| `eliminate_common_subexpressions` | `eliminate_common_subexpressions(g: Graph) -> Graph` |  |
| `ExecutionProfile` | `ExecutionProfile(graph: Graph, seconds: list[float], runs: int) -> None` | Per-op execution time of a graph, aggregated over ``runs`` executions. |
| `fold_affine_into_linear` | `fold_affine_into_linear(g: Graph) -> Graph` |  |
| `fuse_attention` | `fuse_attention(g: Graph) -> Graph` |  |
| `fuse_elementwise` | `fuse_elementwise(g: Graph, min_ops: int = 2) -> Graph` |  |
| `fuse_normalization` | `fuse_normalization(g: Graph) -> Graph` |  |
| `FusedElementwise` | `FusedElementwise(/, *args, **kwargs)` | A chain of element-wise ops executed with one reused output buffer. |
| `FusedLayerNorm` | `FusedLayerNorm(/, *args, **kwargs)` | ``(x - mean) / sqrt(var + eps) [* gamma] [+ beta]`` over ``axis``. |
| `FusedRMSNorm` | `FusedRMSNorm(/, *args, **kwargs)` | ``x / sqrt(mean(x^2) + eps) [* weight]`` over ``axis``. |
| `measure_values` | `measure_values(graph: Graph, *inputs: Any, dims: Optional[dict] = None) -> dict` | Run ``graph`` once on ``inputs`` and describe every value it produces (``{id: ValueInfo}``). |
| `MemoryPlan` | `MemoryPlan(graph: Graph, info: dict, order: list) -> None` | Liveness of a graph's intermediates in one execution order, and a static arena layout. |
| `optimize_graph` | `optimize_graph(g: Graph, passes: Any = (cse, fold_affine, fuse_normalization, fuse_attention, fuse_elementwise)) -> tuple...)` | Run ``passes`` (names from :data:`PASSES`) then dead-code elimination; returns (graph, report). |
| `optimize_program` | `optimize_program(prog: Any, passes: Sequence[str] = (cse, fold_affine, fuse_normalization, fuse_attention, fuse_elementwise...)` | Optimise an :class:`~axyvora.deploy.ExportedProgram`'s graph in place; returns the pass report. |
| `PASSES` | `PASSES` |  |
| `plan_memory` | `plan_memory(graph: Graph, *inputs: Any, info: Optional[dict] = None, dims: Optional[dict] = None, order: Optional[Sequ...)` | Liveness and arena plan of ``graph`` executed in its node order (or ``order``, a list of node outputs). |
| `schedule_for_memory` | `schedule_for_memory(graph: Graph, *inputs: Any, info: Optional[dict] = None, dims: Optional[dict] = None) -> tuple` | Reorder ``graph``'s ops to lower the peak of live intermediates; returns ``(graph, report)``. |
| `triton_source` | `triton_source(program: tuple, n_inputs: int, name: str = axyvora_fused) -> Optional[str]` | Source of a Triton kernel computing ``program`` element-wise over ``n_inputs`` same-shape inputs. |
| `TunedModel` | `TunedModel(compiled: Any, config: dict, table: list = <factory>, from_cache: bool = False) -> None` | A compiled model bound to the configuration that measured fastest. |

## axyvora.gpu

CUDA device and memory management.

| Name | Signature | Summary |
|---|---|---|
| `device_count` | `device_count() -> int` |  |
| `empty_cache` | `empty_cache() -> None` | Return cached, unused blocks of the device and pinned-memory pools to the driver. |
| `get_device_name` | `get_device_name(index: int = 0) -> str` |  |
| `get_device_properties` | `get_device_properties(index: int = 0) -> dict` | Name, compute capability, total memory and multiprocessor count of a device. |
| `GPUUnavailableError` | `GPUUnavailableError(/, *args, **kwargs)` | Raised by GPU functions when no CUDA device / CuPy installation is present. |
| `is_available` | `is_available() -> bool` |  |
| `max_memory_allocated` | `max_memory_allocated() -> int` | Peak of :func:`memory_allocated` observed since the last reset (sampled when queried). |
| `memory_allocated` | `memory_allocated() -> int` | Bytes currently held by live arrays in CuPy's default memory pool. |
| `memory_reserved` | `memory_reserved() -> int` | Bytes held by the memory pool (live arrays + cached free blocks). |
| `memory_summary` | `memory_summary() -> str` |  |
| `platform` | `platform() -> dict` | Which GPU stack is usable here, and which GPUs the system has. |
| `reset_peak_memory_stats` | `reset_peak_memory_stats() -> None` |  |
| `set_memory_limit` | `set_memory_limit(nbytes: Optional[int] = None, fraction: Optional[float] = None) -> None` | Cap the memory pool (bytes, or a fraction of device memory); allocations beyond it raise OutOfMemory. |
| `synchronize` | `synchronize(index: Optional[int] = None) -> None` | Wait for all kernels on the device (all devices' current stream when ``index`` is None). |
| `time_kernel` | `time_kernel(fn: Callable[[], Any], warmup: int = 3, iters: int = 20) -> float` | Median milliseconds of ``fn`` on the GPU, measured with CUDA events (excludes host overhead). |
| `utilization` | `utilization() -> list` | Live per-GPU utilisation from NVIDIA's NVML (needs ``pynvml``); ``[]`` when unavailable. |

## axyvora.distributions

Probability distributions and KL divergence.

| Name | Signature | Summary |
|---|---|---|
| `Bernoulli` | `Bernoulli(probs: Any = None, logits: Any = None, validate_args: bool = True) -> None` | Parameterised by ``probs`` or (numerically safer) ``logits``. |
| `Categorical` | `Categorical(probs: Any = None, logits: Any = None, validate_args: bool = True) -> None` | Over ``K`` classes (last axis of ``probs`` / ``logits``); samples are int64 class indices. |
| `Distribution` | `Distribution(batch_shape: Sequence[int] = (), event_shape: Sequence[int] = (), validate_args: bool = True) -> None` |  |
| `Exponential` | `Exponential(rate: Any, validate_args: bool = True) -> None` |  |
| `Independent` | `Independent(base: Distribution, reinterpreted_batch_ndims: int = 1) -> None` | Treat the last ``reinterpreted_batch_ndims`` batch dimensions of ``base`` as event dimensions. |
| `kl_divergence` | `kl_divergence(p: Distribution, q: Distribution) -> Tensor` | ``KL(p \|\| q)``, analytic for the registered pairs (differentiable). |
| `Laplace` | `Laplace(loc: Any, scale: Any, validate_args: bool = True) -> None` |  |
| `LogNormal` | `LogNormal(loc: Any, scale: Any, validate_args: bool = True) -> None` | ``exp(X)`` with ``X ~ Normal(loc, scale)``. |
| `MultivariateNormal` | `MultivariateNormal(loc: Any, covariance_matrix: Any = None, scale_tril: Any = None, validate_args: bool = True) -> None` | ``N(loc, Σ)`` with ``Σ`` given as ``covariance_matrix`` or its Cholesky factor ``scale_tril``. |
| `Normal` | `Normal(loc: Any, scale: Any, validate_args: bool = True) -> None` |  |
| `register_kl` | `register_kl(p_type: type, q_type: type) -> Callable` | Decorator registering ``KL(p \|\| q)`` for a pair of distribution classes. |
| `Uniform` | `Uniform(low: Any, high: Any, validate_args: bool = True) -> None` |  |

## axyvora.ode

Differentiable ODE solvers.

| Name | Signature | Summary |
|---|---|---|
| `METHODS` | `METHODS` |  |
| `odeint` | `odeint(func: Callable[..., Any], y0: Any, t: Any, method: str = dopri5, rtol: float = 1e-06, atol: float = 1e-08,...)` | Solve ``dy/dt = func(t, y, *args)``; returns ``y`` at every time in ``t`` (differentiable). |
| `odeint_adjoint` | `odeint_adjoint(func: Callable[[float, Tensor], Tensor], y0: Any, t: Any, params: Sequence[Tensor] = (), method: str = dop...)` | Like :func:`odeint`, with gradients for ``y0`` and ``params`` from the adjoint ODE. |

## axyvora.explain

Attributions and adversarial robustness.

| Name | Signature | Summary |
|---|---|---|
| `attribution_heatmap` | `attribution_heatmap(attr: Any, image: Any = None, alpha: float = 0.6) -> np.ndarray` | RGB ``uint8`` heatmap ``(H, W, 3)`` of a 2-D attribution (optionally blended over a grey/RGB image). |
| `fgsm` | `fgsm(model: Model, x: Any, y: Any, eps: float, loss_fn: Callable = <function cross_entropy>, clip: Optional[tup...)` | ``x + eps * sign(grad_x loss)`` (``-`` for targeted attacks towards label ``y``), clipped to ``clip``. |
| `input_x_gradient` | `input_x_gradient(model: Model, x: Any, target: Any = None) -> Tensor` |  |
| `integrated_gradients` | `integrated_gradients(model: Model, x: Any, target: Any = None, baseline: Any = None, steps: int = 50, batch_size: int = 512, re...)` | Integrated gradients with the trapezoidal rule over ``steps`` intervals. |
| `pgd` | `pgd(model: Model, x: Any, y: Any, eps: float, alpha: Optional[float] = None, steps: int = 10, norm: str = linf...)` | Projected gradient descent attack within an ``eps`` ball (``norm="linf"`` or ``"l2"``). |
| `robustness_curve` | `robustness_curve(model: Model, x: Any, y: Any, eps_values: Sequence[float], attack: str = pgd, batch_size: int = 256, **att...)` | Accuracy on ``(x, y)`` under ``attack`` (``"fgsm"`` or ``"pgd"``) for every budget in ``eps_values``. |
| `saliency` | `saliency(model: Model, x: Any, target: Any = None, abs: bool = True, reduce_channels: bool = False) -> Tensor` | Gradient of the target score w.r.t. the input (absolute value by default). |
| `smoothgrad` | `smoothgrad(model: Model, x: Any, target: Any = None, samples: int = 25, noise: float = 0.15, seed: Optional[int] = No...)` | Average gradient over ``samples`` copies of ``x`` with Gaussian noise of std ``noise * (max - min)``. |

## axyvora.privacy

Differentially private training and accounting.

| Name | Signature | Summary |
|---|---|---|
| `clip_per_sample` | `clip_per_sample(grads: dict[str, Tensor], max_norm: float) -> tuple[dict[str, Tensor], np.ndarray]` | Scale every example's gradient (over all parameters) to L2 norm <= ``max_norm``; returns (clipped, norms). |
| `compute_rdp` | `compute_rdp(sample_rate: float, noise_multiplier: float, steps: int, orders: Sequence[float] = [1.1, 1.2, 1.3, 1.4, 1....)` | RDP at each order of ``steps`` compositions of the sampled Gaussian mechanism. |
| `DEFAULT_ORDERS` | `DEFAULT_ORDERS` |  |
| `DPOptimizer` | `DPOptimizer(model: Any, optimizer: Any, noise_multiplier: float, max_grad_norm: float, sample_rate: float, num_samples...)` | DP-SGD wrapper around any Axyvora optimizer (see module docstring). |
| `get_noise_multiplier` | `get_noise_multiplier(target_epsilon: float, delta: float, sample_rate: float, steps: int, orders: Sequence[float] = [1.1, 1.2, ...)` | Smallest noise multiplier reaching ``target_epsilon`` after ``steps`` steps (bisection). |
| `per_sample_gradients` | `per_sample_gradients(model: Any, loss_fn: Callable, x: Any, y: Any) -> dict[str, Tensor]` | ``{parameter name: (batch, *shape)}`` gradients of ``loss_fn(model(x_i), y_i)`` for every example. |
| `PoissonSampler` | `PoissonSampler(num_samples: int, sample_rate: float, steps: Optional[int] = None, seed: Optional[int] = None) -> None` | Batch sampler: each step includes every example independently with probability ``sample_rate``. |
| `rdp_to_epsilon` | `rdp_to_epsilon(rdp: Sequence[float], delta: float, orders: Sequence[float] = [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9...)` | ``(epsilon, best order)`` for ``delta`` (Balle et al., 2020 conversion). |
| `RDPAccountant` | `RDPAccountant(orders: Sequence[float] = [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6,...)` | Accumulates the privacy loss of DP-SGD steps (possibly with changing noise / sample rate). |

## axyvora.distributed

Multi-process data-parallel training.

| Name | Signature | Summary |
|---|---|---|
| `all_gather` | `all_gather(x: Any) -> list[np.ndarray]` | ``[x from rank 0, x from rank 1, ...]`` on every rank (shapes may differ). |
| `all_reduce` | `all_reduce(x: Any, op: str = sum) -> Any` | Element-wise reduction of ``x`` over all ranks (ring algorithm); returns the result on every rank. |
| `barrier` | `barrier() -> None` | Return once every rank has called it. |
| `broadcast` | `broadcast(x: Any, src: int = 0) -> Any` | Copy ``x`` from rank ``src`` to every rank (passed around the ring). |
| `destroy_process_group` | `destroy_process_group() -> None` |  |
| `DistributedDataParallel` | `DistributedDataParallel(model: Any, broadcast_parameters: bool = True) -> None` | Data parallelism: same model on every rank, gradients averaged across ranks. |
| `DistributedError` | `DistributedError(/, *args, **kwargs)` | Communication failure (peer exited, timeout, protocol error). |
| `DistributedSampler` | `DistributedSampler(num_samples: int, rank: Optional[int] = None, world_size: Optional[int] = None, shuffle: bool = True, seed...)` | Indices of this rank's shard: every rank gets the same number of samples (padded by repetition unless ``drop_last``), reshuffled per epoch with a seed shared by all ranks (:meth:`set_epoch`). |
| `get_rank` | `get_rank() -> int` |  |
| `get_world_size` | `get_world_size() -> int` |  |
| `init_process_group` | `init_process_group(rank: Optional[int] = None, world_size: Optional[int] = None, master_addr: Optional[str] = None, master_po...)` | Join the process group (arguments default to ``AXYVORA_RANK``, ``AXYVORA_WORLD_SIZE``, ``MASTER_ADDR`` and ``MASTER_PORT``). ``timeout``: seconds to wait for the other ranks, here and in every collective. |
| `is_initialized` | `is_initialized() -> bool` |  |
| `latest_checkpoint` | `latest_checkpoint(directory: str) -> Optional[str]` | The most recent complete checkpoint under ``directory`` (by the number in its name), or ``None``. |
| `launch` | `launch(fn: Callable, nprocs: int, args: Sequence[Any] = (), timeout: float = 120.0, max_restarts: int = 0, start_...)` | Run ``fn(*args)`` in ``nprocs`` processes forming a process group; return every rank's result. |
| `load_sharded` | `load_sharded(path: str, model: Any = None, optimizer: Any = None, *, shard_axes: Optional[dict] = None, strict: bool = ...)` | Load a checkpoint written by :func:`save_sharded`, resharding to this process group. |
| `save_on_rank0` | `save_on_rank0(path: str, state: Any) -> None` | Checkpoint from rank 0 only, then wait until it is written (all ranks call this). |
| `save_sharded` | `save_sharded(path: str, model: Any = None, optimizer: Any = None, *, state: Optional[dict] = None, shard_axes: Optional...)` | Write this rank's part of a checkpoint to directory ``path``; every rank must call it. |
| `sharding_spec` | `sharding_spec(model: Any) -> dict` | ``{state_dict key: axis}`` for the tensor-parallel layers in ``model``. |

## axyvora.recommender

Sparse embeddings, feature columns, recommender models, ranking metrics.

| Name | Signature | Summary |
|---|---|---|
| `average_precision_at_k` | `average_precision_at_k(recommended: Sequence, relevant: Iterable, k: int) -> float` |  |
| `BucketizedColumn` | `BucketizedColumn(name: str, boundaries: Optional[Sequence[float]] = None, num_buckets: int = 10, embedding_dim: Optional[in...)` | Numeric value -> bucket id. ``boundaries`` explicit, or ``num_buckets`` quantiles fitted on data. |
| `CategoricalColumn` | `CategoricalColumn(name: str, num_oov: int = 1, min_count: int = 1, embedding_dim: Optional[int] = None) -> None` | Vocabulary from training data (values seen ``min_count`` times); unseen values go to ``num_oov`` hashed out-of-vocabulary buckets. Output: int64 ids in ``[0, cardinality)``. |
| `CrossedColumn` | `CrossedColumn(names: Sequence[str], num_buckets: int, embedding_dim: Optional[int] = None) -> None` | Hashed feature cross of several columns (e.g. ``country x device``). |
| `dense_parameters` | `dense_parameters(model: Module) -> list[Parameter]` | Parameters that are not sparse embedding tables (for the dense optimizer). |
| `DenseFeatures` | `DenseFeatures(space: FeatureSpace, default_dim: int = 8) -> None` | Concatenate numeric features and one (sparse) embedding per categorical column. |
| `EmbeddingBag` | `EmbeddingBag(num_embeddings: int, embedding_dim: int, mode: str = mean, std: float = 0.01) -> None` | Pooled (sum / mean / max) embeddings of variable-length id lists. |
| `FactorizationMachine` | `FactorizationMachine(cardinalities: Sequence[int], dim: int = 16) -> None` | Second-order factorization machine (Rendle, 2010) over categorical fields. |
| `FeatureSpace` | `FeatureSpace(columns: Sequence[Any]) -> None` | Fit columns on training data; ``transform`` returns ``{"numeric": (n, k) float32, column: ids}``. |
| `HashedColumn` | `HashedColumn(name: str, num_buckets: int, embedding_dim: Optional[int] = None) -> None` | ``crc32(value) % num_buckets`` — no vocabulary, stable across processes and runs. |
| `hit_rate_at_k` | `hit_rate_at_k(recommended: Sequence, relevant: Iterable, k: int) -> float` |  |
| `leave_last_out` | `leave_last_out(users: Any, items: Any, timestamps: Any = None) -> tuple[np.ndarray, np.ndarray]` | Boolean ``(train_mask, test_mask)``: each user's latest interaction (by ``timestamps``, else by position) is held out for testing; users with one interaction stay in training. |
| `MatrixFactorization` | `MatrixFactorization(num_users: int, num_items: int, dim: int = 32, global_mean: float = 0.0) -> None` | ``r(u, i) = mu + b_u + b_i + <p_u, q_i>`` with sparse user / item tables. |
| `mrr` | `mrr(recommended: Sequence, relevant: Iterable) -> float` |  |
| `ndcg_at_k` | `ndcg_at_k(recommended: Sequence, relevant: Iterable, k: int) -> float` | Binary-relevance NDCG@k with ``log2(rank + 1)`` discounts. |
| `NumericColumn` | `NumericColumn(name: str, normalize: Optional[str] = standard, fill_value: float = 0.0) -> None` |  |
| `precision_at_k` | `precision_at_k(recommended: Sequence, relevant: Iterable, k: int) -> float` |  |
| `ranking_report` | `ranking_report(recommendations: Sequence[Sequence[int]], relevant: Sequence[Iterable[int]], k: int) -> dict` | Mean ranking metrics at ``k`` over users. |
| `recall_at_k` | `recall_at_k(recommended: Sequence, relevant: Iterable, k: int) -> float` |  |
| `recommend_top_k` | `recommend_top_k(scores: np.ndarray, k: int, exclude: Optional[Sequence[Iterable[int]]] = None) -> np.ndarray` | Top-``k`` item ids per row of ``scores`` (``(users, items)``), skipping each user's ``exclude`` items. |
| `sample_negatives` | `sample_negatives(users: Any, positives: dict, num_items: int, n_per_user: int = 1, seed: Optional[int] = None) -> np.ndarray` | For every user in ``users``, ``n_per_user`` random item ids the user has not interacted with. |
| `sparse_modules` | `sparse_modules(model: Module) -> list[SparseEmbedding]` |  |
| `SparseAdagrad` | `SparseAdagrad(tables: Iterable[SparseEmbedding], lr: float = 0.05, eps: float = 1e-10) -> None` |  |
| `SparseAdam` | `SparseAdam(tables: Iterable[SparseEmbedding], lr: float = 0.001, betas: tuple = (0.9, 0.999), eps: float = 1e-08) -> ...)` | Lazy Adam: moments and parameters of a row change only when the row receives a gradient (same semantics as ``torch.optim.SparseAdam``). |
| `SparseEmbedding` | `SparseEmbedding(num_embeddings: int, embedding_dim: int, std: float = 0.01, dtype: Any = <class numpy.float32>) -> None` | Embedding table with sparse gradients (see module docstring). |
| `SparseSGD` | `SparseSGD(tables: Iterable[SparseEmbedding], lr: float) -> None` |  |
| `TwoTower` | `TwoTower(num_users: int, num_items: int, dim: int = 32, hidden: int = 64, temperature: float = 0.1) -> None` | Dual-encoder retrieval model: ``score(u, i) = <f(u), g(i)> / temperature``. |

## axyvora.tracking

Experiment tracking, TensorBoard, model registry, drift, reports.

| Name | Signature | Summary |
|---|---|---|
| `chi2_test` | `chi2_test(reference: Any, current: Any) -> tuple[float, float]` | Chi-square test that ``reference`` and ``current`` share one category distribution. |
| `DashboardServer` | `DashboardServer(root: str = experiments, host: str = 127.0.0.1, port: int = 6006) -> None` | The HTTP server behind the dashboard (``serve_forever``/``start``/``shutdown``). |
| `DriftDetector` | `DriftDetector(reference: Any, feature_names: Optional[Sequence[str]] = None, categorical: Optional[Sequence[str]] = None...)` | Compare live data with a reference sample, feature by feature (see module docstring). |
| `DriftReport` | `DriftReport(features: dict[str, dict], share_threshold: float, n_reference: int, n_current: int) -> None` | Per-feature results of :meth:`DriftDetector.detect`. |
| `evaluate_classification` | `evaluate_classification(y_true: Any, y_pred_or_probs: Any, class_names: Optional[Sequence[str]] = None, name: str = model) -> Eval...)` | Accuracy, macro/weighted precision-recall-F1, per-class table, confusion matrix; with probabilities also log-loss, top-2 accuracy, expected calibration error and (binary) ROC-AUC. |
| `evaluate_regression` | `evaluate_regression(y_true: Any, y_pred: Any, name: str = model) -> EvaluationReport` |  |
| `EvaluationReport` | `EvaluationReport(task: str, metrics: dict, details: dict, name: str = model) -> None` |  |
| `expected_calibration_error` | `expected_calibration_error(y_true: Any, probs: Any, bins: int = 10) -> float` | ECE: average \|accuracy - confidence\| over confidence bins, weighted by bin size. |
| `InferenceMonitor` | `InferenceMonitor(reference_inputs: Any, reference_outputs: Optional[dict] = None, window: int = 1000, min_samples: int = 10...)` | Track live inputs/outputs of a model and report drift (see module docstring). |
| `js_distance` | `js_distance(reference: Any, current: Any) -> float` | Jensen–Shannon distance (base 2, in [0, 1]) between category distributions. |
| `ks_2samp` | `ks_2samp(a: Any, b: Any) -> tuple[float, float]` | Two-sided two-sample KS test: ``(statistic, p_value)``. |
| `ModelRegistry` | `ModelRegistry(root: str = registry) -> None` |  |
| `psi` | `psi(reference: Any, current: Any, bins: int = 10, categorical: bool = False, eps: float = 0.0001) -> float` | Population stability index ``sum((p_cur - p_ref) * ln(p_cur / p_ref))``. |
| `Run` | `Run(path: str, meta: dict, tensorboard: bool = False) -> None` | One training run (create with :meth:`Tracker.start_run`). |
| `serve_dashboard` | `serve_dashboard(root: str = experiments, *, host: str = 127.0.0.1, port: int = 6006, browse: bool = False, block: bool = T...)` | Serve the dashboard for the runs under ``root`` on ``http://host:port/``. |
| `STAGES` | `STAGES` |  |
| `SummaryWriter` | `SummaryWriter(log_dir: str = runs, filename_suffix: str = , flush_secs: float = 10.0) -> None` | Write TensorBoard summaries to ``log_dir`` (thread-safe; call :meth:`close` or use ``with``). |
| `system_snapshot` | `system_snapshot() -> dict` | Machine load right now: CPU load averages, memory and (with NVML) GPU utilisation. |
| `TensorBoardCallback` | `TensorBoardCallback(log_dir: str = runs, histograms: bool = False) -> None` | Write the Trainer's per-epoch metrics (and parameter histograms) to TensorBoard. |
| `Tracker` | `Tracker(root: str = experiments) -> None` | Create and query runs under ``root`` (see module docstring). |
| `TrackingCallback` | `TrackingCallback(run: Run, log_batches_every: int = 0, histograms: bool = False) -> None` | Log the Trainer's per-epoch metrics (and optionally per-batch loss) to a :class:`Run`. |

## axyvora.quantization

Post-training int8 weight quantization.

| Name | Signature | Summary |
|---|---|---|
| `Dequantize` | `Dequantize(/, *args, **kwargs)` | ``q.astype(float32) * scale`` (kept un-folded in exported graphs). |
| `dequantize_tensor` | `dequantize_tensor(q: np.ndarray, scale: np.ndarray) -> np.ndarray` |  |
| `Int8Linear` | `Int8Linear(/, *args, **kwargs)` | ``y = dequant(quant(x) @ q_w^T) + b`` with int8 operands and int32 accumulation. |
| `Int8QuantizedLinear` | `Int8QuantizedLinear(linear: Linear, act_scale: float = 0.0) -> None` | ``Linear`` computed in int8 arithmetic (see module docstring). |
| `model_size_bytes` | `model_size_bytes(model: Module) -> int` | Bytes used by all parameters and persistent buffers. |
| `quantize` | `quantize(model: Module, dtype: str = int8, mode: str = dynamic, calibration_data: Optional[Iterable] = None, percen...)` | Quantize ``model`` for inference. |
| `quantize_dynamic` | `quantize_dynamic(model: Module, layer_types: Optional[Iterable[type]] = None, inplace: bool = False) -> Module` | Return ``model`` with supported layers replaced by int8 weight-only versions. |
| `quantize_tensor` | `quantize_tensor(w: Any, axis: int = 0, bits: int = 8) -> tuple[np.ndarray, np.ndarray]` | Symmetric per-channel quantization along ``axis``: ``w ~= q * scale``. |
| `QuantizedConv2d` | `QuantizedConv2d(conv: Conv2d) -> None` | Base class for all neural-network modules. |
| `QuantizedEmbedding` | `QuantizedEmbedding(emb: Embedding) -> None` | Base class for all neural-network modules. |
| `QuantizedLinear` | `QuantizedLinear(linear: Linear) -> None` | Base class for all neural-network modules. |

## axyvora.serialization

Checkpoints and safetensors.

| Name | Signature | Summary |
|---|---|---|
| `load` | `load(path: str) -> Any` | Load an object saved with :func:`save` (never unpickles). |
| `load_checkpoint` | `load_checkpoint(path: str, model: Any = None, optimizer: Any = None, scheduler: Any = None, strict: bool = True) -> dict` | Restore states saved by :func:`save_checkpoint`; returns the ``extra`` dict. |
| `load_safetensors` | `load_safetensors(path: str, return_metadata: bool = False) -> Any` | Read a safetensors file into ``{name: Tensor}`` (bfloat16 is widened to float32). |
| `load_safetensors_bytes` | `load_safetensors_bytes(data: bytes) -> tuple[dict[str, np.ndarray], dict]` | Parse safetensors bytes into ``({name: ndarray}, metadata)``. |
| `safetensors_bytes` | `safetensors_bytes(tensors: dict[str, Any], metadata: Optional[dict[str, str]] = None, bf16: bool = False) -> bytes` | Serialise a ``{name: tensor}`` mapping to safetensors bytes. |
| `save` | `save(obj: Any, path: str) -> None` | Save a nested structure of tensors/arrays/numbers/strings to ``path``. |
| `save_checkpoint` | `save_checkpoint(path: str, model: Any = None, optimizer: Any = None, scheduler: Any = None, **extra: Any) -> None` | Save model / optimizer / scheduler state plus arbitrary metadata atomically. |
| `save_safetensors` | `save_safetensors(tensors: dict[str, Any], path: str, metadata: Optional[dict[str, str]] = None, bf16: bool = False) -> None` | Write a ``{name: tensor}`` mapping in safetensors format. |

## axyvora.serving

HTTP model server and client.

| Name | Signature | Summary |
|---|---|---|
| `APIKeyAuth` | `APIKeyAuth(keys: Union[Mapping[str, Iterable[str]], Iterable[str]], names: Optional[Mapping[str, str]] = None) -> None` | Static API keys: ``APIKeyAuth({"key-1": ["predict"], "ops-key": ["predict", "admin"]})``. |
| `AuthError` | `AuthError(message: str = unauthorized, status: int = 401) -> None` | Reject a request. ``status`` is 401 (unauthenticated) or 403 (not allowed). |
| `AuthRequest` | `AuthRequest(transport: str, method: str, path: str, headers: Mapping[str, str], client: str = ) -> None` | What an authenticator sees: transport, path/method, lower-cased headers, client address. |
| `GrpcClient` | `GrpcClient(address: str, api_key: Optional[str] = None, timeout: float = 30.0) -> None` | Minimal KServe v2 gRPC client built on Axyvora's protobuf codec. |
| `GrpcServer` | `GrpcServer(app: Any, host: str = 127.0.0.1, port: int = 8081, max_workers: int = 16, max_message_mb: int = 64) -> None` | Serves ``app`` (a :class:`~axyvora.serving.ModelServer`) on ``host:port``. |
| `javascript_client` | `javascript_client(path: Union[str, os.PathLike, None] = None, *, module: str = esm) -> str` | Source of the JavaScript client for :class:`~axyvora.serving.ModelServer`; also written to ``path``. |
| `ModelClient` | `ModelClient(base_url: str, timeout: float = 30.0, api_key: Optional[str] = None) -> None` | ``ModelClient("http://localhost:8080").predict("digits", x)`` -> dict of arrays. |
| `ModelEndpoint` | `ModelEndpoint(name: str, make_worker: Callable[[str, Any], Any]) -> None` | All versions of one model name, with routing (see module docstring). |
| `ModelRepository` | `ModelRepository(root: str, loader: Optional[Callable[[str], Any]] = None) -> None` | Watch a model directory and keep a server's endpoints in sync with it. |
| `ModelServer` | `ModelServer(models: Union[dict, str, InferenceSession, Callable, None] = None, host: str = 127.0.0.1, port: int = 8080...)` | Serve one or more (versioned) models over HTTP and, optionally, gRPC. |
| `Principal` | `Principal(name: str, roles: Iterable[str] = (predict, admin)) -> None` |  |
| `serve` | `serve(models: Any, host: str = 127.0.0.1, port: int = 8080, **kwargs: Any) -> None` | Blocking helper: ``ax.serving.serve("model.axm", port=8080)``. |
| `ServedModel` | `ServedModel(name: str, model: Union[str, InferenceSession, Callable], max_batch_size: int = 32, batch_timeout_ms: floa...)` | A model plus its micro-batching worker. |
| `ServerError` | `ServerError(status: int, message: str) -> None` | Unspecified run-time error. |

## axyvora.viewer

Interactive model graph viewer.

| Name | Signature | Summary |
|---|---|---|
| `build_view` | `build_view(mg: ModelGraph, modules: bool = False) -> dict` | Boxes for inputs, ops and outputs, edges between them, and the layout. |
| `CATEGORIES` | `CATEGORIES` |  |
| `load_graph` | `load_graph(model: Any, example_inputs: Any = None, *, name: Optional[str] = None, optimize: bool = False, profile: Un...)` | Read a model for viewing. |
| `ModelGraph` | `ModelGraph(fmt: str, name: str = model) -> None` | A model as nodes and named tensors, independent of the file format. |
| `op_category` | `op_category(op: str) -> str` | Display category of an op name (Axyvora or ONNX), e.g. ``Conv2d`` -> ``layer``. |
| `payload` | `payload(mg: ModelGraph) -> dict` | Everything the page needs to draw ``mg``: the model, its laid-out view and the legend. |
| `save_html` | `save_html(model: Any, path: str, example_inputs: Any = None, **kwargs: Any) -> str` | Write a standalone HTML view of ``model`` (anything :func:`load_graph` accepts); returns ``path``. |
| `serve` | `serve(model: Any, example_inputs: Any = None, *, host: str = 127.0.0.1, port: int = 8090, browse: bool = True, b...)` | Serve an interactive view of ``model`` on ``http://host:port/`` (and open a browser). |
| `to_html` | `to_html(mg: ModelGraph, *, server: bool = False) -> str` | A standalone HTML page (no network access needed) showing ``mg``. |
| `ViewerServer` | `ViewerServer(graph: ModelGraph, host: str = 127.0.0.1, port: int = 8090) -> None` | A local HTTP server showing one model, able to open others uploaded from the page. |

## axyvora.llm.engine

LLM serving engine: paged KV cache, prefix caching, continuous batching.

| Name | Signature | Summary |
|---|---|---|
| `BlockAllocator` | `BlockAllocator(num_blocks: int, enable_prefix_caching: bool = True) -> None` | Reference-counted block pool with a content-addressed prefix cache (LRU eviction). |
| `CompletedRequest` | `CompletedRequest(request_id: Any, prompt_ids: list, output_ids: list, finish_reason: str, adapter: Optional[str], num_cache...)` | CompletedRequest(request_id: 'Any', prompt_ids: 'list', output_ids: 'list', finish_reason: 'str', adapter: 'Optional[str]', num_cached_tokens: 'int', time_to_first_token: 'float', latency: 'float') |
| `LLMEngine` | `LLMEngine(model: CausalLM, block_size: int = 16, num_blocks: Optional[int] = None, max_num_seqs: int = 32, max_num_b...)` | Continuous-batching inference engine over a :class:`~axyvora.llm.CausalLM` (see module docstring). |
| `PagedKVCache` | `PagedKVCache(config: Any, num_blocks: int, block_size: int, dtype: Any = <class numpy.float32>, enable_prefix_caching: ...)` | Per-layer key/value pools of shape ``(num_blocks, kv_heads, block_size, head_dim)``. |
| `RequestOutput` | `RequestOutput(request_id: Any, new_token: int, finished: bool, finish_reason: Optional[str] = None) -> None` | RequestOutput(request_id: 'Any', new_token: 'int', finished: 'bool', finish_reason: 'Optional[str]' = None) |
| `SamplingParams` | `SamplingParams(max_new_tokens: int = 32, do_sample: bool = False, temperature: float = 1.0, top_k: Optional[int] = None, ...)` | SamplingParams(max_new_tokens: 'int' = 32, do_sample: 'bool' = False, temperature: 'float' = 1.0, top_k: 'Optional[int]' = None, top_p: 'Optional[float]' = None, repetition_penalty: 'float' = 1.0, eos_token_id: 'Any' = 'model', seed: 'Optional[int]' = None) |

## axyvora.llm.speculative

Speculative decoding.

| Name | Signature | Summary |
|---|---|---|
| `speculative_generate` | `speculative_generate(target: CausalLM, draft: CausalLM, input_ids: Any, max_new_tokens: int = 32, num_speculative_tokens: int =...)` | Generate with speculative decoding. Returns ``(prompt + new tokens, stats)``. |

## axyvora.distributed.tensor_parallel

Tensor (model) parallelism.

| Name | Signature | Summary |
|---|---|---|
| `ColumnParallelLinear` | `ColumnParallelLinear(in_features: int, out_features: int, bias: bool = True, gather_output: bool = False) -> None` | ``y = x @ W.T + b`` with ``W``'s rows (output features) split across ranks. |
| `copy_to_parallel_region` | `copy_to_parallel_region(x: Tensor) -> Tensor` |  |
| `gather_from_parallel_region` | `gather_from_parallel_region(x: Tensor) -> Tensor` |  |
| `parallelize_llm` | `parallelize_llm(model: Any) -> Any` | Shard a :class:`~axyvora.llm.CausalLM` over the process group, in place, and return it. |
| `parallelize_mlp` | `parallelize_mlp(model: Module, pairs: Optional[list] = None) -> Module` | Turn ``(first, second)`` Linear pairs into column- / row-parallel layers, in place. |
| `reduce_from_parallel_region` | `reduce_from_parallel_region(x: Tensor) -> Tensor` |  |
| `RowParallelLinear` | `RowParallelLinear(in_features: int, out_features: int, bias: bool = True, input_is_parallel: bool = True) -> None` | ``y = x @ W.T + b`` with ``W``'s columns (input features) split across ranks. |
| `shard` | `shard(array: np.ndarray, axis: int, rank: Optional[int] = None, world: Optional[int] = None) -> np.ndarray` | This rank's contiguous slice of ``array`` along ``axis`` (the size must divide evenly). |

## axyvora.distributed.pipeline_parallel

Pipeline parallelism (GPipe, 1F1B).

| Name | Signature | Summary |
|---|---|---|
| `parallelize` | `parallelize(model: Any, *, micro_batches: int, loss_fn: Optional[Callable[..., Any]] = None, schedule: str = 1f1b, bal...)` | Split ``model`` with :func:`partition` and keep this rank's stage as a :class:`PipelineParallel`. |
| `partition` | `partition(model: Any, num_stages: int, balance: Union[str, Sequence[int]] = params, example_input: Any = None) -> list` | Cut an ``nn.Sequential`` into ``num_stages`` consecutive ``nn.Sequential`` stages. |
| `PipelineParallel` | `PipelineParallel(stage: Any, *, micro_batches: int, loss_fn: Optional[Callable[..., Any]] = None, schedule: str = 1f1b) -> ...)` | This rank's stage of a pipeline: rank ``r`` of ``n`` runs stage ``r``. |

## axyvora.compiler.autotune

Compiler autotuning.

| Name | Signature | Summary |
|---|---|---|
| `autotune` | `autotune(model: Any, *example_inputs: Any, dynamic_batch: bool = True, repeat: int = 5, rtol: float = 0.0001, atol:...)` | Compile ``model`` with every candidate configuration, time it on ``example_inputs``, return the fastest. |
| `cache_path` | `cache_path() -> str` |  |
| `TunedModel` | `TunedModel(compiled: Any, config: dict, table: list = <factory>, from_cache: bool = False) -> None` | A compiled model bound to the configuration that measured fastest. |

## axyvora.memory

Caching memory allocator.

| Name | Signature | Summary |
|---|---|---|
| `CachingAllocator` | `CachingAllocator(device: str = cpu, max_cached_bytes: Optional[int] = 1073741824) -> None` | Size-class caching allocator (see module docstring). |
| `default_allocator` | `default_allocator() -> CachingAllocator` | The process-wide host allocator. |
| `size_class` | `size_class(nbytes: int) -> int` | Rounded allocation size for ``nbytes``. |

## axyvora.hardware

Hardware inventory and measured scheduling decisions.

| Name | Signature | Summary |
|---|---|---|
| `BatchPlan` | `BatchPlan(batch_size: int, latency_ms: float, throughput: float, table: dict = <factory>) -> None` | BatchPlan(batch_size: 'int', latency_ms: 'float', throughput: 'float', table: 'dict' = <factory>) |
| `best_num_threads` | `best_num_threads(fn: Callable[[], Any], candidates: Optional[Sequence[int]] = None, apply: bool = True, repeat: int = 5) ->...)` | Time ``fn`` with each thread count; set (``apply``) and return the fastest. Needs threadpoolctl. |
| `choose_device` | `choose_device(model: Any, example: Any, candidates: Optional[Sequence[str]] = None, repeat: int = 5) -> dict` | Run ``model(example)`` on each available device and return the fastest with the timings. |
| `get_num_threads` | `get_num_threads() -> Optional[int]` |  |
| `inventory` | `inventory() -> dict` | What this machine has: CPU, cores, memory, BLAS library and GPUs. |
| `measure` | `measure(fn: Callable[[], Any], warmup: int = 2, repeat: int = 5, min_time: float = 0.0) -> float` | Median wall-clock seconds of ``fn()`` (after ``warmup`` calls; at least ``repeat`` runs). |
| `plan_batch_size` | `plan_batch_size(fn: Callable[[Any], Any], make_batch: Callable[[int], Any], latency_budget_ms: float, sizes: Optional[Sequ...)` | The batch size with the highest measured throughput whose latency stays within the budget. |
| `set_num_threads` | `set_num_threads(n: int) -> dict` | Limit BLAS / OpenMP threads to ``n``; returns what was changed (see module docstring). |

## axyvora.vectordb

Vector database: flat, IVF and HNSW indexes.

| Name | Signature | Summary |
|---|---|---|
| `FlatIndex` | `FlatIndex(dim: int, metric: str = cosine) -> None` |  |
| `HNSWIndex` | `HNSWIndex(dim: int, metric: str = cosine, M: int = 16, ef_construction: int = 100, ef_search: int = 64, seed: int = ...)` |  |
| `IVFIndex` | `IVFIndex(dim: int, metric: str = cosine, nlist: int = 100, nprobe: int = 8, train_size: int = 50000, seed: int = 0)...)` |  |
| `kmeans` | `kmeans(x: np.ndarray, k: int, iters: int = 20, seed: int = 0) -> np.ndarray` | Lloyd's k-means with k-means++ seeding; returns the centroids. |
| `recall_at_k` | `recall_at_k(found: np.ndarray, truth: np.ndarray, k: int) -> float` | Mean fraction of the true ``k`` nearest neighbours (all of them, if there are fewer) that were returned. |
| `VectorStore` | `VectorStore(dim: int, metric: str = cosine, index: str = flat, **index_kwargs: Any) -> None` | Vectors + ids + metadata over one index (see module docstring). |

## axyvora.rag

Retrieval-augmented generation.

| Name | Signature | Summary |
|---|---|---|
| `Answer` | `Answer(text: str, sources: list, prompt: str) -> None` | Answer(text: 'str', sources: 'list', prompt: 'str') |
| `BM25` | `BM25(texts: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None` |  |
| `Chunk` | `Chunk(id: str, doc_id: str, text: str, start: int, end: int, metadata: dict = <factory>) -> None` | Chunk(id: 'str', doc_id: 'str', text: 'str', start: 'int', end: 'int', metadata: 'dict' = <factory>) |
| `chunk_documents` | `chunk_documents(docs: Sequence[Document], chunk_size: int = 800, overlap: int = 100) -> list[Chunk]` |  |
| `chunk_text` | `chunk_text(text: str, chunk_size: int = 800, overlap: int = 100, separators: Sequence[str] = (\n\n, \n, . ,  )) -> li...)` | ``(start, end)`` character spans of at most ``chunk_size`` characters, preferring natural boundaries. |
| `DEFAULT_TEMPLATE` | `DEFAULT_TEMPLATE` | constant: `'Answer the question using only the sources below. Cite sources as [n]. If the sources do not contain the answer, say so.\n\n{sources}\n\nQuestion: {question}\nAnswer:'` |
| `DenseRetriever` | `DenseRetriever(chunks: Sequence[Chunk], embedder: Callable[[list], np.ndarray], index: str = flat, batch_size: int = 256,...)` |  |
| `Document` | `Document(id: str, text: str, metadata: dict = <factory>) -> None` | Document(id: 'str', text: 'str', metadata: 'dict' = <factory>) |
| `evaluate_retrieval` | `evaluate_retrieval(retriever: Any, queries: Sequence[str], relevant: Sequence[set], k: int = 5, key: Callable[[int], Any] = <...)` | recall@k, MRR@k and nDCG@k; ``relevant[q]`` is the set of relevant ``key(chunk_index)`` values. |
| `HashingEmbedder` | `HashingEmbedder(dim: int = 1024, ngrams: tuple[int, int] = (1, 2)) -> None` | Signed feature hashing of word n-grams with sub-linear TF, L2-normalised (lexical, not semantic). |
| `HybridRetriever` | `HybridRetriever(chunks: Sequence[Chunk], embedder: Optional[Callable] = None, rrf_k: int = 60, weights: tuple[float, float...)` | BM25 + dense retrieval fused with reciprocal rank fusion: ``sum 1 / (rrf_k + rank)``. |
| `llm_generator` | `llm_generator(model: Any, tokenizer: Any, **generate_kwargs: Any) -> Callable[[str], str]` | ``fn(prompt) -> completion`` using :func:`axyvora.llm.generate` (only the new tokens are returned, without the token that ended the text). |
| `load_documents` | `load_documents(paths: Sequence[str], encoding: str = utf-8) -> list[Document]` | Read text / markdown files (one document each; metadata records the path). |
| `RAGPipeline` | `RAGPipeline(retriever: Any, generator: Callable[[str], str], template: str = Answer the question using only the source...)` |  |
| `tokenize` | `tokenize(text: str, stopwords: bool = True) -> list[str]` | The words of ``text`` in lower case; ``stopwords=True`` leaves the common English ones out. |

## axyvora.watermark

Text and weight watermarks, lineage records.

| Name | Signature | Summary |
|---|---|---|
| `fingerprint_array` | `fingerprint_array(a: Any) -> str` |  |
| `fingerprint_model` | `fingerprint_model(model: Any) -> str` | SHA-256 over every entry of the state dict (names, dtypes, shapes, values), order-independent. |
| `lineage_chain` | `lineage_chain(records: Sequence[LineageRecord], key: Any = None) -> bool` | True if every record's parent is the record before it (and every signature checks out, given ``key``). |
| `LineageRecord` | `LineageRecord(model_hash: str, created: str, datasets: dict = <factory>, params: dict = <factory>, metrics: dict = <fact...)` | LineageRecord(model_hash: 'str', created: 'str', datasets: 'dict' = <factory>, params: 'dict' = <factory>, metrics: 'dict' = <factory>, code_version: 'Optional[str]' = None, parent_hash: 'Optional[str]' = None, parent_record: 'Optional[str]' = None, notes: 'str' = '', signature: 'Optional[str]' = None) |
| `TextWatermark` | `TextWatermark(vocab_size: int, key: Any = axyvora, gamma: float = 0.25, delta: float = 2.0, z_threshold: float = 4.0) ->...)` |  |
| `WeightWatermark` | `WeightWatermark(weight: Tensor, bits: Sequence[int], key: int = 0, strength: float = 0.01) -> None` |  |

## axyvora.energy

Energy and carbon accounting.

| Name | Signature | Summary |
|---|---|---|
| `available_sources` | `available_sources() -> dict` | Which energy counters can be read on this machine. |
| `DEFAULT_CARBON_INTENSITY` | `DEFAULT_CARBON_INTENSITY` | constant: `475.0` |
| `EnergyCallback` | `EnergyCallback(**tracker_kwargs: Any) -> None` | Adds ``energy_kwh``, ``co2e_kg`` (and the method) to every epoch's logs; ``total`` sums the run. |
| `EnergyTracker` | `EnergyTracker(carbon_intensity: float = 475.0, watts_per_core: float = 10.0, sources: Optional[list] = None, method: str...)` | EnergyTracker(carbon_intensity: 'float' = 475.0, watts_per_core: 'float' = 10.0, sources: 'Optional[list]' = None, method: 'str' = '', energy_j: 'float' = 0.0, duration_s: 'float' = 0.0, cpu_seconds: 'float' = 0.0, parts: 'dict' = <factory>) |
| `track` | `track(**kwargs: Any) -> EnergyTracker` | Context manager measuring the energy and carbon of the enclosed code (see module docstring). |

## axyvora.metrics

Evaluation metrics.

| Name | Signature | Summary |
|---|---|---|
| `Accuracy` | `Accuracy() -> None` |  |
| `accuracy` | `accuracy(y_true: Any, y_pred: Any) -> float` | Fraction of correct predictions; ``y_pred`` may be labels, probabilities or logits. |
| `average_precision_score` | `average_precision_score(y_true: Any, scores: Any) -> float` | Area under the precision-recall curve, ``sum((R_k - R_(k-1)) * P_k)`` over the distinct scores ``k``. |
| `brier_score` | `brier_score(y_true: Any, probs: Any) -> float` | Mean squared error of probabilities, 0 is best; ``probs`` as in :func:`log_loss`. |
| `calibration_error` | `calibration_error(y_true: Any, probs: Any, n_bins: int = 10) -> float` | Expected calibration error: how far the confidence of the predicted class is from its accuracy. |
| `classification_report` | `classification_report(y_true: Any, y_pred: Any, target_names: Optional[Sequence[str]] = None, digits: int = 3) -> str` | A text table of precision, recall, F1 and support per class (without ``target_names``: per class that occurs). |
| `confusion_matrix` | `confusion_matrix(y_true: Any, y_pred: Any, num_classes: Optional[int] = None) -> np.ndarray` | Counts per (true class, predicted class); ``y_pred`` as in :func:`accuracy`. |
| `explained_variance_score` | `explained_variance_score(y_true: Any, y_pred: Any) -> float` | Like :func:`r2_score`, but a constant offset of the predictions is not counted as an error. |
| `f1_score` | `f1_score(y_true: Any, y_pred: Any, average: str = macro, **kw: Any) -> float` |  |
| `log_loss` | `log_loss(y_true: Any, probs: Any, eps: float = 1e-15) -> float` | Mean ``-log p(true class)``; ``probs`` is ``(n, classes)``, or ``(n,)`` / ``(n, 1)`` for P(class 1). |
| `Mean` | `Mean(name: str = mean) -> None` |  |
| `mean_absolute_error` | `mean_absolute_error(y_true: Any, y_pred: Any) -> float` |  |
| `mean_absolute_percentage_error` | `mean_absolute_percentage_error(y_true: Any, y_pred: Any, eps: float = 1e-08) -> float` |  |
| `mean_squared_error` | `mean_squared_error(y_true: Any, y_pred: Any) -> float` |  |
| `Metric` | `Metric(/, *args, **kwargs)` |  |
| `perplexity` | `perplexity(mean_nll: float) -> float` |  |
| `precision_recall_fscore` | `precision_recall_fscore(y_true: Any, y_pred: Any, average: Optional[str] = macro, pos_label: int = 1, num_classes: Optional[int] =...)` | Precision, recall and F-beta. ``average`` in {"macro", "micro", "weighted", "binary", None}. |
| `precision_score` | `precision_score(y_true: Any, y_pred: Any, average: str = macro, **kw: Any) -> float` |  |
| `r2_score` | `r2_score(y_true: Any, y_pred: Any) -> float` | Coefficient of determination; for several outputs ``(n, d)`` the mean of theirs, as in scikit-learn. |
| `recall_score` | `recall_score(y_true: Any, y_pred: Any, average: str = macro, **kw: Any) -> float` |  |
| `roc_auc_score` | `roc_auc_score(y_true: Any, scores: Any) -> float` | Binary ROC AUC via the Mann-Whitney U statistic (ties get half credit). |
| `root_mean_squared_error` | `root_mean_squared_error(y_true: Any, y_pred: Any) -> float` |  |
| `silhouette_score` | `silhouette_score(x: Any, labels: Any) -> float` | Mean silhouette coefficient (O(n^2) memory; intended for <= ~10k points). A cluster of one point scores 0. |
| `top_k_accuracy` | `top_k_accuracy(y_true: Any, scores: Any, k: int = 5) -> float` |  |

## axyvora.ml

Classical machine learning.

| Name | Signature | Summary |
|---|---|---|
| `BaseEstimator` | `BaseEstimator(/, *args, **kwargs)` | Provides ``get_params`` / ``set_params`` / ``__repr__`` from ``__init__`` arguments. |
| `CalibratedClassifier` | `CalibratedClassifier(estimator: Any, method: str = sigmoid, cv: int = 5, random_state: Optional[int] = None) -> None` | Make the probabilities of a classifier match how often it is right. |
| `clone` | `clone(est: BaseEstimator) -> BaseEstimator` | Unfitted copy with the same hyper-parameters. |
| `ColumnTransformer` | `ColumnTransformer(transformers: Sequence[tuple[str, Any, Any]], remainder: str = drop) -> None` | Different preprocessing for different columns, side by side:: |
| `ConformalClassifier` | `ConformalClassifier(estimator: Any, alpha: float = 0.1, method: str = lac, calibration_size: float = 0.25, random_state: Optio...)` | Sets of classes that contain the true one with probability at least ``1 - alpha``, around any classifier. |
| `ConformalRegressor` | `ConformalRegressor(estimator: Any, alpha: float = 0.1, calibration_size: float = 0.25, random_state: Optional[int] = None) ->...)` | Prediction intervals that contain the truth with probability at least ``1 - alpha``, around any regressor. |
| `cross_val_score` | `cross_val_score(estimator: Any, x: Any, y: Any, cv: Any = 5, scoring: Optional[Callable[[Any, Any], float]] = None) -> np....)` |  |
| `DBSCAN` | `DBSCAN(eps: float = 0.5, min_samples: int = 5) -> None` | Density-based clustering; noise points get label ``-1``. |
| `DecisionTreeClassifier` | `DecisionTreeClassifier(criterion: str = gini, max_depth: Optional[int] = None, min_samples_split: int = 2, min_samples_leaf: int ...)` | Provides ``get_params`` / ``set_params`` / ``__repr__`` from ``__init__`` arguments. |
| `DecisionTreeRegressor` | `DecisionTreeRegressor(max_depth: Optional[int] = None, min_samples_split: int = 2, min_samples_leaf: int = 1, max_features: MaxF...)` | Provides ``get_params`` / ``set_params`` / ``__repr__`` from ``__init__`` arguments. |
| `ElasticNet` | `ElasticNet(alpha: float = 1.0, l1_ratio: float = 0.5, fit_intercept: bool = True, max_iter: int = 1000, tol: float = ...)` | ``1/(2n) \|\|y - Xw\|\|^2 + alpha * (l1_ratio \|\|w\|\|_1 + (1 - l1_ratio)/2 \|\|w\|\|^2)`` via coordinate descent. |
| `GaussianMixture` | `GaussianMixture(n_components: int = 1, covariance_type: str = full, tol: float = 0.001, max_iter: int = 100, reg_covar: fl...)` | A mixture of ``n_components`` Gaussians fitted by expectation maximisation, started from k-means. |
| `GaussianNB` | `GaussianNB(var_smoothing: float = 1e-09) -> None` | Provides ``get_params`` / ``set_params`` / ``__repr__`` from ``__init__`` arguments. |
| `GaussianProcessRegressor` | `GaussianProcessRegressor(kernel: str = rbf, length_scale: Union[float, Any] = 1.0, amplitude: float = 1.0, noise: float = 0.01, opt...)` | Exact Gaussian process regression: a prediction with a standard deviation for every point. |
| `GradientBoostingClassifier` | `GradientBoostingClassifier(n_estimators: int = 100, learning_rate: float = 0.1, max_depth: int = 3, min_samples_leaf: int = 1, subsam...)` | Gradient boosting with log-loss (binary or multinomial) and Newton leaf updates. |
| `GradientBoostingRegressor` | `GradientBoostingRegressor(n_estimators: int = 100, learning_rate: float = 0.1, max_depth: int = 3, min_samples_leaf: int = 1, subsam...)` | Least-squares gradient boosting with shallow regression trees. |
| `GridSearchCV` | `GridSearchCV(estimator: Any, param_grid: dict[str, Sequence[Any]], cv: int = 5) -> None` | Exhaustive hyper-parameter search with cross validation. |
| `HistGradientBoostingClassifier` | `HistGradientBoostingClassifier(learning_rate: float = 0.1, max_iter: int = 100, max_leaf_nodes: int = 31, max_depth: Optional[int] = None...)` | Fast gradient boosting for two or more classes with the log loss; NaN means missing. |
| `HistGradientBoostingRegressor` | `HistGradientBoostingRegressor(loss: str = squared_error, quantile: float = 0.5, learning_rate: float = 0.1, max_iter: int = 100, max_lea...)` | Fast gradient boosting for regression; NaN means missing. |
| `IsolationForest` | `IsolationForest(n_estimators: int = 100, max_samples: int = 256, contamination: Union[str, float] = auto, random_state: Op...)` | Anomaly detection without labels: random splits separate unusual rows after fewer steps (Liu et al. 2008). |
| `IsotonicRegression` | `IsotonicRegression(increasing: bool = True) -> None` | The non-decreasing (or non-increasing) function closest to the data, by least squares. |
| `KFold` | `KFold(n_splits: int = 5, shuffle: bool = False, random_state: Optional[int] = None) -> None` |  |
| `KMeans` | `KMeans(n_clusters: int = 8, n_init: int = 10, max_iter: int = 300, tol: float = 0.0001, random_state: Optional[in...)` | Lloyd's k-means with k-means++ seeding and ``n_init`` restarts. |
| `KNeighborsClassifier` | `KNeighborsClassifier(n_neighbors: int = 5, weights: str = uniform) -> None` | Provides ``get_params`` / ``set_params`` / ``__repr__`` from ``__init__`` arguments. |
| `KNeighborsRegressor` | `KNeighborsRegressor(n_neighbors: int = 5, weights: str = uniform) -> None` | Provides ``get_params`` / ``set_params`` / ``__repr__`` from ``__init__`` arguments. |
| `LabelEncoder` | `LabelEncoder(/, *args, **kwargs)` | Provides ``get_params`` / ``set_params`` / ``__repr__`` from ``__init__`` arguments. |
| `Lasso` | `Lasso(alpha: float = 1.0, fit_intercept: bool = True, max_iter: int = 1000, tol: float = 1e-06) -> None` | L1-regularised least squares (sparse coefficients). |
| `LinearRegression` | `LinearRegression(fit_intercept: bool = True) -> None` | Ordinary least squares (via ``lstsq``). |
| `LogisticRegression` | `LogisticRegression(C: float = 1.0, fit_intercept: bool = True, max_iter: int = 200, tol: float = 1e-06) -> None` | Multinomial logistic regression with L2 penalty (``C`` = inverse strength). |
| `MinMaxScaler` | `MinMaxScaler(feature_range: tuple[float, float] = (0.0, 1.0)) -> None` | Provides ``get_params`` / ``set_params`` / ``__repr__`` from ``__init__`` arguments. |
| `NotFittedError` | `NotFittedError(/, *args, **kwargs)` | Unspecified run-time error. |
| `OneHotEncoder` | `OneHotEncoder(handle_unknown: str = error) -> None` | Provides ``get_params`` / ``set_params`` / ``__repr__`` from ``__init__`` arguments. |
| `PCA` | `PCA(n_components: Optional[Union[int, float]] = None, whiten: bool = False) -> None` | Principal component analysis via SVD. |
| `Pipeline` | `Pipeline(steps: Sequence[tuple[str, Any]]) -> None` | Chain transformers and a final estimator: ``Pipeline([("scale", StandardScaler()), ("clf", ...)])``. |
| `PolynomialFeatures` | `PolynomialFeatures(degree: int = 2, include_bias: bool = True) -> None` | Provides ``get_params`` / ``set_params`` / ``__repr__`` from ``__init__`` arguments. |
| `RandomForestClassifier` | `RandomForestClassifier(n_estimators: int = 100, max_depth: Optional[int] = None, min_samples_split: int = 2, min_samples_leaf: in...)` | Provides ``get_params`` / ``set_params`` / ``__repr__`` from ``__init__`` arguments. |
| `RandomForestRegressor` | `RandomForestRegressor(n_estimators: int = 100, max_depth: Optional[int] = None, min_samples_split: int = 2, min_samples_leaf: in...)` | Provides ``get_params`` / ``set_params`` / ``__repr__`` from ``__init__`` arguments. |
| `Ridge` | `Ridge(alpha: float = 1.0, fit_intercept: bool = True) -> None` | L2-regularised least squares: ``\|\|y - Xw\|\|^2 + alpha \|\|w\|\|^2``. |
| `RobustScaler` | `RobustScaler(quantile_range: tuple[float, float] = (25.0, 75.0)) -> None` | Subtract the median and divide by the range between two percentiles, so outliers do not set the scale. |
| `SimpleImputer` | `SimpleImputer(strategy: str = mean, fill_value: Any = 0, add_indicator: bool = False) -> None` | Fill missing values (NaN, or None in object arrays) column by column. |
| `StandardScaler` | `StandardScaler(with_mean: bool = True, with_std: bool = True) -> None` | Provides ``get_params`` / ``set_params`` / ``__repr__`` from ``__init__`` arguments. |
| `StratifiedKFold` | `StratifiedKFold(n_splits: int = 5, shuffle: bool = False, random_state: Optional[int] = None) -> None` |  |
| `train_test_split` | `train_test_split(*arrays: Any, test_size: float = 0.25, random_state: Optional[int] = None, shuffle: bool = True, stratify:...)` | Split arrays into train/test parts: ``X_tr, X_te, y_tr, y_te = train_test_split(X, y)``. |

## axyvora.random

PRNG keys and sampling.

| Name | Signature | Summary |
|---|---|---|
| `bernoulli` | `bernoulli(k: Any = None, p: float = 0.5, shape: Any = ()) -> Tensor` | Boolean samples with ``P(True) = p``. |
| `categorical` | `categorical(k: Any, logits: Any, axis: int = -1) -> Tensor` | Sample class indices from unnormalised ``logits`` (Gumbel-max trick). |
| `choice` | `choice(k: Any, a: Any, shape: Sequence[int] = (), replace: bool = True, p: Optional[Any] = None) -> Tensor` | Eager sampling from ``a`` (an int ``n`` or a 1-D tensor). |
| `fold_in` | `fold_in(k: Any, data: int) -> Tensor` | Derive a new key from ``k`` and an integer (e.g. a step or device index). |
| `get_rng_state` | `get_rng_state() -> dict` |  |
| `gumbel` | `gumbel(k: Any = None, shape: Any = (), dtype: Any = None) -> Tensor` |  |
| `key` | `key(seed: int) -> Tensor` | Create a PRNG key from an integer seed. |
| `manual_seed` | `manual_seed(seed: int) -> None` | Seed the global generator used by ``ax.randn``, initialisers, dropout, ... |
| `normal` | `normal(k: Any = None, shape: Any = (), dtype: Any = None, mean: float = 0.0, std: float = 1.0) -> Tensor` |  |
| `permutation` | `permutation(k: Any, x: Any) -> Tensor` | Random permutation of ``range(x)`` (int) or of the first axis of tensor ``x``. |
| `PRNGKey` | `PRNGKey(seed: int) -> Tensor` | Create a PRNG key from an integer seed. |
| `randint` | `randint(k: Any = None, shape: Any = (), minval: int = 0, maxval: int = 2, dtype: Any = <class numpy.int64>) -> Tensor` |  |
| `seed` | `seed(seed: int) -> None` | Seed the global generator used by ``ax.randn``, initialisers, dropout, ... |
| `seed_everything` | `seed_everything(seed: int) -> None` | Seed Axyvora, NumPy's legacy global RNG and Python's ``random`` module. |
| `set_rng_state` | `set_rng_state(state: dict) -> None` |  |
| `split` | `split(k: Any, num: int = 2) -> Tensor` | Split a key into ``num`` new independent keys (shape ``(num, 2)``). |
| `truncated_normal` | `truncated_normal(k: Any = None, lower: float = -2.0, upper: float = 2.0, shape: Any = (), dtype: Any = None) -> Tensor` | Eager standard-normal samples truncated to ``[lower, upper]`` (rejection sampling). |
| `uniform` | `uniform(k: Any = None, shape: Any = (), dtype: Any = None, minval: float = 0.0, maxval: float = 1.0) -> Tensor` |  |

## axyvora.tree

Pytrees.

| Name | Signature | Summary |
|---|---|---|
| `register_pytree_node` | `register_pytree_node(cls: type, flatten: Callable[[Any], tuple[Iterable[Any], Hashable]], unflatten: Callable[[Hashable, list],...)` | Register a container type: ``flatten(node) -> (children, aux)``, ``unflatten(aux, children)``. |
| `tree_flatten` | `tree_flatten(tree: Any, is_leaf: Optional[Callable[[Any], bool]] = None) -> tuple[list, TreeDef]` | Return ``(leaves, treedef)``. |
| `tree_leaves` | `tree_leaves(tree: Any, is_leaf: Optional[Callable[[Any], bool]] = None) -> list` |  |
| `tree_map` | `tree_map(f: Callable[..., Any], tree: Any, *rest: Any, is_leaf: Optional[Callable[[Any], bool]] = None) -> Any` | Apply ``f`` leaf-wise to one or more trees with the same structure. |
| `tree_reduce` | `tree_reduce(f: Callable[[Any, Any], Any], tree: Any, initializer: Any = None) -> Any` |  |
| `tree_structure` | `tree_structure(tree: Any, is_leaf: Optional[Callable[[Any], bool]] = None) -> TreeDef` |  |
| `tree_transpose` | `tree_transpose(outer: TreeDef, inner: TreeDef, tree: Any) -> Any` | Turn a tree of ``outer`` structure whose leaves are ``inner`` trees inside out. |
| `tree_unflatten` | `tree_unflatten(treedef: TreeDef, leaves: Iterable[Any]) -> Any` |  |
| `TreeDef` | `TreeDef(kind: Any, aux: Any = None, children: tuple = ()) -> None` | Immutable, hashable description of a pytree's structure. |

## axyvora.linalg

Linear algebra.

| Name | Signature | Summary |
|---|---|---|
| `cholesky` | `cholesky(a: Any) -> Tensor` | Lower Cholesky factor, differentiable via the standard symmetric formula. |
| `det` | `det(a: Any) -> Tensor` |  |
| `eigh` | `eigh(a: Any) -> tuple[Tensor, Tensor]` |  |
| `eigvalsh` | `eigvalsh(a: Any) -> Tensor` |  |
| `inv` | `inv(a: Any) -> Tensor` |  |
| `lstsq` | `lstsq(a: Any, b: Any, rcond: Optional[float] = None) -> Tensor` |  |
| `matrix_norm` | `matrix_norm(x: Any, ord: Any = fro, keepdims: bool = False) -> Tensor` |  |
| `matrix_power` | `matrix_power(a: Any, n: int) -> Tensor` |  |
| `matrix_rank` | `matrix_rank(a: Any, tol: Optional[float] = None) -> int` |  |
| `norm` | `norm(x: Any, ord: Any = None, axis: Any = None, keepdims: bool = False) -> Tensor` |  |
| `pinv` | `pinv(a: Any, rcond: float = 1e-15) -> Tensor` |  |
| `qr` | `qr(a: Any) -> tuple[Tensor, Tensor]` |  |
| `slogdet` | `slogdet(a: Any) -> tuple[Tensor, Tensor]` | ``(sign, log\|det\|)``; the log-determinant is differentiable. |
| `solve` | `solve(a: Any, b: Any) -> Tensor` |  |
| `svd` | `svd(a: Any, full_matrices: bool = False) -> tuple[Tensor, Tensor, Tensor]` |  |
| `vector_norm` | `vector_norm(x: Any, ord: Any = None, axis: Any = None, keepdims: bool = False) -> Tensor` |  |

## axyvora.utils

Profiling and model summaries.

| Name | Signature | Summary |
|---|---|---|
| `count_parameters` | `count_parameters(model: Any) -> tuple[int, int]` | ``(total, trainable)`` parameter counts. |
| `get_logger` | `get_logger(name: str = axyvora, level: int = 20) -> logging.Logger` | A logger with a sensible default console handler (idempotent). |
| `profile` | `profile() -> Profiler` |  |
| `Profiler` | `Profiler() -> None` | Op-level profiler (forward *and* backward ops). |
| `summary` | `summary(model: Any, *example_inputs: Any, input_size: Optional[Sequence[int]] = None, dtype: Any = None, print_fn:...)` | Print (and return) a layer-by-layer table of output shapes and parameter counts. |
| `Timer` | `Timer(/, *args, **kwargs)` | ``with Timer() as t: ...`` then ``t.elapsed`` (seconds). |

## axyvora.backend

Devices and array backends.

| Name | Signature | Summary |
|---|---|---|
| `array_module` | `array_module(arr: Any) -> Any` | Return the array module that owns ``arr``. |
| `ARRAY_TYPES` | `ARRAY_TYPES` |  |
| `Device` | `Device(spec: "DeviceLike" = cpu) -> None` | A compute device, e.g. ``Device("cpu")`` or ``Device("cuda:0")``. |
| `device` | `device(spec: "DeviceLike" = cpu) -> None` | A compute device, e.g. ``Device("cpu")`` or ``Device("cuda:0")``. |
| `device_of` | `device_of(arr: Any) -> Device` | Return the :class:`Device` an array lives on. |
| `DeviceLike` | `DeviceLike(*args, **kwargs)` |  |
| `get_array_module` | `get_array_module(dev: DeviceLike \| None = None) -> Any` | Return the array module (``numpy`` or ``cupy``) for ``dev``. |
| `is_cuda_available` | `is_cuda_available() -> bool` | Return ``True`` if the experimental CuPy CUDA backend can be used. |
| `to_device` | `to_device(arr: Any, dev: DeviceLike) -> Any` | Move an array to ``dev`` (no copy if it is already there). |

## axyvora.dtypes

Data types.

| Name | Signature | Summary |
|---|---|---|
| `bool_` | `bool_(/, *args, **kwargs)` | Boolean type (True or False), stored as a byte. |
| `complex128` | `complex128(/, *args, **kwargs)` | Complex number type composed of two double-precision floating-point numbers, compatible with Python :class:`complex`. |
| `complex64` | `complex64(/, *args, **kwargs)` | Complex number type composed of two single-precision floating-point numbers. |
| `float16` | `float16(/, *args, **kwargs)` | Half-precision floating-point number type. |
| `float32` | `float32(/, *args, **kwargs)` | Single-precision floating-point number type, compatible with C ``float``. |
| `float64` | `float64(/, *args, **kwargs)` | Double-precision floating-point number type, compatible with Python :class:`float` and C ``double``. |
| `get_default_dtype` | `get_default_dtype() -> np.dtype` | Return the default floating point dtype (``float32`` unless changed). |
| `infer_dtype` | `infer_dtype(arr: np.ndarray) -> np.dtype` | dtype used when a tensor is built from Python data (lists / scalars). |
| `int16` | `int16(/, *args, **kwargs)` | Signed integer type, compatible with C ``short``. |
| `int32` | `int32(/, *args, **kwargs)` | Signed integer type, compatible with C ``int``. |
| `int64` | `int64(/, *args, **kwargs)` | Signed integer type, compatible with C ``long``. |
| `int8` | `int8(/, *args, **kwargs)` | Signed integer type, compatible with C ``char``. |
| `is_floating` | `is_floating(dtype: Any) -> bool` |  |
| `is_integer` | `is_integer(dtype: Any) -> bool` |  |
| `result_dtype_for_scalar` | `result_dtype_for_scalar(value: Any, ref: np.dtype) -> np.dtype` | dtype for a Python scalar combined with a tensor of dtype ``ref``. |
| `round_to_bfloat16` | `round_to_bfloat16(x: Any) -> np.ndarray` | Round float32 values to the nearest bfloat16 (ties to even), returned as float32. |
| `set_default_dtype` | `set_default_dtype(dtype: Any) -> None` | Set the default floating point dtype (must be a floating type). |
| `to_dtype` | `to_dtype(dtype: Any) -> np.dtype` | Normalise anything dtype-like (string, NumPy type, ...) to ``np.dtype``. |
| `uint8` | `uint8(/, *args, **kwargs)` | Unsigned integer type, compatible with C ``unsigned char``. |

## axyvora.firmware

C99 firmware for microcontrollers: int8, budgets, host verification, bundles.

| Name | Signature | Summary |
|---|---|---|
| `build` | `build(model: Any, directory: str, *, example_inputs: Any = None, target: Union[str, Target] = cortex-m4f, quanti...)` | Compile ``model`` into C99 files in ``directory`` and return what was built. |
| `bundle` | `bundle(build_or_dir: Union[FirmwareBuild, str], path: str, key: Optional[bytes] = None, version: str = 1.0.0) -> str` | Pack a build into a ``.axfw`` zip (for OTA updates); returns ``path``. |
| `find_compiler` | `find_compiler() -> Optional[str]` | The C compiler :func:`verify` uses: ``$CC``, else the first of cc, gcc, clang on PATH. |
| `FirmwareBuild` | `FirmwareBuild(directory: str, name: str, target: Target, quantize: Optional[str], files: list, flash_bytes: int, ram_byt...)` | What :func:`build` wrote and the memory it needs. |
| `FirmwareError` | `FirmwareError(/, *args, **kwargs)` | A model cannot be compiled, does not fit its target, or a build or bundle failed a check. |
| `simulate` | `simulate(model: Any, inputs: Any, quantize: Optional[str] = None, example_inputs: Any = None) -> np.ndarray` | The outputs the firmware computes for ``inputs`` (``(batch, ...)``), in NumPy. |
| `Target` | `Target(name: str, description: str, flash_bytes: Optional[int], ram_bytes: Optional[int], fpu: bool = True) -> None` | A class of device: the memory a model may use and whether it has a hardware FPU. |
| `TARGETS` | `TARGETS` |  |
| `targets` | `targets() -> list` | Every :class:`Target` in :data:`TARGETS`, smallest flash budget first (host last). |
| `verify` | `verify(build_or_dir: Union[FirmwareBuild, str], cc: Optional[str] = None, timeout: float = 120.0) -> dict` | Compile the build's host test with a C compiler, run it and return its report. |
| `verify_bundle` | `verify_bundle(path: str, key: Optional[bytes] = None) -> dict` | Check a ``.axfw`` bundle's file hashes (and its signature when ``key`` is given); returns its manifest. |

## axyvora.hft

High-frequency trading: order books, features, backtests, fast inference, risk.

| Name | Signature | Summary |
|---|---|---|
| `backtest` | `backtest(signal: np.ndarray, md: MarketData, *, latency: int = 1, threshold: float = 0.0, exit_threshold: Optional[...)` | Trade ``signal`` against ``md`` with marketable orders and return the result. |
| `BacktestResult` | `BacktestResult(pnl: np.ndarray, position: np.ndarray, trades: int, traded_volume: float, fees: float, spread_cost: float,...)` | BacktestResult(pnl: 'np.ndarray', position: 'np.ndarray', trades: 'int', traded_volume: 'float', fees: 'float', spread_cost: 'float', stats: 'dict' = <factory>) |
| `direction_labels` | `direction_labels(price: np.ndarray, horizon: int, threshold: float = 0.0) -> tuple` | ``(labels, valid)``: 1 up, 0 flat, -1 down over ``horizon`` steps (moves within ``threshold`` are flat). |
| `FastPredictor` | `FastPredictor(model: Any, example_inputs: Any = None) -> None` | Run an exported MLP on one feature vector at a time with no per-call allocation. |
| `feature_matrix` | `feature_matrix(md: MarketData, windows: Sequence[int] = (5, 20)) -> tuple` | ``(X, names)``: causal features for every snapshot (row t uses data up to t only). |
| `forward_return` | `forward_return(price: np.ndarray, horizon: int) -> np.ndarray` | ``price[t + horizon] - price[t]``; NaN for the last ``horizon`` rows. |
| `imbalance` | `imbalance(md: MarketData, levels: int = 1) -> np.ndarray` | ``(bid size - ask size) / (bid size + ask size)`` over the best ``levels``, in [-1, 1]. |
| `LatencyStats` | `LatencyStats(n: int, mean_us: float, p50_us: float, p90_us: float, p99_us: float, p999_us: float, max_us: float) -> None` | Per-call latency in microseconds, measured with ``time.perf_counter_ns``. |
| `MarketData` | `MarketData(ts_ns: np.ndarray, bid_px: np.ndarray, bid_sz: np.ndarray, ask_px: np.ndarray, ask_sz: np.ndarray, trade_s...)` | Level-2 snapshots: ``*_px`` / ``*_sz`` are ``(n, depth)`` with level 0 the best price. |
| `measure_latency` | `measure_latency(fn: Callable[[Any], Any], inputs: Sequence[Any], n: int = 2000, warmup: int = 200) -> LatencyStats` | Call ``fn(inputs[i % len(inputs)])`` ``warmup + n`` times and summarise the last ``n`` call times. |
| `microprice` | `microprice(md: MarketData) -> np.ndarray` | Size-weighted mid: leans towards the side with less resting size (where the price is likely to go). |
| `mid` | `mid(md: MarketData) -> np.ndarray` | ``(best bid + best ask) / 2``. |
| `order_flow_imbalance` | `order_flow_imbalance(md: MarketData) -> np.ndarray` | Level-1 order-flow imbalance between consecutive snapshots (0 for the first). |
| `OrderBook` | `OrderBook(tick: float = 0.01) -> None` | An incremental level-2 order book: the total size resting at each price on each side. |
| `purged_splits` | `purged_splits(n: int, n_splits: int = 5, horizon: int = 0, embargo: int = 0, min_train: Optional[int] = None) -> list` | Walk-forward ``(train_idx, test_idx)`` folds that never leak the future. |
| `RiskGate` | `RiskGate(limits: RiskLimits) -> None` | Pre-trade checks for every order: call :meth:`check` before sending and :meth:`on_fill` after. |
| `RiskLimits` | `RiskLimits(max_position: float = 100.0, max_order_size: float = 10.0, max_orders_per_second: float = 50.0, max_drawdo...)` | RiskLimits(max_position: 'float' = 100.0, max_order_size: 'float' = 10.0, max_orders_per_second: 'float' = 50.0, max_drawdown: 'float' = inf) |
| `rolling_volatility` | `rolling_volatility(x: np.ndarray, window: int = 20) -> np.ndarray` | Standard deviation of the one-step changes of ``x`` over the trailing ``window`` (causal). |
| `simulate` | `simulate(n: int = 10000, depth: int = 5, tick: float = 0.01, start_price: float = 100.0, signal: float = 0.6, persi...)` | Synthetic level-2 data with a known, weak predictive signal. |
| `spread` | `spread(md: MarketData) -> np.ndarray` | ``best ask - best bid``. |

## axyvora.suite

Suites: curated toolkits per team, doctor checks and environment files.

| Name | Signature | Summary |
|---|---|---|
| `Check` | `Check(/, *args, **kwargs)` | One line of a :func:`doctor` report. ``status`` is ``ok``, ``missing`` (optional) or ``error``. |
| `doctor` | `doctor(name: Optional[str] = None, find_module: Callable = <function find_spec>, which: Callable = <function whic...)` | Check that this environment can run suite ``name`` (every suite if ``None``). |
| `environment` | `environment(name: str, fmt: str = conda, package: Optional[str] = None, python: str = 3.12) -> str` | An environment file for suite ``name``: Axyvora ML with the suite's extras. |
| `get` | `get(name: str) -> Suite` | The suite called ``name``. |
| `report` | `report(name: Optional[str] = None, rows: Optional[list] = None) -> str` | :func:`doctor` as text (ASCII only, so it prints on any console). |
| `Suite` | `Suite(/, *args, **kwargs)` | One curated toolkit. |
| `SUITES` | `SUITES` |  |
| `suites` | `suites() -> list` | Every :class:`Suite`. |

## axyvora.accel

Compiler-accelerated execution: optimize() over every backend, graph-break reports, memory limits, benchmarks.

| Name | Signature | Summary |
|---|---|---|
| `AccuracyError` | `AccuracyError(/, *args, **kwargs)` | The optimized model's outputs differ from eager execution by more than the tolerance. |
| `Backend` | `Backend(/, *args, **kwargs)` | Base class of execution backends (see the module docstring). |
| `backends` | `backends(device: str = cpu) -> list` | Every registered backend with its availability on ``device`` (dicts, see :meth:`Backend.info`). |
| `BackendUnavailable` | `BackendUnavailable(/, *args, **kwargs)` | The backend cannot run here: missing optional dependency, no GPU, unsupported precision, ... |
| `BenchConfig` | `BenchConfig(models: Sequence[str] = (mlp,), backends: Sequence[str] = (eager, compile), modes: dict = <factory>, batch...)` | What to benchmark and how (every field has a command-line flag; see ``python -m axyvora.accel bench -h``). |
| `BenchReport` | `BenchReport(env: dict, config: BenchConfig, rows: list, summary: dict) -> None` | Rows of measurements with the environment, configuration and summary. |
| `compare_outputs` | `compare_outputs(got: Sequence[np.ndarray], ref: Sequence[np.ndarray]) -> dict` | ``max_abs`` and ``max_rel`` (= max_abs / max\|ref\|) over all outputs; NaNs in the same place match. |
| `environment` | `environment(config: Optional[BenchConfig] = None) -> dict` | Machine, library versions, load and settings, so a result can be reproduced and judged. |
| `explain` | `explain(model: Any, *example_inputs: Any) -> ExplainReport` | Report what prevents ``model`` from being captured as one graph (see the module docstring). |
| `ExplainReport` | `ExplainReport(framework: str, graph_count: int, breaks: list = <factory>, ops: dict = <factory>, notes: list = <factory>...)` | Result of :func:`explain`. |
| `format_bytes` | `format_bytes(n: Optional[float]) -> str` |  |
| `framework_of` | `framework_of(model: Any) -> str` | ``"torch"``, ``"tensorflow"`` or ``"axyvora"`` (any other callable of Axyvora tensors). |
| `geomean` | `geomean(values: Sequence[float]) -> float` | Geometric mean of the positive, finite values (``nan`` if there are none). |
| `get_backend` | `get_backend(name: str) -> Backend` |  |
| `get_model` | `get_model(name: str) -> ModelSpec` | A built-in model (see the module docstring) or ``package.module:factory``. |
| `GraphBreak` | `GraphBreak(kind: str, message: str, location: str = , suggestion: str = , affects: tuple = (), severity: str = break)...)` | One reason the model is not a single static graph. |
| `list_models` | `list_models() -> list` |  |
| `measure_peak` | `measure_peak(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple` | Run ``fn(*args, **kwargs)``; returns ``(result, peak_bytes, retained_bytes)``. |
| `MemoryLimitError` | `MemoryLimitError(/, *args, **kwargs)` | No strategy keeps the measured peak under the limit. |
| `MemoryReport` | `MemoryReport(limit: int, batch: int, micro_batch: int, weights_bytes: int, backend_bytes: int, input_bytes: int, estima...)` | How a model is run under a memory limit, with the measured peak. |
| `ModelSpec` | `ModelSpec(name: str, description: str, build: Callable[[], Any], make_inputs: Callable[[int, int], tuple], torch_twi...)` | A benchmark model: how to build it, its inputs, and (optionally) its PyTorch twin. |
| `optimize` | `optimize(model: Any, backend: str = compile, mode: str = default, memory_limit: Union[int, str, None] = None, *, ex...)` | Prepare ``model`` for fast inference with one backend; returns an :class:`OptimizedModel`. |
| `OptimizedModel` | `OptimizedModel(model: Any, backend: Backend, runner: Runner, *, mode: str, precision: str, dynamic: bool, device: str, co...)` | What :func:`optimize` returns: call it like the original model. |
| `parse_bytes` | `parse_bytes(value: Union[int, float, str]) -> int` | ``64 * 2**20``, ``"64MB"`` (10**6), ``"64MiB"`` (2**20), ``"1.5GiB"`` -> bytes. |
| `plan_inference_memory` | `plan_inference_memory(om: Any, model: Any, example: tuple, limit: int, backend_bytes: int = 0) -> MemoryReport` | Choose and verify a micro-batch size for ``om`` (an :class:`~axyvora.accel.base.OptimizedModel`). |
| `plan_training_memory` | `plan_training_memory(model: Any, loss_fn: Callable[..., Any], example_batch: Sequence[Any], memory_limit: Union[int, str], *, o...)` | Measure checkpointing / accumulation candidates and keep the fastest one under ``memory_limit``. |
| `PRECISIONS` | `PRECISIONS` |  |
| `register_backend` | `register_backend(backend: Union[Backend, type], *, replace: bool = False) -> Backend` | Add a backend (an instance or a :class:`Backend` subclass) to the registry; usable as a decorator. |
| `run_benchmark` | `run_benchmark(config: BenchConfig, progress: Optional[Callable[[str], None]] = None) -> BenchReport` | Run the sweep described by ``config``; never raises for a failing or unavailable backend (see rows). |
| `run_micro_batched` | `run_micro_batched(runner: Any, arrays: Sequence[np.ndarray], micro_batch: int) -> list` | Run ``runner`` on ``arrays`` in slices of ``micro_batch`` rows; outputs are written into one buffer each. |
| `Runner` | `Runner(/, *args, **kwargs)` | What a backend builds. Subclasses implement ``__call__`` and usually ``prepare``/``to_numpy``. |
| `time_calls` | `time_calls(fn: Callable[[], Any], sync: Optional[Callable[[], None]] = None, *, min_time: float = 0.5, rounds: int = ...)` | Time ``fn`` (see the module docstring); ``timer`` (seconds of one call) overrides the CPU clock. |
| `TOLERANCES` | `TOLERANCES` |  |
| `TrainingMemoryPlan` | `TrainingMemoryPlan(checkpoint: bool, micro_batches: int, limit: int, resident_bytes: int, table: list, model: Any = None, los...)` | The training-step strategy chosen by :func:`plan_training_memory`; :meth:`step` applies it. |

## axyvora.numeric

Numerical backends behind one interface: NumPy, Numba, Cython, Pythran, NumExpr, Bottleneck, CuPy, JAX and Dask, with device detection, explicit conversion and automatic selection.

| Name | Signature | Summary |
|---|---|---|
| `array_namespace` | `array_namespace(*arrays: Any) -> Any` | The NumPy-compatible module for these arrays: ``numpy``, ``cupy``, ``jax.numpy``, ``dask.array``, or ``axyvora`` for tensors (whose operations are differentiable). |
| `AUTO` | `AUTO` |  |
| `Backend` | `Backend() -> None` | One numerical backend. |
| `backend_of` | `backend_of(x: Any) -> Optional[str]` | The array family of ``x``: ``"numpy"``, ``"cupy"``, ``"jax"``, ``"dask"``, ``"axyvora"`` (a :class:`~axyvora.Tensor`) or ``"xarray"``; ``None`` for Python numbers, lists and tuples, which take the family of the arrays they are used with. |
| `BackendError` | `BackendError(/, *args, **kwargs)` | Base class of the errors raised by :mod:`axyvora.numeric`. |
| `BackendMismatch` | `BackendMismatch(/, *args, **kwargs)` | Arrays of different backends were mixed, or an array does not belong to the requested backend. |
| `backends` | `backends(family: Optional[str] = None, available: Optional[bool] = None) -> list` | Names of the registered backends, optionally of one family and/or only (un)available ones. |
| `BackendUnavailable` | `BackendUnavailable(/, *args, **kwargs)` | A backend's library, device or compiler is missing. The message says what to install. |
| `best_backend` | `best_backend(gpu: bool = True) -> str` | The array backend to move data to for speed: ``"cupy"`` with a CUDA GPU, else ``"jax"`` when JAX sees a GPU or TPU, else ``"numpy"``. Use it with :func:`to_backend` to write code that uses a GPU when there is one and runs on the CPU otherwise:: |
| `blockwise` | `blockwise(fn: Callable, *arrays: Any, out: Optional[np.ndarray] = None, max_memory: Any = 256MB, overhead: int = 4) ...)` | Apply ``fn`` to blocks of rows of NumPy arrays (including ``np.memmap``), never holding more than ``max_memory`` of data at once. |
| `ConversionError` | `ConversionError(/, *args, **kwargs)` | An explicit conversion cannot be done as asked: without a copy, or without losing precision. |
| `current_backend` | `current_backend() -> tuple` | ``(name, strict)`` of the selection in effect here. |
| `devices` | `devices() -> list` | Every device an available backend can run on: the CPU, CUDA GPUs (CuPy), JAX devices (CPU, GPU, TPU) and the workers of a connected Dask cluster. Each is a dict with at least ``backend``, ``type`` and ``id``. |
| `Dispatch` | `Dispatch(/, *args, **kwargs)` | What :func:`dispatch` did for one operation. |
| `DISTRIBUTIONS` | `DISTRIBUTIONS` |  |
| `evaluate` | `evaluate(expression: Any, local_dict: Optional[dict] = None, *, backend: Optional[str] = None, out: Any = None, max...)` | Evaluate an element-wise expression, e.g. ``evaluate("2*a + sin(b)**2", a=x, b=y)``. |
| `ExpressionError` | `ExpressionError(/, *args, **kwargs)` | The text is not a valid expression of this language. |
| `FAMILIES` | `FAMILIES` |  |
| `fft` | `fft(x: Any, n: Optional[int] = None, axis: int = -1, norm: Optional[str] = None, *, backend: Optional[str] = N...)` | ``numpy.fft.fft`` on the backend of ``x``. Automatic selection uses ``scipy.fft`` (multithreaded across independent transforms) for large NumPy inputs. |
| `FFTS` | `FFTS` |  |
| `get_backend` | `get_backend(name: str) -> Backend` | The registered backend called ``name`` (``ValueError`` listing the names if there is none). |
| `grad` | `grad(fun: Callable, argnums: ArgNums = 0, *, has_aux: bool = False, backend: Optional[str] = None) -> Callable` | Gradient of a scalar function with respect to the arguments ``argnums``. |
| `host_memory` | `host_memory(use_psutil: bool = True) -> dict` | ``{"total", "available", "source"}`` in bytes for this machine's RAM. |
| `ifft` | `ifft(x: Any, n: Optional[int] = None, axis: int = -1, norm: Optional[str] = None, *, backend: Optional[str] = N...)` | ``numpy.fft.ifft`` on the backend of ``x``. Automatic selection uses ``scipy.fft`` (multithreaded across independent transforms) for large NumPy inputs. |
| `info` | `info() -> list` | One dict per registered backend: name, family, kind, availability (and why not), version, operations, whether it compiles on first use, and the install command. |
| `irfft` | `irfft(x: Any, n: Optional[int] = None, axis: int = -1, norm: Optional[str] = None, *, backend: Optional[str] = N...)` | ``numpy.fft.irfft`` on the backend of ``x``. Automatic selection uses ``scipy.fft`` (multithreaded across independent transforms) for large NumPy inputs. |
| `jit` | `jit(fun: Optional[Callable] = None, *, backend: Optional[str] = None, **options: Any) -> Any` | Compile ``fun``: ``jax.jit``, ``numba.njit`` or ``axyvora.jit``. |
| `last_dispatch` | `last_dispatch() -> Optional[Dispatch]` | The :class:`Dispatch` record of the last operation run in this thread. |
| `matmul` | `matmul(a: Any, b: Any, *, backend: Optional[str] = None) -> Any` | Matrix product with NumPy's ``matmul`` rules, on the backend of ``a`` and ``b``. |
| `max` | `max(x: Any, axis: Any = None, *, ddof: int = 0, backend: Optional[str] = None) -> Any` | Maximum over ``axis`` (``None``: all elements) (a NaN anywhere in a slice makes it NaN), like ``numpy.max``. |
| `mean` | `mean(x: Any, axis: Any = None, *, ddof: int = 0, backend: Optional[str] = None) -> Any` | Mean over ``axis`` (``None``: all elements) (a NaN anywhere in a slice makes it NaN), like ``numpy.mean``. |
| `memory_info` | `memory_info() -> dict` | Host RAM and, when CuPy sees CUDA devices, free/total memory of each GPU. |
| `min` | `min(x: Any, axis: Any = None, *, ddof: int = 0, backend: Optional[str] = None) -> Any` | Minimum over ``axis`` (``None``: all elements) (a NaN anywhere in a slice makes it NaN), like ``numpy.min``. |
| `move_max` | `move_max(x: Any, window: int, *, axis: int = -1, min_count: Optional[int] = None, ddof: int = 0, backend: Optional[...)` | Trailing moving-window maximum along ``axis``, with Bottleneck's semantics. |
| `move_mean` | `move_mean(x: Any, window: int, *, axis: int = -1, min_count: Optional[int] = None, ddof: int = 0, backend: Optional[...)` | Trailing moving-window mean along ``axis``, with Bottleneck's semantics. |
| `move_min` | `move_min(x: Any, window: int, *, axis: int = -1, min_count: Optional[int] = None, ddof: int = 0, backend: Optional[...)` | Trailing moving-window minimum along ``axis``, with Bottleneck's semantics. |
| `move_std` | `move_std(x: Any, window: int, *, axis: int = -1, min_count: Optional[int] = None, ddof: int = 0, backend: Optional[...)` | Trailing moving-window standard deviation along ``axis``, with Bottleneck's semantics. |
| `move_sum` | `move_sum(x: Any, window: int, *, axis: int = -1, min_count: Optional[int] = None, ddof: int = 0, backend: Optional[...)` | Trailing moving-window sum along ``axis``, with Bottleneck's semantics. |
| `move_var` | `move_var(x: Any, window: int, *, axis: int = -1, min_count: Optional[int] = None, ddof: int = 0, backend: Optional[...)` | Trailing moving-window variance along ``axis``, with Bottleneck's semantics. |
| `MOVING` | `MOVING` |  |
| `nanmax` | `nanmax(x: Any, axis: Any = None, *, ddof: int = 0, backend: Optional[str] = None) -> Any` | Maximum over ``axis`` (``None``: all elements) ignoring NaNs (all-NaN slices give NaN; ``nansum`` gives 0), like ``numpy.nanmax``. |
| `nanmean` | `nanmean(x: Any, axis: Any = None, *, ddof: int = 0, backend: Optional[str] = None) -> Any` | Mean over ``axis`` (``None``: all elements) ignoring NaNs (all-NaN slices give NaN; ``nansum`` gives 0), like ``numpy.nanmean``. |
| `nanmin` | `nanmin(x: Any, axis: Any = None, *, ddof: int = 0, backend: Optional[str] = None) -> Any` | Minimum over ``axis`` (``None``: all elements) ignoring NaNs (all-NaN slices give NaN; ``nansum`` gives 0), like ``numpy.nanmin``. |
| `nanstd` | `nanstd(x: Any, axis: Any = None, *, ddof: int = 0, backend: Optional[str] = None) -> Any` | Standard deviation over ``axis`` (``None``: all elements) ignoring NaNs (all-NaN slices give NaN; ``nansum`` gives 0), like ``numpy.nanstd``. ``ddof`` is the delta degrees of freedom, as in NumPy. |
| `nansum` | `nansum(x: Any, axis: Any = None, *, ddof: int = 0, backend: Optional[str] = None) -> Any` | Sum over ``axis`` (``None``: all elements) ignoring NaNs (all-NaN slices give NaN; ``nansum`` gives 0), like ``numpy.nansum``. |
| `nanvar` | `nanvar(x: Any, axis: Any = None, *, ddof: int = 0, backend: Optional[str] = None) -> Any` | Variance over ``axis`` (``None``: all elements) ignoring NaNs (all-NaN slices give NaN; ``nansum`` gives 0), like ``numpy.nanvar``. ``ddof`` is the delta degrees of freedom, as in NumPy. |
| `normal` | `normal(shape: Any, *, loc: float = 0.0, scale: float = 1.0, seed: Any = None, dtype: Any = None, backend: Optiona...)` | Normally distributed numbers in an array of the selected backend (NumPy unless one is selected). |
| `NumericFallbackWarning` | `NumericFallbackWarning(/, *args, **kwargs)` | A selected backend could not run an operation and the family's reference backend ran instead. |
| `OPS` | `OPS` |  |
| `parse_bytes` | `parse_bytes(value: Any) -> Optional[int]` | ``512 * 2**20``, ``"512MB"``, ``"1.5 GiB"`` -> bytes (``None`` passes through). |
| `REDUCTIONS` | `REDUCTIONS` |  |
| `register` | `register(backend: Backend) -> Backend` | Add ``backend`` to the registry (replacing one of the same name) and return it. |
| `report` | `report() -> str` | A readable summary: backends (installed or not, versions), devices and memory. |
| `rfft` | `rfft(x: Any, n: Optional[int] = None, axis: int = -1, norm: Optional[str] = None, *, backend: Optional[str] = N...)` | ``numpy.fft.rfft`` on the backend of ``x``. Automatic selection uses ``scipy.fft`` (multithreaded across independent transforms) for large NumPy inputs. |
| `set_backend` | `set_backend(name: str = auto, *, strict: bool = False) -> None` | Select the backend for this process (``"auto"`` restores automatic selection). |
| `std` | `std(x: Any, axis: Any = None, *, ddof: int = 0, backend: Optional[str] = None) -> Any` | Standard deviation over ``axis`` (``None``: all elements) (a NaN anywhere in a slice makes it NaN), like ``numpy.std``. ``ddof`` is the delta degrees of freedom, as in NumPy. |
| `sum` | `sum(x: Any, axis: Any = None, *, ddof: int = 0, backend: Optional[str] = None) -> Any` | Sum over ``axis`` (``None``: all elements) (a NaN anywhere in a slice makes it NaN), like ``numpy.sum``. |
| `to_backend` | `to_backend(x: Any, backend: str, *, device: Any = None, dtype: Any = None, copy: Optional[bool] = None, chunks: Any =...)` | Convert ``x`` to the array type of ``backend`` (``"numpy"``, ``"cupy"``, ``"jax"``, ``"dask"``, ``"axyvora"``, or an accelerator name, which means its family). |
| `to_numpy` | `to_numpy(x: Any, *, dtype: Any = None, copy: Optional[bool] = None) -> np.ndarray` | ``to_backend(x, "numpy")``: bring any supported array to host memory as a NumPy array. |
| `uniform` | `uniform(shape: Any, *, low: float = 0.0, high: float = 1.0, seed: Any = None, dtype: Any = None, backend: Optional...)` | Uniform numbers in ``[low, high)``, in an array of the selected backend; see :func:`normal`. |
| `unregister` | `unregister(name: str) -> Backend` | Remove a backend added with :func:`register` (built-in backends cannot be removed). |
| `UnsupportedOperation` | `UnsupportedOperation(/, *args, **kwargs)` | The backend does not implement the operation for these arguments (raised in strict mode). |
| `use_backend` | `use_backend(name: str, *, strict: bool = False) -> Iterator[Backend]` | ``with use_backend("numba"):`` selects a backend for the block (this thread or task only). |
| `value_and_grad` | `value_and_grad(fun: Callable, argnums: ArgNums = 0, *, has_aux: bool = False, backend: Optional[str] = None) -> Callable` | Like :func:`grad`, returning ``(value, gradient)``; with ``has_aux``, ``((value, aux), gradient)``. |
| `var` | `var(x: Any, axis: Any = None, *, ddof: int = 0, backend: Optional[str] = None) -> Any` | Variance over ``axis`` (``None``: all elements) (a NaN anywhere in a slice makes it NaN), like ``numpy.var``. ``ddof`` is the delta degrees of freedom, as in NumPy. |
| `vmap` | `vmap(fun: Callable, in_axes: Any = 0, out_axes: int = 0, *, backend: Optional[str] = None) -> Callable` | Vectorize ``fun`` over an axis of its arguments. |

## axyvora.usecases

End-to-end use cases with quality gates: fraud detection, demand forecasting, predictive maintenance.

| Name | Signature | Summary |
|---|---|---|
| `batch_latency` | `batch_latency(session: Any, inputs: tuple, repeats: int = 200) -> dict` | In-process latency of an InferenceSession: median and p99 per call. |
| `expected_calibration_error` | `expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float` | Mean \|observed rate - predicted probability\| over equal-mass probability bins, weighted by size. |
| `fit_temperature` | `fit_temperature(logits: np.ndarray, y: np.ndarray) -> float` | Temperature scaling for a binary logit: the T minimising the validation log-loss (grid + refine). |
| `load_test` | `load_test(call: Callable[[int], Any], clients: int = 8, per_client: int = 50) -> dict` | Run ``call(i)`` from ``clients`` threads; returns throughput, latency percentiles and errors. |
| `main` | `main(run: Callable[..., Report], argv: Optional[list] = None) -> Optional[Report]` | Command-line entry point shared by the use cases. |
| `names` | `names() -> list` | The use cases in this package: module names, sorted. |
| `parity` | `parity(session: Any, model: Any, inputs: tuple) -> float` | Max \|exported - eager\| over the outputs for the given inputs. |
| `Report` | `Report(name: str, title: str, quick: bool) -> None` | Metrics, timings and pass/fail gates of one use-case run. |
| `run` | `run(name: str, quick: bool = False, workdir: Optional[str] = None) -> Report` | Run the use case ``name`` in this process and return its :class:`Report`. |
| `workdir_for` | `workdir_for(name: str, workdir: Optional[str]) -> str` |  |

## axyvora.supplychain

Verified installs: installers, offline (air-gapped) bundles with hash-pinned locks, checksums and SBOMs.

| Name | Signature | Summary |
|---|---|---|
| `Bundle` | `Bundle(path: str) -> None` | A bundle on disk: ``path``, what it was made for (``info``, from ``bundle.json``) and its wheels. |
| `BundleError` | `BundleError(/, *args, **kwargs)` | A bundle could not be made (a download, the resolution or a checksum failed). |
| `create_bundle` | `create_bundle(outdir: str, *, python: Optional[str] = None, target: Optional[str] = None, runtime: bool = False, small: ...)` | Make an offline bundle in ``outdir`` for ``python`` (``"3.12"``; default: this one) on ``target`` (a :data:`TARGETS` name; default: this machine). |
| `current_target` | `current_target() -> str` | This machine's entry in :data:`TARGETS` (``ValueError`` on another platform, such as Alpine). |
| `installers` | `installers(outdir: str, repo: Optional[str] = None, version: Optional[str] = None, *, require_repo: bool = True) -> list` | Write ``install.sh`` and ``install.ps1`` for ``version`` (default: this one) of ``repo`` (default: the GitHub repository in this package's metadata) into ``outdir``; returns the paths. |
| `read_sha256sums` | `read_sha256sums(path: str) -> dict` | ``{relative path: sha256}`` from a ``SHA256SUMS`` file (``sha256sum`` and ``shasum`` formats). |
| `render_installer` | `render_installer(name: str, repo: Optional[str], version: str) -> str` | The text of ``install.sh`` or ``install.ps1`` for release ``version`` of GitHub repository ``repo`` (``None`` leaves it open: the script then asks git, or needs ``--base-url``). |
| `sbom` | `sbom(bundle: Optional[str] = None) -> dict` | A CycloneDX 1.5 SBOM (a JSON-ready dict) of the wheels in ``bundle``, or of the packages installed in this environment. It has every component's name, version, purl, licence and author, SHA-256 hashes for bundled wheels, and who depends on whom: the NTIA minimum elements. |
| `sha256_file` | `sha256_file(path: str) -> str` | Hex SHA-256 of a file, read in 1 MiB blocks. |
| `TARGETS` | `TARGETS` |  |
| `verify_bundle` | `verify_bundle(path: str) -> list` | Problems with the bundle at ``path`` (``[]`` when every file matches ``SHA256SUMS``, every wheel is listed there, and ``requirements.lock`` pins each wheel by the hash it has). |
| `write_sha256sums` | `write_sha256sums(root: str, files: Iterable[str], name: str = SHA256SUMS) -> str` | Write ``<sha256>  <path>`` lines (paths relative to ``root``, with ``/``) in the ``sha256sum`` format. |

## axyvora.audit

Model audit: parameter statistics and health findings, version diffs, decompile .axm/.onnx to editable Python and compile it back, an HTML parameter explorer.

| Name | Signature | Summary |
|---|---|---|
| `check_decompiled` | `check_decompiled(path: str) -> str` | What ``python model.py`` prints: the file runs, and exports again to an equivalent program. |
| `compile_model` | `compile_model(source: Any, out: str, *, example_inputs: Any = None, onnx: Optional[str] = None, **export_kwargs: Any) ->...)` | Export a model to ``out`` (``.axm``), and to ``onnx`` too if given. ``source`` is a Python file defining ``build() -> (model, example_inputs)`` (and optionally ``EXPORT``, keyword arguments for :func:`axyvora.export`), as :func:`decompile` writes, or a module with ``example_inputs``. Returns the :class:`~axyvora.deploy.ExportedProgram`. Compiling a file runs its code. |
| `decompile` | `decompile(source: Any, outdir: str, *, example_inputs: Any = None, check: bool = True, title: Optional[str] = None) ...)` | Write ``outdir/model.py`` (an ``nn.Module`` whose ``forward`` is the exported graph, one operation per line with its shape) and ``outdir/weights.safetensors``. |
| `Decompiled` | `Decompiled(path: str, weights: str, program: Any, example_inputs: list, dims: dict) -> None` | A decompiled model on disk: ``path`` (the Python file), ``weights`` (its safetensors file) and the ``source`` text. :meth:`check` compares it with the exported model. |
| `diff` | `diff(a: Any, b: Any, *, atol: float = 0.0, rtol: float = 0.0) -> ParameterDiff` | Compare the parameters of two models (anything :func:`load_parameters` reads). A value counts as changed when ``\|b - a\| > atol + rtol * \|a\|``; ``rel_l2`` is ``\|\|b - a\|\| / \|\|a\|\|``. |
| `Finding` | `Finding(severity: str, name: str, message: str) -> None` | One observation about the parameters: ``severity`` is ``critical``, ``warning`` or ``info``. |
| `load_parameters` | `load_parameters(source: Any) -> dict` | ``{name: array}`` of a model's parameters, from an ``nn.Module`` (its state dict), an ``.axm`` or ``.onnx`` file, an :class:`~axyvora.deploy.ExportedProgram`, a ``.safetensors`` or ``.npz`` checkpoint (``axyvora.save``), or a dict of arrays or tensors (nested dicts are flattened with dots). |
| `op` | `op(name: str, *inputs: Any, **attrs: Any) -> Any` | Apply the Axyvora operator ``name`` (as recorded in exported graphs) to tensors. It is the same function the ``.axm`` file runs, and it is differentiable, so decompiled models can be trained. |
| `outputs` | `outputs(tree_json: Any, values: list) -> Any` | Arrange flat outputs in the structure the model returned when it was exported. |
| `ParameterDiff` | `ParameterDiff(a: str, b: str, changes: list) -> None` | Tensor-by-tensor differences between two models (matched by name). |
| `ParameterReport` | `ParameterReport(source: str, tensors: list) -> None` | Statistics of every tensor of a model, totals per module, and findings. |
| `place` | `place(module: Any, dotted: str, array: np.ndarray, trainable: bool = True) -> None` | Register ``array`` on ``module`` under the dotted name ``dotted`` (``"encoder.0.weight"``), creating plain container modules on the way, so ``state_dict()`` keeps the exported names. |
| `stats` | `stats(source: Any, *, bins: int = 48) -> ParameterReport` | Statistics, totals and findings for every parameter of ``source`` (see :func:`load_parameters`). |
| `TensorChange` | `TensorChange(name: str, status: str, shape_a=None, shape_b=None, max_abs=None, rel_l2=None, cosine=None, changed_fracti...)` | How one tensor differs between two models. ``status``: ``same``, ``changed``, ``reshaped``, ``added`` (only in the second) or ``removed`` (only in the first). |
| `tensors` | `tensors(module: Any) -> dict` | ``{dotted name: tensor}`` of a module's parameters and buffers (what the generated code reads). |
| `TensorStats` | `TensorStats(name: str, arr: np.ndarray, bins: int = 48) -> None` | Statistics of one tensor. Moments are exact (float64, streamed); the histogram is of at most :data:`HIST_SAMPLE` values taken at a fixed stride (``sampled`` says so). |
| `to_html` | `to_html(report: Any, path: Optional[str] = None, *, diff: Optional[ParameterDiff] = None) -> str` | A self-contained HTML page for a :class:`ParameterReport` (or anything :func:`stats` reads): summary tiles, findings, parameters per module, a sortable and filterable table of every tensor, and for the selected tensor its statistics, a histogram of its values and a heatmap of its weights. With ``diff`` (a :class:`ParameterDiff`) it also shows what changed. Written to ``path`` if given; returns the text. The page has no external assets (it works offline), and names from the model are only ever inserted as text. |
