# Advanced capabilities

This page covers the 30 capabilities added in ROADMAP §15. For each one it gives the module, a
minimal example, the dependencies and the known limits. Measured results are in
[BENCHMARKS.md](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/BENCHMARKS.md) (Run 4), and
examples 29–33 run every area end to end.

Everything runs on NumPy. Optional packages speed some things up or unlock hardware:

| Package | What it enables |
|---|---|
| SciPy | faster sparse products |
| `threadpoolctl` | BLAS thread control |
| CuPy | GPU arrays |
| Triton | compiling the generated Triton kernels |
| `pynvml` | GPU energy counters |
| `onnxruntime` | `opcheck` ONNX execution |
| Gymnasium | other RL environments |

Without these packages the code paths that need them are skipped or report what is missing.

The thirty capabilities were built in seven milestones; an arrow means "builds on":

```mermaid
flowchart LR
    subgraph M1["1. Core"]
        dyn["dynamic jit"]
        amp["autocast"]
        ckpt["checkpointing"]
        sparse["sparse tensors"]
        sdk["custom-op SDK"]
    end
    subgraph M2["2. LLM serving"]
        paged["paged KV cache"] --> prefix["prefix caching"] --> cb["continuous batching"] --> mlora["multi-LoRA"]
        spec["speculative decoding"]
    end
    subgraph M3["3. Systems"]
        pool["memory pool"] --> hw["hardware scheduling"] --> autotune["compiler autotuning"]
        tp["tensor parallelism"]
        triton["Triton codegen"]
    end
    subgraph M4["4. Model optimisation"]
        kd["distillation"]
        prune["pruning"]
        nas["NAS"]
        ptune["parallel tuning"]
    end
    subgraph M5["5. Learning paradigms"]
        fed["federated, split"]
        gnn["GNNs"]
        ts["time series"]
        online["online learning"]
        rl["RL"]
    end
    subgraph M6["6. Applications"]
        vdb["vector DB"] --> rag["RAG"]
        mm["multimodal"]
        syn["synthetic data"]
    end
    subgraph M7["7. Governance"]
        wm["watermarks, lineage"]
        energy["energy, carbon"]
    end
    sparse --> gnn
    ptune --> nas
```

## 1. Core

**Dynamic computation graphs in `ax.jit`.** Eager mode was always define-by-run. Now `jit` also
compiles Python control flow that depends on tensor values (`if x.sum() > 0`,
`while err > tol`, `range(int(n))`). Every value Python reads while tracing becomes a *guard*.
The graph replays only while the guards hold, and a new specialisation is traced when one fails.
Guards are checked as soon as they are computed. After `max_specializations` paths for one input
signature, the function runs eagerly. `ax.export` stays strict, because an exported file has no
Python to fall back on.

```python
@ax.jit
def newton_sqrt(y):
    x = y
    while (x * x - y).abs().max() > 1e-9:
        x = 0.5 * (x + y / x)
    return x
newton_sqrt.stats, newton_sqrt.num_specializations
```

**Automatic mixed precision.** `ax.amp.autocast(dtype=float16)` gives op-level casting with
`torch.autocast` semantics:
- matmul, linear, einsum, convolution and attention run in float16;
- exp, log, softmax, reductions and normalisation run in float32;
- parameter casts are cached, and gradients reach the float32 parameters.

Combine it with `amp.GradScaler`. On the NumPy backend float16 matrix products run on the float32
BLAS (rounded back to float16) and elementwise float16 math is emulated: it saves activation memory,
but it is slower than float32.

**Gradient checkpointing.**
- `ax.func.checkpoint(fn, *args)` (existing) recomputes activations in backward instead of storing them.
- `ax.func.checkpoint_sequential(layers, segments, x)` checkpoints a sequence of layers in chunks.
- `model.gradient_checkpointing_enable()` switches it on for `nn.Sequential`, `TransformerEncoder`
  and `llm.CausalLM`.

`checkpoint` now also works when no input requires a gradient; before, parameters inside the
checkpointed function were silently left without gradients.

**Sparse tensors.** `ax.sparse` provides COO and CSR matrices. `A @ X` is one differentiable
primitive, with gradients for both the values and the dense operand, and second-order gradients
work. Also available: `coalesce`, `to_dense`, `T`, `+`, scalar `*`, `sparse.sum` and SciPy
conversion. Only 2-D matrices are supported. SciPy is optional and gives the faster path.

**Custom operator SDK.** `ax.library.custom_op("ns::name")` defines a primitive from NumPy (or
CuPy, or any) code. Add a gradient with `@op.register_backward`. `ax.library.opcheck` tests that
the forward is deterministic, the attributes are serialisable, the gradients match finite
differences, and `jit`, `.axm` and ONNX give the same results.

Without a lowering, an op exports to ONNX as a node in a custom domain. `@op.register_onnx` lowers
it to standard ops instead. Packages can ship ops as `axyvora.ops` entry-point plugins, which model
loading tries automatically.

## 2. LLM serving (`axyvora.llm`)

`LLMEngine` implements these four features:

- **PagedAttention.** KV blocks live in a shared pool, and each sequence keeps a block table.
- **Prefix caching.** Full blocks are hash-chained and reference-counted, so later requests reuse
  them; idle blocks are evicted least recently used first.
- **Continuous batching.** Scheduling happens every iteration: requests are admitted when there is
  room, and when the pool runs out a sequence is preempted and recomputed later.
- **Multi-LoRA.** Each request can name its own adapter inside one batch. `finetune.multi_adapter_batch`
  is available for custom loops.

One `engine.step()` is one scheduling iteration:

```mermaid
flowchart TB
    step(["engine.step()"]) --> admit{"waiting requests and<br/>free slots, token budget,<br/>blocks for the prompt?"}
    admit -- yes --> lookup["look up prompt blocks<br/>in the prefix cache<br/>(hash chain, ref counts)"]
    lookup --> prefill["prefill only the<br/>uncached tokens"]
    prefill --> admit
    admit -- no --> decode["decode: every running<br/>sequence advances one token,<br/>each with its own LoRA adapter"]
    decode --> full{"KV pool<br/>exhausted?"}
    full -- yes --> preempt["preempt the newest sequence:<br/>free its blocks, requeue it<br/>(recomputed later)"]
    preempt --> decode
    full -- no --> finish["finished sequences leave;<br/>their full blocks stay cached (LRU)"]
    finish --> outputs(["RequestOutputs"])
```

Greedy outputs equal `generate()` token for token (tested with preemption and with prefix hits).

```python
engine = LLMEngine(model, block_size=16, max_num_seqs=32)
results = engine.generate(prompts, SamplingParams(max_new_tokens=64), adapters=["a", None, "b"])
```

**Speculative decoding.** `speculative_generate(target, draft, ids, num_speculative_tokens=k)`
verifies k drafted tokens in one target pass. Greedy output is identical to the target alone.
Sampling is distributed exactly like the target, using the Leviathan et al. rejection rule; this
is tested statistically.

Limits:
- The engine gathers each sequence's blocks into a contiguous array instead of using a custom
  paged kernel. Its gains are capacity, prefix reuse and batching.
- Speculative decoding runs with batch size 1.
- On this CPU backend speculative decoding measured *slower* (0.7–0.8×), because verifying
  k + 1 tokens costs nearly as much as decoding them.

## 3. Systems

**CUDA and Triton.**
- The existing CuPy backend and CUDA code generation for fused element-wise kernels are unchanged.
- `compiler.codegen.triton_source(program, n)` now also emits a Triton kernel for the same fused
  programs. The tests check it on CPU by executing it against a NumPy stand-in for
  `triton.language`.
- `triton_kernel` compiles and launches it on PyTorch CUDA tensors.

Hardware-gated: this was not run, because there is no GPU here.

**Tensor parallelism.** `distributed.tensor_parallel` provides `ColumnParallelLinear`,
`RowParallelLinear`, `parallelize_mlp` and `parallelize_llm`, in the Megatron style: one
all-reduce per layer pair in each direction. This was tested on 2 and 4 CPU processes against the
unsharded model.

Multi-GPU runs work by giving each rank its own device, but the collectives go through host TCP
rather than NCCL, so they are bandwidth-limited.

**Memory pooling.** `ax.memory.CachingAllocator` is a size-class caching allocator (host or CuPy).
It provides pool statistics, peak tracking, a cache byte limit and scoped release. It showed no
speed-up on macOS, whose system allocator already caches large blocks.

**Hardware-aware scheduling.**
- `ax.hardware.inventory()` reports the CPU and its core types, memory, the BLAS library and any GPUs.
- `plan_batch_size` picks the batch with the highest measured throughput within a latency budget.
- `choose_device` measures each available device.
- `best_num_threads` needs `threadpoolctl`.

**Compiler autotuning.** `ax.compile(model, autotune=x)` (or `compiler.autotune`) runs a staged
search over pass pipelines, the attention block size and BLAS threads. Each candidate's output is
checked against the default configuration, and results are cached per graph and machine.

## 4. Model optimisation

**Knowledge distillation (`ax.distill`).** It provides the `kd_loss` loss (Hinton, T²-scaled KL),
`feature_loss` (FitNets), and a `Distiller` with `DistillationTrainer`. The teacher is frozen and
not saved with the student. `alpha=0` distils from unlabelled data.

**Pruning (`ax.prune`).**
- `magnitude` prunes per layer or globally.
- `n_m_sparsity` gives 2:4 sparsity. It saves no compute on CPU; it prepares models for sparse
  tensor cores.
- `GradualPruning` applies the cubic schedule of Zhu & Gupta.
- `prune_channels` does structured pruning: it physically removes neurons and channels across
  BatchNorm, activations, pooling and `Flatten` in an `nn.Sequential`, so models are smaller and
  faster on any hardware.

**Neural architecture search (`ax.nas`).**
- `search` trains each candidate on its own, with parameter and latency constraints (violators are
  rejected before training), the evolution or TPE samplers, and a Pareto front.
- `ElasticMLP` with `train_supernet` and `search_subnets` is one-shot weight sharing in the
  Once-for-All / SPOS style. `extract` produces an exact standalone sub-network.

The one-shot search covers MLPs only.

**Hyperparameter optimisation (`ax.tune`)** gains:
- `EvolutionSampler` (regularised evolution);
- `n_jobs` parallel trials (threads; NumPy releases the GIL in BLAS);
- every metric returned by the objective (`trial.metrics`);
- `Study.pareto_front`.

## 5. Learning paradigms

**Federated and split learning (`ax.federated`).**
- Aggregation: FedAvg and FedProx, plus robust median and trimmed mean.
- Secure aggregation with pairwise masks that cancel in the sum, up to float64 rounding (no recovery
  for dropped clients).
- DP-FedAvg with update clipping and noise that covers the client with the largest weight (FedAvg and
  FedProx only); account for the privacy budget with `ax.privacy`.
- Communication is measured in bytes.
- Split learning exchanges activations and gradients as messages, and gives exactly the same
  gradients as central training.

All of this is a simulation in one process, with real message serialisation. In particular the masks of
secure aggregation come from the client ids and the round number: a deployment needs a key agreement
between the clients instead, so that the server cannot compute them.

```mermaid
sequenceDiagram
    participant S as FederatedServer
    participant A as client A
    participant B as client B
    S->>A: global weights (bytes)
    S->>B: global weights (bytes)
    A->>A: local epochs (FedProx: + mu/2 ||w - w_global||^2)
    B->>B: local epochs
    A->>A: clip update, add mask +m_AB
    B->>B: clip update, add mask -m_AB
    A->>S: masked update
    B->>S: masked update
    S->>S: sum the updates (the masks cancel) and add DP noise, or take the median or trimmed mean
    S->>S: new global weights, bytes sent recorded
```

**Graph neural networks (`ax.gnn`).** `Graph`, `batch_graphs`, `GCNConv`, `SAGEConv` (mean, sum
or max), `GATConv` (multi-head), global pooling and a stochastic-block-model generator. GCN and
GAT match dense reference formulas.

**Time series (`ax.timeseries`).**
- Data and baselines: windowing, the naive and seasonal-naive forecasts, and Holt-Winters.
- Models: `DLinear` and `NBeats`, both channel-independent.
- Metrics and evaluation: MAE, RMSE, MAPE, sMAPE and MASE, plus rolling-origin `backtest`.

**Online learning (`ax.online`).**
- Drift detection: `ADWIN` (one- or two-sided) and `PageHinkley`.
- `OnlineLearner`, which replays recent samples and reacts to drift; clearing stale replay data
  was the reaction that measured best.
- `prequential` (test-then-train) evaluation.
- Welford statistics.

**Reinforcement learning (`ax.rl`).**
- Environments: a Gymnasium-API `CartPole` (same dynamics and termination as `CartPole-v1`) and `GridWorld`.
- `SyncVectorEnv`, `ReplayBuffer`.
- `DQN` (double-Q, target network) and `PPO` (clipped objective, GAE, vectorised rollouts).

Discrete actions only.

## 6. AI applications

**Vector database (`ax.vectordb`).**
- Indexes: `FlatIndex` (exact), `IVFIndex` (k-means partitions) and `HNSWIndex` (pure Python: good
  recall, but slow to build and slower than batched exact search at 20k vectors).
- `VectorStore` adds ids, metadata filters (equality, any-of, or a callable), deletes, and
  persistence as `.npz` + JSON without pickle. Threads may search it while others change it.
- Deleted vectors leave memory once there are more than 1,000 of them and they outnumber the live
  ones. For an HNSW index that `delete` call rebuilds the graph, which takes as long as adding the
  live vectors again.

No FAISS, Chroma or Qdrant adapters.

**RAG (`ax.rag`).**
- Documents: loading and recursive chunking with overlap.
- Retrieval: BM25, `HashingEmbedder` (lexical baseline; plug in a neural encoder for semantics),
  `DenseRetriever`, and `HybridRetriever` (reciprocal rank fusion).
- `RAGPipeline` builds prompts with numbered citations; `llm_generator` wraps a `CausalLM`.
- `evaluate_retrieval` reports recall, MRR and nDCG.

```mermaid
flowchart LR
    docs["load_documents"] --> chunks["chunk_documents<br/>recursive, overlapping"]
    chunks --> bm25["BM25"]
    chunks --> dense["DenseRetriever<br/>embedder + vector index"]
    q(["question"]) --> bm25 & dense
    bm25 --> rrf["HybridRetriever<br/>reciprocal rank fusion"]
    dense --> rrf
    rrf --> prompt["RAGPipeline: prompt with<br/>numbered sources"]
    prompt --> gen["generator<br/>llm_generator or any function"]
    gen --> answer(["Answer: text + cited chunks"])
```

**Multimodal (`ax.multimodal`).** `VisionTransformer`, `TextEncoder`, `CLIP` (symmetric InfoNCE
with a learnable temperature, and zero-shot classification) and `char_tokenize`.

**Synthetic data (`ax.synthetic`).**
- `GaussianCopula` for mixed tables, and `smote`.
- Evaluation: `fidelity_report` (KS, TVD, correlation gap), `tstr` utility, and
  `distance_to_closest_record` as a privacy check.

The copula is not differentially private and does not model interactions such as XOR.

## 7. Governance and operations

**Watermarking and lineage (`ax.watermark`).**
- `TextWatermark` implements Kirchenbauer et al.: a `logits_processor` for `generate`, and a
  z-test `detect` that needs only the key.
- `WeightWatermark` implements Uchida et al.: a training regulariser, then bit extraction.
- `LineageRecord` holds the model and dataset fingerprints, git commit, parent, parameters and
  metrics. It is signed with HMAC and verified against the weights; `lineage_chain` checks parentage.

**Energy and carbon (`ax.energy`).**
- `track()` and `EnergyCallback`.
- Linux RAPL and NVIDIA NVML counters are *measured*.
- Elsewhere, CPU seconds × `watts_per_core` is reported as `method: "estimate"`, `measured: False`.
- Carbon = kWh × `carbon_intensity`. The default is 475 gCO2e/kWh, an approximate global
  average; set your own.
