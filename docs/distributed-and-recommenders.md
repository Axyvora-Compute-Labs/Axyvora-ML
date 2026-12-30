# Distributed training and recommender systems

## Data-parallel training (`ax.distributed`)

```python
from axyvora import distributed as dist

def train():                                     # runs in every rank
    model = make_model()
    ddp = dist.DistributedDataParallel(model)    # rank 0's weights are broadcast
    opt = ax.optim.SGD(model.parameters(), lr=0.1)
    sampler = dist.DistributedSampler(len(x), seed=0)
    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        for b in batches(list(sampler)):
            loss = loss_fn(ddp(x[b]), y[b])
            opt.zero_grad(); loss.backward()
            ddp.sync_gradients()                  # one ring all-reduce of all gradients
            opt.step()
    dist.save_on_rank0("ckpt.axs", {"model": model.state_dict()})

if __name__ == "__main__":
    dist.launch(train, nprocs=4, max_restarts=1)
```

* **Collectives:** `all_reduce` (sum / mean / max / min / prod; ring reduce-scatter + all-gather, so each rank
  sends ~2× the data regardless of the number of ranks), `broadcast`, `all_gather`, `barrier`. They accept
  NumPy arrays and tensors (in place).
* **Process groups:** `init_process_group(rank, world_size, master_addr, master_port)` (defaults from
  `AXYVORA_RANK`, `AXYVORA_WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT`) — use it directly to run across machines;
  `launch` sets everything up for one machine.
* **Correctness:** with equal shards, DDP training produces the same weights as single-process training on the
  union of the shards (tested to 1e-6; example 27: 7e-7 after 5 epochs) and identical weights on every rank.
* **Faults:** collectives raise `DistributedError` after `timeout` seconds instead of hanging when a peer dies;
  `launch` reports the root-cause traceback (secondary "peer closed" errors are listed after it), terminates
  the remaining ranks and restarts the job up to `max_restarts` times (resume from your checkpoint).
* **Limitations:** TCP transport through host memory (no NCCL / RDMA); GPU tensors are copied to the host for
  communication. Good for multi-core machines and small clusters, not for large GPU clusters. Tensor
  parallelism is available (`distributed.tensor_parallel`: `ColumnParallelLinear`, `RowParallelLinear`, see
  [Advanced capabilities](advanced.md)), and so is [pipeline parallelism](#pipeline-parallelism). There are no
  elastic membership changes (a restart re-forms the group with the same size).

### Sharded checkpoints

```python
from axyvora.distributed import latest_checkpoint, load_sharded, save_sharded

save_sharded(f"ckpt/step-{step:07d}", model, optimizer, extra={"step": step})   # every rank calls it
...
path = latest_checkpoint("ckpt")              # newest complete checkpoint (a crash mid-save is skipped)
extra = load_sharded(path, model, optimizer)  # on any number of ranks
```

**What is saved.** Each rank writes its own `rank-XXXXX-of-XXXXX.safetensors`. A tensor-parallel
weight is saved as its shards; tensors that every rank holds are spread over the ranks, so no rank
writes the whole model. Rank 0 then writes `manifest.json` atomically after a barrier. A checkpoint
without its manifest is incomplete: it is never loaded, and `latest_checkpoint` skips it. Saving to the
same path again keeps the old checkpoint complete until the new one is (this needs room for both).
`sharding_spec(model)` detects the sharded axes of `ColumnParallelLinear` / `RowParallelLinear`; pass
`shard_axes=` for other layouts.

**Loading on a different number of ranks.** Each rank reads only the slices it needs, through
memory maps. So a checkpoint saved on 2 ranks loads on 1 or 4. Optimizer state (Adam moments) is
resharded with its parameter, and `load_sharded(path)` without a model returns the full tensors.
Shape mismatches and missing keys raise errors unless `strict=False`.

**Speed.** On one process with a 48 MB model, saving ran at 1.0 GB/s and loading at 6.2 GB/s.
`ax.save` / `ax.load` of the state dict ran at 0.5 to 0.96 GB/s (it varied between runs) and 3.2 GB/s.

### Pipeline parallelism

`distributed.pipeline_parallel` cuts an `nn.Sequential` into consecutive stages, one per rank. It
splits each batch into micro-batches that flow through the stages, so the ranks work on different
micro-batches at the same time:

```python
from axyvora.distributed import pipeline_parallel as pp

def train():                                           # runs in every rank
    ax.manual_seed(0)                                  # every rank builds the same model
    pipe = pp.parallelize(make_model(), micro_batches=4, loss_fn=F.cross_entropy)
    opt = ax.optim.AdamW(pipe.parameters(), lr=1e-3)   # this rank's stage only
    for x, y in batches:                               # every rank passes the same batch
        loss = pipe.train_step(x, y, optimizer=opt)    # the batch loss, on every rank
    out = pipe.predict(x_test)                         # the outputs on the last rank, None elsewhere

if __name__ == "__main__":
    dist.launch(train, nprocs=4)
```

* **Schedules:** `schedule="1f1b"` (the default) alternates forward and backward passes after a
  warm-up, so stage `s` of `n` keeps at most `n - s` micro-batches of activations. `"gpipe"` runs all
  forward passes first, so every stage keeps all of them.
* **Same result as one process:** the gradients equal those of one full-batch step on one process,
  also when the batch does not divide evenly (each micro-batch's loss is weighted by its size). The
  tests check this on 2, 3 and 4 processes with both schedules, and over several optimizer steps.
* **Splitting:** `balance="params"` (the default) evens out the parameters, `balance="time"` times
  each layer on `example_input`, and a list such as `[3, 2, 2, 1]` gives the layer counts. Rank 0
  decides the split and sends it to the others. The stages keep the model's parameter names, so
  `pipe.load_state_dict(full_state_dict)` loads a stage from a whole-model checkpoint.
* **Clipping:** `pipe.clip_grad_norm_(max_norm)` clips with the norm over all stages. Call it on every
  rank: `opt.zero_grad()`, `pipe.train_step(x, y)`, `pipe.clip_grad_norm_(1.0)`, `opt.step()`.
* **Limits:** one pipeline spans the whole group, so there is no data parallelism across pipelines and no
  interleaved schedule. A stage boundary carries one tensor, and BatchNorm sees micro-batches. A stage
  waits for its neighbours at most the group's `timeout`, so set it above your step time.

**Measured on one CPU.** These ran on an 8-core arm64 Mac in Low Power Mode, with
`python benchmarks/features.py --only pipeline_parallel`. The model was 8 × (`Linear(1024, 1024)`,
`GELU`) at batch 256. Speeds are relative to one process in the same run, and the ranges cover two
or three runs:

| Setup | Speed | Parameters per rank | Peak traced memory per rank |
|---|---|---|---|
| One process, full batch | 1 (40.5 to 53.9 ms a step) | 32.1 MiB | 49.1 MiB |
| One process, 8 micro-batches | 0.39 to 0.53 | 32.1 MiB | |
| 2 stages, 1F1B, 8 micro-batches | 0.53 to 0.76 | 16.1 MiB | 38.3 MiB |
| 4 stages, 1F1B, 8 micro-batches | 0.48 to 0.84 | 8.0 MiB | 22.8 MiB |
| 4 stages, GPipe, 8 micro-batches | 0.46 to 0.82 | 8.0 MiB | 27.9 MiB |
| 4 stages, 1F1B, 2 micro-batches | 0.92 to 1.04 | 8.0 MiB | 24.1 MiB |

On one machine, pipeline parallelism divides memory, not time. Each of 4 ranks holds a quarter of
the weights, but no setup ran faster than one process. More micro-batches shrink the idle bubble,
but their matrix products are smaller and less efficient: on this CPU, 8 micro-batches alone made
one process about half as fast, and 2 micro-batches were the fastest pipeline. Measure a few values
for your model. Pipeline parallelism is for a model that does not fit in one process or on one
device.

## Recommender systems (`ax.recommender`)

* **Sparse embeddings:** `SparseEmbedding` and `EmbeddingBag` (sum / mean / max) never materialise a dense
  gradient for the table — backward records only the used rows — and `SparseSGD`, `SparseAdagrad` and
  `SparseAdam` (lazy, matches `torch.optim.SparseAdam`, tested) update only those rows. Use a dense optimizer
  for the other parameters (`rs.dense_parameters(model)`).
* **Feature columns:** `NumericColumn` (standard / min-max, NaN fill), `CategoricalColumn` (vocabulary with
  hashed out-of-vocabulary buckets), `HashedColumn`, `BucketizedColumn` (fixed or quantile boundaries),
  `CrossedColumn`; `FeatureSpace.fit/transform` and `DenseFeatures` (numeric + one sparse embedding per column).
* **Models:** `MatrixFactorization`, `FactorizationMachine` (O(fields × dim) pairwise term, tested against the
  brute-force sum), `TwoTower` (normalised towers, in-batch softmax).
* **Evaluation:** `precision_at_k`, `recall_at_k`, `ndcg_at_k`, `average_precision_at_k`, `hit_rate_at_k`,
  `mrr`, `ranking_report`, `recommend_top_k` (excluding seen items), `leave_last_out`, `sample_negatives`.

Example 28: matrix factorisation (test RMSE 0.46 vs 2.00 for the mean), two-tower retrieval (hit rate@10 0.63
vs 0.04 random) and a factorisation machine over feature columns for click prediction (ROC-AUC 0.72; the true
click model scores 0.74).
