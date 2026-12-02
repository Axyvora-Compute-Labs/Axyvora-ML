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
  communication. Good for multi-core machines and small clusters, not for large GPU clusters. No model/tensor
  parallelism, no elastic membership changes (a restart re-forms the group with the same size).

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
