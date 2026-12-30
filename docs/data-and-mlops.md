# Data pipelines and MLOps

## Data loading with worker processes

For a `tf.data`-style chained pipeline (`map` on threads, `shuffle`, `padded_batch` / `ragged_batch`,
`prefetch`, `cache`), see `ax.data.Pipeline` in [Coming from TensorFlow](tensorflow-style.md#input-pipelines).

```python
loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=4, worker_type="process",
                    persistent_workers=True, transform=augment)
for epoch in range(epochs):
    for x, y in loader:
        ...
loader.close()
```

| `worker_type` | Use when | Notes |
|---|---|---|
| `"thread"` (default) | loading is NumPy-bound (slicing arrays, `np.load`) | no start-up cost; threads share the GIL, so Python-heavy loading does not speed up |
| `"process"` | per-sample Python work: decoding, tokenising, Python augmentation | each worker is a process; **use `persistent_workers=True`** — starting a worker costs ~0.5 s, which otherwise dominates short epochs |

Process workers keep the exact batch order of single-process loading, get distinct seeds (NumPy's legacy
global RNG is seeded per worker too, so random augmentations differ between workers), re-raise worker
exceptions with the worker's traceback (`axyvora.data.WorkerError`), detect crashed workers, and shut down
when iteration stops early. The dataset, `collate_fn` and `transform` must be picklable (module-level
classes/functions), and — with the `spawn` start method used on macOS and Windows — the script must guard its
entry point with `if __name__ == "__main__":`. Inside a worker, `axyvora.data.get_worker_info()` returns
`(id, num_workers, seed, dataset)`.

Measured on an Apple M-series laptop, 2,048 samples whose loading runs a pure-Python loop
([BENCHMARKS.md](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/BENCHMARKS.md#data-loading)):
no workers 1,052 ms/epoch, 4 threads 1,091 ms, 4 processes 3,801 ms (re-spawned every epoch), **4 persistent
processes 497 ms**.

## Streaming and sharded datasets

```python
from axyvora.data import ShardedDataset, write_shards

write_shards((images, labels), "data/train", samples_per_shard=10_000)       # .npz shards
ds = ShardedDataset("data/train/*.npz", shuffle_shards=True, shuffle_buffer=10_000, seed=0)
loader = DataLoader(ds, batch_size=128, num_workers=4, worker_type="process")    # needs 4 shards or more
for epoch in range(epochs):
    ds.set_epoch(epoch)                 # new shard order and shuffle buffer per epoch
    for x, y in loader: ...
```

* Readers for `.npz`/`.npy` (rows of arrays), `.jsonl` (dicts), `.csv` (dicts of strings), `.txt` (lines), or any
  `reader=path -> iterator`.
* Shards are split across **distributed ranks** (`rank`, `world_size`, defaulting to `AXYVORA_RANK` /
  `AXYVORA_WORLD_SIZE`) and across **loader workers**, so each sample is read exactly once per epoch.
  Write at least ranks × workers shards: with fewer, iterating raises an error that says so.
  `drop_uneven=True` gives every rank the same number of shards (keeps distributed steps in lockstep).
* The worker processes of a streaming dataset start anew every epoch, which is how `set_epoch` reaches them.
  `persistent_workers=True` keeps only the workers of datasets with `__getitem__` alive.
* Memory use is one shard plus the shuffle buffer per worker.
* `StreamingDataset(source)` applies the same splitting, shuffle buffer and transform to any re-iterable source
  (a function that opens a file, a database cursor, an HTTP stream).

## Datasets and augmentation

* `datasets.CIFAR10(train=True)` — 50k/10k 3×32×32 images, from the *binary* CIFAR distribution (no pickles
  are loaded), MD5-verified, cached as `.npz`.
* `datasets.IMDB(train=True, tokenizer=None, max_length=None)` — 25k/25k movie reviews, `(text, label)` or
  token ids; reviews are extracted once from the MD5-verified archive into a `.jsonl` cache.
* `MNIST`, `FashionMNIST` and synthetic generators as before.
* Transforms (batched `(N, C, H, W)` or single samples): `RandomCrop`, `RandomHorizontalFlip`,
  `RandomVerticalFlip`, `RandomErasing`, `GaussianNoise`, `Normalize`, **`ColorJitter`** (brightness,
  contrast, saturation), **`Tokenize`**, **`PadOrTruncate`**, `Compose`, `Lambda`.

Data is downloaded to `$AXYVORA_DATA` (default `~/.cache/axyvora/datasets`); archives are read by exact member
names, so a malicious archive cannot write outside the data directory.

## Experiment tracking

```python
from axyvora.tracking import Tracker, TrackingCallback

tracker = Tracker("experiments")
with tracker.start_run("cifar10", params={"lr": 3e-3}, tensorboard=True) as run:
    trainer = ax.Trainer(model, opt, metrics=["accuracy"], callbacks=[TrackingCallback(run)])
    trainer.fit(loader, epochs=10)
    run.log_metric("test_accuracy", acc)
    run.log_model(model, x[:1], dynamic_batch=True)          # artifacts/model.axm
tracker.best_run("cifar10", "test_accuracy", mode="max")
print(tracker.compare("cifar10", ["test_accuracy"], params=["lr"]))
```

Runs are plain files (`meta.json`, `metrics.jsonl`, `artifacts/`); a run that raises is marked `FAILED`. The
environment (versions, git commit) is recorded automatically.

### Live dashboard

```bash
axyvora dashboard --root experiments          # http://127.0.0.1:6006 (opens a browser tab)
```

```python
from axyvora.tracking import serve_dashboard
dash = serve_dashboard("experiments", block=False)      # next to training, or in a notebook
print(dash.url); ...; dash.shutdown()
```

The page polls every two seconds, so a run being trained in another process appears and updates
while it logs. It shows:

* one chart per metric with up to eight runs overlaid. Each run keeps its colour while it is
  selected. The charts have a crosshair tooltip with every run's value at a step (arrow keys work
  too), and smoothing with the raw values kept faint behind the smoothed line;
* weight and gradient histograms over time, as a heat map. Log them with `run.log_histogram(key, values, step)`
  or `TrackingCallback(run, histograms=True)`;
* tiles for CPU load, memory (with `psutil`) and GPU utilisation (with NVML);
* a run table with status, parameters and last values.

The page works in light and dark mode and needs no external assets.

**How it reads data.** Metrics and histograms are read incrementally: each poll asks for the bytes
past the offset it already has. In the benchmark, the first load of a run with 200,000 logged values
(13 MB) took 1.2 s, and later polls took 0.6 ms. A diverged loss (`NaN`, `inf`) is shown as such:
Python writes `NaN` to `metrics.jsonl`, and the server sends it as a string, because browsers reject
it as JSON.

**Security.** The server only opens run directories found under `--root`, and it binds to
`127.0.0.1` by default. There it answers requests for `localhost` or an IP address only, so another web page
in your browser cannot read the runs under a name of its own (DNS rebinding). It has no authentication: bind
to another address only on a trusted network.

## TensorBoard

`SummaryWriter(log_dir)` writes standard `events.out.tfevents.*` files — scalars, histograms, text and images —
**without TensorFlow or TensorBoard installed** (TFRecord framing with CRC-32C and the event protocol buffers
are implemented in Axyvora; the test suite reads the files back with TensorBoard's own loader).
`TensorBoardCallback(log_dir, histograms=True)` logs a `Trainer`'s metrics and parameter histograms.

```bash
tensorboard --logdir experiments/
```

## Model registry

Every version moves through stages, and each change is recorded in the registry's audit history:

```mermaid
stateDiagram-v2
    [*] --> none: register(name, model)
    none --> staging: transition(..., "staging")
    staging --> production: transition(..., "production")
    none --> production: transition(..., "production")
    production --> archived: another version is promoted
    staging --> archived: another version is promoted
    archived --> production: rollback, transition(..., "production")
```

```python
from axyvora.tracking import ModelRegistry

reg = ModelRegistry("registry")
v = reg.register("clf", model, example_inputs=x[:1], metrics={"accuracy": 0.93}, run_id=run.run_id)
reg.transition("clf", v, "production")            # the previous production version is archived
session = reg.load("clf", stage="production")     # SHA-256 verified
reg.history("clf")                                # registrations, stage changes, deletions
```

Versions are immutable directories `registry/<name>/<version>/` (published atomically) with `meta.json`
(metrics, params, run id, stage, checksum, size, tags). The layout is a valid serving repository:
`axyvora serve --repository registry/` serves every version with hot reload, and
`reg.export_serving_repository("serve/", stages=("production",))` mirrors only production versions.

## Drift detection and inference monitoring

```python
from axyvora.tracking import DriftDetector, InferenceMonitor

report = DriftDetector(train_features).detect(live_features)
print(report.to_markdown())          # per feature: test, statistic, p-value, PSI, drift

monitor = InferenceMonitor(x_train, reference_outputs={"output": model_outputs}, window=1000)
server = ModelServer({"clf": "model.axm"}, monitors={"clf": monitor})
# /metrics: axyvora_drift_psi{model,feature}, axyvora_drift_p_value, axyvora_drift_detected, ...
# GET /v1/models/clf/monitoring: the current drift report
```

Numerical features use the two-sample Kolmogorov–Smirnov test and the population stability index (quantile
bins); categorical features use a chi-square test, PSI and the Jensen–Shannon distance. A feature drifts when
its p-value is below `p_threshold` (Bonferroni-corrected), or when its PSI exceeds `psi_threshold` (0.2) and
a chi-square test of the same bins agrees: the PSI of a small sample is high without any drift. Missing
values (NaN, None) count as a bin of their own, so a feature that goes missing in live data is reported. The
statistics are implemented without SciPy and tested against it (KS statistic exact; KS p-values use the
asymptotic distribution with Stephens' correction — within 0.01 of SciPy's exact values for samples of a few
hundred). Live monitoring summarises images and sequences by per-sample mean and standard deviation, and model
outputs by predicted class and confidence.

## Evaluation reports

```python
from axyvora.tracking import evaluate_classification, evaluate_regression

rep = evaluate_classification(y_test, logits_or_probs, class_names=names)
rep.metrics            # accuracy, macro/weighted F1, log-loss, top-2 accuracy, ECE, ROC-AUC (binary)
rep.to_markdown(); rep.to_html("report.html"); rep.to_json("report.json")
```
