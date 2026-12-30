# Training

## Optimizers

`ax.optim.SGD` (momentum, Nesterov, dampening, weight decay), `Adam` (AMSGrad), `AdamW`, `Adamax`, `NAdam`,
`RAdam`, `RMSprop` (momentum, centered), `Adagrad`, `Adadelta`, `Lion` and `LBFGS` (optional strong-Wolfe line
search; pass a `closure`). Update rules match PyTorch (verified by the parity tests). All support parameter
groups, `zero_grad(set_to_none=True)`, `maximize` (SGD/Adam) and `state_dict()` / `load_state_dict()` for
exact resumption.

```python
opt = ax.optim.AdamW([
    {"params": model.body.parameters(), "lr": 1e-4},
    {"params": model.head.parameters()},
], lr=1e-3, weight_decay=0.01)
```

## Learning-rate schedulers

`ax.optim.lr_scheduler`: `LambdaLR`, `StepLR`, `MultiStepLR`, `ExponentialLR`, `CosineAnnealingLR`, `LinearLR`,
`PolynomialLR`, `OneCycleLR`, `WarmupCosineLR` (linear warm-up + cosine decay, the usual transformer
schedule) and `ReduceLROnPlateau`. Call `scheduler.step()` once per epoch (or per batch for the step-based
ones); values match PyTorch's closed forms.

## The Trainer

`Trainer.fit` calls each callback at fixed points; any callback can end training early by setting
`trainer.stop_training = True`:

```mermaid
sequenceDiagram
    participant T as Trainer.fit
    participant C as callbacks
    T->>C: on_fit_start
    loop every epoch
        T->>C: on_epoch_start(epoch)
        loop every batch
            T->>T: forward, loss, backward, clip, optimizer step
            T->>C: on_batch_end(step, logs)
            Note over T,C: WeightAveraging updates its EMA / SWA average here
        end
        T->>T: evaluate on val_data: val_loss, val_metrics
        T->>C: on_epoch_end(epoch, logs)
        Note over T,C: EarlyStopping, ModelCheckpoint, CSVLogger<br/>and TrainingCheckpoint act here
    end
    T->>C: on_fit_end
```

```python
from axyvora.train import Trainer, EarlyStopping, ModelCheckpoint, CSVLogger

trainer = Trainer(
    model, optimizer, loss_fn=nn.CrossEntropyLoss(),
    metrics=["accuracy", "f1"],             # or {"name": fn(y_true, y_pred)}
    scheduler=scheduler, scheduler_interval="epoch",   # or "step"
    grad_clip_norm=1.0, accumulation_steps=4,
    callbacks=[EarlyStopping(monitor="val_loss", patience=5),
               ModelCheckpoint("ckpt-{epoch:02d}.axw", monitor="val_accuracy", save_optimizer=True),
               CSVLogger("history.csv")],
)
history = trainer.fit(train_loader, val_loader, epochs=30)   # or fit((X, y), epochs=..., batch_size=...)
trainer.evaluate(test_loader)
probs = trainer.predict(X_new)
trainer.save("run.axw"); trainer.load("run.axw")
```

Batches are `(inputs..., target)` tuples by default. Override `Trainer.compute_loss(batch)` (return
`(loss, predictions, targets)`) for multi-input or multi-task models. Callbacks implement any of
`on_fit_start`, `on_epoch_start`, `on_batch_end`, `on_epoch_end`, `on_fit_end` and can set
`trainer.stop_training = True`.

Resuming an interrupted run (`fit(resume_from=)`), the learning-rate range test (`lr_find`), EMA / SWA
weight averaging and hyperparameter search (`ax.tune`) are described in [Research tools](research.md).

## Data loading

```python
from axyvora.data import DataLoader, TensorDataset, Dataset, random_split, WeightedRandomSampler

ds = TensorDataset(X, y)                     # NumPy arrays or tensors, gathered with one fancy-index per batch
train_ds, val_ds = random_split(ds, [0.8, 0.2], seed=0)
loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=2, drop_last=True)
```

* Custom datasets implement `__len__` / `__getitem__`, optionally `__getitems__(indices)` for fast batching.
  `IterableDataset` streams data.
* `default_collate` stacks arrays, converts `float64` NumPy data to the default float dtype, and recurses into
  tuples / dicts.
* `num_workers > 0` prefetches batches with background threads (NumPy releases the GIL in most kernels).
* `DataLoader(transform=...)` applies a batch-level transform; `axyvora.data.transforms` has `Compose`,
  `Normalize`, `ToFloat`, `RandomCrop`, `RandomHorizontalFlip`, `RandomVerticalFlip`, `GaussianNoise`,
  `RandomErasing` (they work on single `(C, H, W)` samples or whole `(N, C, H, W)` batches).

## Datasets

`axyvora.data.datasets`:

* synthetic: `make_moons`, `make_circles`, `make_blobs`, `make_spirals`, `make_classification`,
  `make_regression`, `make_friedman1`, `make_sine_waves`, `make_digits` (procedurally rendered 16×16 digit
  images, an offline MNIST stand-in), `make_addition_task` (sequence-to-sequence arithmetic);
* downloadable: `MNIST`, `FashionMNIST` — fetched once into `$AXYVORA_DATA` (default
  `~/.cache/axyvora/datasets`) and verified with MD5 checksums.

## Tokenizers

```python
from axyvora.data import BPETokenizer, CharTokenizer, WordTokenizer, pad_sequences, load_tokenizer

corpus = open("corpus.txt", encoding="utf-8").read()     # one string, or a list of strings
bpe = BPETokenizer.train(corpus, vocab_size=8000, special_tokens=["<pad>", "<|endoftext|>"])
ids = bpe.encode("hello world")       # byte-level: any UTF-8 text, no unknown tokens
text = bpe.decode(ids)
bpe.save("tokenizer.json"); bpe = load_tokenizer("tokenizer.json")
batch = pad_sequences([ids, ids[:3]], max_len=16, value=bpe.token_to_id("<pad>"))
```

## Metrics

`axyvora.metrics`: `accuracy`, `top_k_accuracy`, `confusion_matrix`, `precision_score`, `recall_score`,
`f1_score` (macro / micro / weighted / binary), `roc_auc_score`, `average_precision_score`, `log_loss`,
`mean_squared_error`, `root_mean_squared_error`, `mean_absolute_error`, `mean_absolute_percentage_error`,
`r2_score`, `explained_variance_score`, `perplexity`, `silhouette_score`, `classification_report`.

## Checkpoints

```python
from axyvora.serialization import save_checkpoint, load_checkpoint

save_checkpoint("ckpt.axw", model, optimizer, scheduler, epoch=12, best_acc=0.97)
extra = load_checkpoint("ckpt.axw", model, optimizer, scheduler)     # -> {"epoch": 12, "best_acc": 0.97}
```

Checkpoint files are `.npz` archives with a JSON structure description: loading never unpickles, so files
from untrusted sources cannot execute code. Writes are atomic.

## Reproducibility

`ax.manual_seed(n)` seeds Axyvora's global generator (initialisers, dropout, `ax.randn`, shuffling);
`ax.seed_everything(n)` also seeds Python's `random` and NumPy's legacy global RNG. For fully functional
randomness use `ax.random.key` / `split`.
