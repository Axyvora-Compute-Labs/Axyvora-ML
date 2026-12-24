# Research tools: MoE, hyperparameter search, weight averaging

This page covers sparse Mixture-of-Experts layers, hyperparameter search with early stopping,
EMA / SWA weight averaging, the learning-rate range test and exact resumption of interrupted runs.
All of them are pure NumPy, like the rest of the library.

## Mixture of Experts

`nn.MoE` is a sparse feed-forward layer with top-k routing. Use `top_k=1` for Switch-style
routing, or `top_k=2` with `gated=True` for Mixtral-style routing with SwiGLU experts.

```python
import axyvora as ax
import axyvora.nn as nn

moe = nn.MoE(d_model=512, d_hidden=2048, num_experts=8, top_k=2, gated=True,
             capacity_factor=1.25, jitter=0.01)
y = moe(x)                                  # (..., 512) -> (..., 512)
loss = task_loss(y) + nn.moe_aux_loss(model)   # balance + router z-loss of every MoE layer
moe.load, moe.dropped                       # per-expert share of the last batch; tokens over capacity
```

* **Auxiliary losses.** After each forward pass, `moe.aux_loss` holds
  `aux_loss_coef * balance + z_loss_coef * z`.
  * `balance` is the Switch Transformer load-balancing loss, `E · Σ fᵢ·Pᵢ`. It equals 1.0 when
    the load is balanced.
  * `z` is the ST-MoE router z-loss, `mean(logsumexp(logits)²)`.
* **Capacity.** With `capacity_factor` set, each expert takes at most
  `ceil(capacity_factor · tokens · k / E)` tokens per batch, in arrival order. Tokens over that
  limit lose that expert's contribution. `moe.dropped` counts them.
* **Dispatch.**
  * `"sparse"` runs each expert only on its own tokens.
  * `"dense"` runs every expert on every token and multiplies by the (sparse) gates. That is a
    static graph, so it can be exported.
  * `"auto"` (the default) uses dense while tracing or exporting and sparse otherwise.

  The two modes give the same outputs and gradients (tested to 1e-5). An MoE model therefore
  exports to `.axm` and ONNX, and the exported model matches eager mode.

Measured on an Apple M2, forward pass, 2,048 tokens, `d_model=256`, `d_hidden=1024`, `top_k=2`:

| experts | sparse | dense |
|---|---|---|
| 8 | 95 ms | 340 ms |
| 32 | 100 ms | 1,521 ms |

Sparse dispatch costs about the same whatever the number of experts. Dense dispatch grows with
`E`, so keep it for export.

## Hyperparameter search: `ax.tune`

```python
from axyvora import tune

space = {"lr": tune.loguniform(1e-4, 1e-1), "hidden": tune.choice([64, 128, 256]),
         "dropout": tune.uniform(0.0, 0.5), "layers": tune.randint(1, 4), "epochs": 20}

def objective(trial):
    p = trial.params
    model, opt = build(p["hidden"], p["layers"], p["dropout"], p["lr"])
    for epoch in range(p["epochs"]):
        train_one_epoch(model, opt)
        trial.report(val_loss(model), step=epoch)      # raises TrialPruned when the scheduler stops it
    return val_loss(model)

study = tune.run(objective, space, num_samples=50, sampler="tpe",
                 scheduler=tune.ASHA(min_steps=1, reduction_factor=3), seed=0,
                 tracker=ax.tracking.Tracker("experiments"))
print(study.summary())
study.best_params, study.best_value
study.to_csv("search.csv")
```

**Search space.**

* `uniform` and `loguniform` give floats.
* `randint(low, high)` gives integers in `[low, high)`.
* `choice` and `grid` give categorical values. A list is treated as `choice`.
* Any other value is a constant.

**Samplers.**

* `"random"` draws independent samples.
* `"grid"` tries every combination of the categorical values. It refuses continuous domains.
* `"tpe"` is the Tree-structured Parzen Estimator (Bergstra et al. 2011).
  * It starts with `n_startup` random trials.
  * For each numeric parameter it builds kernel densities over the best `gamma` fraction of
    trials and over the rest. It samples candidates from the "good" density and keeps the one
    with the highest density ratio.
  * For categorical parameters it draws both densities from their Dirichlet posteriors before
    taking the best ratio (Thompson sampling). An arg-max over point estimates locks onto
    whichever value the first good trials happened to use.

Best value after 40 trials, averaged over 20 seeds (`tests/test_research_features.py` objectives):

| objective | TPE mean (median) | random mean (median) |
|---|---|---|
| log-lr, float and categorical | 0.042 (0.013) | 0.100 (0.086) |
| log-lr, float and integer | 0.42 (0.12) | 0.81 (0.63) |

**Early stopping (schedulers).** These act through `trial.report`.

* `ASHA` (asynchronous successive halving): at the rungs `min_steps · ηᵏ`, a trial continues
  only if it is in the top `1/η` of the trials that reached that rung so far.
* `MedianStopping` stops a trial that is worse than the median of the other trials at the same
  step.

On a 30-trial, 27-step benchmark, the full search ran 810 steps. ASHA ran 168 and
MedianStopping ran 266, and all three found the same best trial.

**Reproducibility and failures.**

* With `seed=` set, the sampler is seeded, and each trial runs after
  `ax.manual_seed(seed + trial.number)`. The same seed gives the same trials and values.
* A trial that raises, or that returns NaN or inf, is recorded as `FAILED` with its traceback,
  and the search continues.
* If no trial completes, `run` raises an error that shows the first traceback.
* With a `tracker`, each trial becomes a run with its parameters, its intermediate values and
  `final_<metric>`.

Trials run one after another by default. `n_jobs=4` runs four at a time in threads: NumPy releases the
GIL inside BLAS and most array kernels, so trials overlap there. The sampler is still seeded, but the
threads share the global random generator, so seed inside the objective for reproducible trials.

## Weight averaging: EMA and SWA

`axyvora.optim.swa_utils` follows the API of `torch.optim.swa_utils`:

```python
from axyvora.optim.swa_utils import AveragedModel, SWALR, get_ema_multi_avg_fn, update_bn

ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.999), use_buffers=True)
swa = AveragedModel(model)                     # equal-weight running mean
sched = SWALR(opt, swa_lr=0.05, anneal_epochs=5)
...
ema.update_parameters(model)                   # after each optimizer step
update_bn(train_loader, swa)                   # BatchNorm statistics for the averaged weights
swa.copy_to(model)                             # or evaluate / export `swa` itself (it is a Module)
```

With the `Trainer`, use the callback:

```python
trainer = ax.Trainer(model, opt, loss, callbacks=[ax.WeightAveraging("ema", decay=0.999)])
trainer = ax.Trainer(model, opt, loss, callbacks=[ax.WeightAveraging("swa", start_epoch=15, bn_data=train)])
```

* EMA updates after every optimizer step. SWA updates at the end of each epoch from
  `start_epoch` on.
* When `fit` ends, the averaged weights are copied into the model. If `bn_data` is given, the
  BatchNorm statistics are recomputed first.
* To keep the raw weights, pass `apply_at_end=False` and use `callback.averaged`.

## Learning-rate range test

```python
res = trainer.lr_find(train, min_lr=1e-7, max_lr=10, num_steps=100)
res["suggestion"]        # LR where the smoothed loss falls fastest
res["lrs"], res["losses"]
```

The test raises the learning rate exponentially, one batch at a time (Smith 2017). It stops when
the smoothed loss diverges (more than `diverge_factor` × the best loss) or becomes non-finite.
Afterwards it restores the model, the optimizer state, the learning rates and the random-number
state, so `fit` starts from the same point as it would without the test.

## Exact resume after interruption

```python
trainer = ax.Trainer(model, opt, loss, scheduler=sched,
                     callbacks=[ax.TrainingCheckpoint("run/state.axc", every_n_epochs=1)])
trainer.fit(train, epochs=100, resume_from="run/state.axc")   # continues if the file exists
```

`Trainer.save` and `TrainingCheckpoint` store the model, the optimizer, the scheduler, the epoch,
the step counter, the history and the global random-number state. After resuming, the shuffling
order and the dropout masks are the same as in an uninterrupted run, so the final weights and the
loss history match it exactly (tested). The files are pickle-free checkpoints, written atomically.

## Editor autocompletion

`import axyvora as ax` imports the training packages lazily on first use. Editors and REPLs still
complete these names:

* static tools (Pylance, Jedi, mypy, PyCharm) see them through an `if TYPE_CHECKING:` import block;
* REPLs and Jupyter see them through the module's `__dir__`.

Both cover `ax.nn`, `ax.tune`, `ax.Linear`, `ax.MoE`, `ax.Trainer`, `ax.WeightAveraging` and the
rest. A test keeps both lists in step with the names that are actually imported lazily. Checked with
Jedi: `ax.` offers every lazy name, `ax.tune.` lists the samplers and schedulers, and an
`ax.MoE(...)` instance completes `aux_loss`, `capacity` and `top_k`. The runtime-only package leaves
out the training names that it does not ship.
