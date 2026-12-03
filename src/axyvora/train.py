"""High-level training loop (``Trainer``) with callbacks.

Example::

    trainer = ax.train.Trainer(model, ax.optim.AdamW(model.parameters(), 1e-3),
                               loss_fn=ax.nn.CrossEntropyLoss(), metrics=["accuracy"],
                               callbacks=[ax.train.EarlyStopping(patience=3),
                                          ax.train.ModelCheckpoint("best.axw")])
    history = trainer.fit(train_loader, val_loader, epochs=20)
"""

from __future__ import annotations

import copy
import csv
import logging
import math
import os
import time
from typing import Any, Callable, Iterable, Optional, Sequence, Union

import numpy as np

from . import metrics as _metrics
from ._state import no_grad
from ._tensor import Tensor
from .data.dataset import DataLoader, TensorDataset
from .nn.utils import clip_grad_norm_
from .optim.lr_scheduler import ReduceLROnPlateau
from .serialization import save, save_checkpoint

__all__ = ["Trainer", "Callback", "History", "EarlyStopping", "ModelCheckpoint", "CSVLogger", "LambdaCallback",
           "TerminateOnNaN", "TrainingCheckpoint", "WeightAveraging"]

_METRICS: dict[str, Callable[[Any, Any], float]] = {
    "accuracy": _metrics.accuracy,
    "acc": _metrics.accuracy,
    "f1": lambda y, p: _metrics.f1_score(y, p, average="macro"),
    "mae": _metrics.mean_absolute_error,
    "mse": _metrics.mean_squared_error,
    "rmse": _metrics.root_mean_squared_error,
    "r2": _metrics.r2_score,
}


class Callback:
    """Override any hook. ``trainer.stop_training = True`` ends training early."""

    def on_fit_start(self, trainer: "Trainer") -> None:
        pass

    def on_epoch_start(self, trainer: "Trainer", epoch: int) -> None:
        pass

    def on_batch_end(self, trainer: "Trainer", step: int, logs: dict) -> None:
        pass

    def on_epoch_end(self, trainer: "Trainer", epoch: int, logs: dict) -> None:
        pass

    def on_fit_end(self, trainer: "Trainer") -> None:
        pass


class History(Callback):
    def __init__(self) -> None:
        self.history: dict[str, list[float]] = {}
        self.epochs: list[int] = []

    def on_epoch_end(self, trainer: "Trainer", epoch: int, logs: dict) -> None:
        self.epochs.append(epoch)
        for k, v in logs.items():
            self.history.setdefault(k, []).append(v)

    def __getitem__(self, key: str) -> list[float]:
        return self.history[key]

    def __repr__(self) -> str:
        return f"History({ {k: round(v[-1], 4) for k, v in self.history.items()} })"


def _resolve_mode(mode: str, monitor: str) -> str:
    if mode != "auto":
        return mode
    return "max" if any(s in monitor for s in ("acc", "f1", "r2", "auc", "precision", "recall")) else "min"


class EarlyStopping(Callback):
    def __init__(self, monitor: str = "val_loss", patience: int = 5, mode: str = "auto", min_delta: float = 0.0,
                 restore_best_weights: bool = True, verbose: bool = True) -> None:
        self.monitor, self.patience, self.min_delta = monitor, patience, min_delta
        self.mode = _resolve_mode(mode, monitor)
        self.restore_best_weights, self.verbose = restore_best_weights, verbose
        self.best: Optional[float] = None
        self.best_state: Optional[dict] = None
        self.wait = 0
        self.stopped_epoch: Optional[int] = None

    def _improved(self, v: float) -> bool:
        if self.best is None:
            return True
        return v < self.best - self.min_delta if self.mode == "min" else v > self.best + self.min_delta

    def on_epoch_end(self, trainer: "Trainer", epoch: int, logs: dict) -> None:
        if self.monitor not in logs:
            return
        v = logs[self.monitor]
        if self._improved(v):
            self.best, self.wait = v, 0
            if self.restore_best_weights:
                self.best_state = {k: t.numpy().copy() for k, t in trainer.model.state_dict().items()}
        else:
            self.wait += 1
            if self.wait >= self.patience:
                trainer.stop_training = True
                self.stopped_epoch = epoch
                if self.verbose:
                    print(f"Early stopping at epoch {epoch + 1} (best {self.monitor}={self.best:.4f})")

    def on_fit_end(self, trainer: "Trainer") -> None:
        if self.restore_best_weights and self.best_state is not None and self.stopped_epoch is not None:
            trainer.model.load_state_dict(self.best_state)


class ModelCheckpoint(Callback):
    """Save the model (optionally with optimizer state) when ``monitor`` improves.

    ``filepath`` may contain format fields, e.g. ``"ckpt-{epoch:02d}-{val_loss:.3f}.axw"``.
    """

    def __init__(self, filepath: str, monitor: str = "val_loss", mode: str = "auto", save_best_only: bool = True,
                 save_optimizer: bool = False, verbose: bool = False) -> None:
        self.filepath, self.monitor, self.save_best_only = filepath, monitor, save_best_only
        self.mode = _resolve_mode(mode, monitor)
        self.save_optimizer, self.verbose = save_optimizer, verbose
        self.best: Optional[float] = None
        self.last_path: Optional[str] = None

    def on_epoch_end(self, trainer: "Trainer", epoch: int, logs: dict) -> None:
        v = logs.get(self.monitor)
        if self.save_best_only:
            if v is None:
                return
            if self.best is not None and not (v < self.best if self.mode == "min" else v > self.best):
                return
            self.best = v
        path = self.filepath.format(epoch=epoch + 1, **logs)
        if self.save_optimizer:
            save_checkpoint(path, trainer.model, trainer.optimizer, trainer.scheduler, epoch=epoch + 1,
                            logs=dict(logs))
        else:
            save(trainer.model.state_dict(), path)
        self.last_path = path
        if self.verbose:
            print(f"saved checkpoint to {path}")


class CSVLogger(Callback):
    def __init__(self, filename: str, append: bool = False) -> None:
        self.filename, self.append = filename, append
        self._keys: Optional[list[str]] = None

    def on_fit_start(self, trainer: "Trainer") -> None:
        if not self.append and os.path.exists(self.filename):
            os.remove(self.filename)

    def on_epoch_end(self, trainer: "Trainer", epoch: int, logs: dict) -> None:
        new = not os.path.exists(self.filename)
        if self._keys is None:
            self._keys = ["epoch"] + sorted(logs)
        with open(self.filename, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self._keys, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({"epoch": epoch + 1, **logs})


class LambdaCallback(Callback):
    def __init__(self, on_epoch_end: Optional[Callable] = None, on_batch_end: Optional[Callable] = None) -> None:
        self._epoch, self._batch = on_epoch_end, on_batch_end

    def on_epoch_end(self, trainer: "Trainer", epoch: int, logs: dict) -> None:
        if self._epoch:
            self._epoch(epoch, logs)

    def on_batch_end(self, trainer: "Trainer", step: int, logs: dict) -> None:
        if self._batch:
            self._batch(step, logs)


class TerminateOnNaN(Callback):
    def on_batch_end(self, trainer: "Trainer", step: int, logs: dict) -> None:
        if not math.isfinite(logs.get("loss", 0.0)):
            print(f"non-finite loss at step {step}; stopping")
            trainer.stop_training = True


class TrainingCheckpoint(Callback):
    """Save the full training state (``Trainer.save``) every ``every_n_epochs`` for crash recovery.

    Resume with ``trainer.fit(..., resume_from=path)``: the model, optimizer, scheduler,
    epoch, step counter, history and random-number state are restored, so the run continues
    exactly where it stopped (same shuffling order, same results).
    """

    def __init__(self, path: str, every_n_epochs: int = 1) -> None:
        self.path, self.every = path, max(1, int(every_n_epochs))

    def on_epoch_end(self, trainer: "Trainer", epoch: int, logs: dict) -> None:
        if (epoch + 1) % self.every == 0:
            trainer.save(self.path)


class WeightAveraging(Callback):
    """Keep an average of the weights during training: EMA (``mode="ema"``) or SWA (``mode="swa"``).

    Args:
        mode: ``"ema"`` — exponential moving average updated every optimizer step;
            ``"swa"`` — equal-weight average of the weights at the end of each epoch from ``start_epoch``.
        decay: EMA decay.
        start_epoch: first epoch (0-based) whose weights enter the average.
        apply_at_end: copy the averaged weights into the model when ``fit`` ends.
        bn_data: data for :func:`~axyvora.optim.swa_utils.update_bn` (recomputes BatchNorm
            statistics for the averaged weights) before they are applied.

    ``callback.averaged`` is the :class:`~axyvora.optim.swa_utils.AveragedModel`; evaluate it
    with ``trainer.evaluate`` after swapping, or simply use the model after ``fit``.
    """

    def __init__(self, mode: str = "ema", decay: float = 0.999, start_epoch: int = 0, apply_at_end: bool = True,
                 bn_data: Any = None) -> None:
        if mode not in ("ema", "swa"):
            raise ValueError("mode must be 'ema' or 'swa'")
        self.mode, self.decay, self.start_epoch = mode, float(decay), int(start_epoch)
        self.apply_at_end, self.bn_data = apply_at_end, bn_data
        self.averaged: Any = None
        self._epoch = 0

    def on_fit_start(self, trainer: "Trainer") -> None:
        from .optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

        if self.averaged is None:
            fn = get_ema_multi_avg_fn(self.decay) if self.mode == "ema" else None
            self.averaged = AveragedModel(trainer.model, multi_avg_fn=fn, use_buffers=self.mode == "ema")

    def on_epoch_start(self, trainer: "Trainer", epoch: int) -> None:
        self._epoch = epoch

    def on_batch_end(self, trainer: "Trainer", step: int, logs: dict) -> None:
        if self.mode == "ema" and self._epoch >= self.start_epoch:
            self.averaged.update_parameters(trainer.model)

    def on_epoch_end(self, trainer: "Trainer", epoch: int, logs: dict) -> None:
        if self.mode == "swa" and epoch >= self.start_epoch:
            self.averaged.update_parameters(trainer.model)

    def on_fit_end(self, trainer: "Trainer") -> None:
        if not self.apply_at_end or self.averaged is None or int(self.averaged.n_averaged.data) == 0:
            return
        if self.bn_data is not None:
            from .optim.swa_utils import update_bn

            update_bn(_to_loader(self.bn_data, 256, False), self.averaged.module)
        self.averaged.copy_to(trainer.model)


def _to_loader(data: Any, batch_size: int, shuffle: bool) -> Iterable:
    if data is None or isinstance(data, DataLoader) or hasattr(data, "__iter__") and not isinstance(data, tuple):
        return data
    if isinstance(data, tuple):
        return DataLoader(TensorDataset(*data), batch_size=batch_size, shuffle=shuffle)
    raise TypeError("data must be a DataLoader, an iterable of batches or an (X, y) tuple")


class Trainer:
    """A batteries-included supervised training loop.

    Batches are ``(inputs..., target)`` tuples by default; override
    :meth:`compute_loss` for anything else (multi-input, multi-task, GANs, ...).
    """

    def __init__(self, model: Any, optimizer: Any = None, loss_fn: Optional[Callable] = None,
                 metrics: Optional[Union[Sequence[str], dict[str, Callable]]] = None, scheduler: Any = None,
                 scheduler_interval: str = "epoch", grad_clip_norm: Optional[float] = None,
                 accumulation_steps: int = 1, callbacks: Sequence[Callback] = (), verbose: int = 1,
                 log_every: int = 0) -> None:
        self.model, self.optimizer, self.loss_fn = model, optimizer, loss_fn
        if metrics is None:
            self.metrics: dict[str, Callable] = {}
        elif isinstance(metrics, dict):
            self.metrics = dict(metrics)
        else:
            self.metrics = {m: _METRICS[m] for m in metrics}
        self.scheduler, self.scheduler_interval = scheduler, scheduler_interval
        self.grad_clip_norm, self.accumulation_steps = grad_clip_norm, max(1, int(accumulation_steps))
        self.history = History()
        self.callbacks = [self.history] + list(callbacks)
        self.verbose, self.log_every = verbose, log_every
        self.stop_training = False
        self.global_step = 0
        self.epoch = -1  # last completed epoch

    # ---------------------------------------------------------------- hooks
    @staticmethod
    def split_batch(batch: Any) -> tuple[tuple, Any]:
        if isinstance(batch, dict):
            return (batch["x"],), batch.get("y")
        if isinstance(batch, (tuple, list)):
            if len(batch) == 1:
                return (batch[0],), None
            return tuple(batch[:-1]), batch[-1]
        return (batch,), None

    def compute_loss(self, batch: Any) -> tuple[Tensor, Any, Any]:
        """Return ``(loss, predictions, targets)`` for one batch."""
        inputs, target = self.split_batch(batch)
        pred = self.model(*inputs)
        if self.loss_fn is None:
            self.loss_fn = self._default_loss(pred, target)
        return self.loss_fn(pred, target), pred, target

    def _default_loss(self, pred: Any, target: Any) -> Callable:
        """``loss_fn=None``: cross-entropy for integer class targets, MSE for float targets."""
        from .nn.modules.loss import CrossEntropyLoss, MSELoss

        if target is None:
            raise ValueError("Trainer needs a loss_fn for batches without targets (or override compute_loss)")
        kind = np.asarray(target.numpy() if isinstance(target, Tensor) else target).dtype.kind
        loss = CrossEntropyLoss() if kind in "iub" and getattr(pred, "ndim", 0) >= 2 else MSELoss()
        logging.getLogger("axyvora.train").info("loss_fn not given: using %s", type(loss).__name__)
        return loss

    def _call(self, name: str, *args: Any) -> None:
        for cb in self.callbacks:
            getattr(cb, name)(self, *args)

    def _lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"]) if self.optimizer is not None else 0.0

    # ----------------------------------------------------------------- loops
    def fit(self, train_data: Any, val_data: Any = None, epochs: int = 1, batch_size: int = 32,
            shuffle: bool = True, initial_epoch: int = 0, resume_from: Optional[str] = None) -> History:
        """Train for ``epochs`` epochs (counted from 0; ``initial_epoch`` skips some).

        ``resume_from``: a file written by :meth:`save` / :class:`TrainingCheckpoint`; training
        continues after the epoch it was saved at, with identical state (if the file exists).
        """
        if self.optimizer is None:
            raise ValueError("Trainer.fit needs an optimizer")
        if resume_from is not None and os.path.exists(resume_from):
            self.load(resume_from)
            initial_epoch = max(initial_epoch, self.epoch + 1)
            if self.verbose:
                print(f"resumed from {resume_from} after epoch {self.epoch + 1}")
        loader = _to_loader(train_data, batch_size, shuffle)
        val_loader = _to_loader(val_data, batch_size, False)
        self.stop_training = False
        self._call("on_fit_start")
        for epoch in range(initial_epoch, epochs):
            t0 = time.perf_counter()
            self._call("on_epoch_start", epoch)
            self.model.train()
            total, count = 0.0, 0
            preds, targets = [], []
            try:
                n_batches = len(loader)
            except TypeError:  # streaming (iterable) datasets have no length
                n_batches = None
            self.optimizer.zero_grad()
            for step, batch in enumerate(loader):
                loss, pred, target = self.compute_loss(batch)
                (loss / self.accumulation_steps).backward() if self.accumulation_steps > 1 else loss.backward()
                last = n_batches is not None and step + 1 == n_batches
                if (step + 1) % self.accumulation_steps == 0 or last:
                    if self.grad_clip_norm:
                        clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1
                    if self.scheduler is not None and self.scheduler_interval == "step":
                        self.scheduler.step()
                n = len(target) if target is not None and hasattr(target, "__len__") else 1
                lv = float(loss.item())
                total += lv * n
                count += n
                if self.metrics and target is not None:
                    preds.append(pred.detach().numpy() if isinstance(pred, Tensor) else np.asarray(pred))
                    targets.append(target.numpy() if isinstance(target, Tensor) else np.asarray(target))
                logs = {"loss": lv, "lr": self._lr()}
                self._call("on_batch_end", step, logs)
                if self.log_every and self.verbose and (step + 1) % self.log_every == 0:
                    print(f"  step {step + 1}{'/' + str(n_batches) if n_batches else ''}  loss {lv:.4f}")
                if self.stop_training:
                    break
            logs = {"loss": total / max(count, 1)}
            if preds:
                p, t = np.concatenate(preds), np.concatenate(targets)
                logs.update({k: float(fn(t, p)) for k, fn in self.metrics.items()})
            if val_loader is not None:
                logs.update({f"val_{k}": v for k, v in self.evaluate(val_loader).items()})
            logs["lr"] = self._lr()
            if self.scheduler is not None and self.scheduler_interval == "epoch":
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(logs.get("val_loss", logs["loss"]))
                else:
                    self.scheduler.step()
            logs["time"] = time.perf_counter() - t0
            self.epoch = epoch
            self._call("on_epoch_end", epoch, logs)
            if self.verbose:
                shown = "  ".join(f"{k} {v:.4g}" for k, v in logs.items() if k != "time")
                print(f"epoch {epoch + 1}/{epochs}  {shown}  ({logs['time']:.1f}s)")
            if self.stop_training:
                break
        self._call("on_fit_end")
        return self.history

    def evaluate(self, data: Any, batch_size: int = 256) -> dict[str, float]:
        loader = _to_loader(data, batch_size, False)
        self.model.eval()
        total, count = 0.0, 0
        preds, targets = [], []
        with no_grad():
            for batch in loader:
                loss, pred, target = self.compute_loss(batch)
                n = len(target) if target is not None and hasattr(target, "__len__") else 1
                total += float(loss.item()) * n
                count += n
                if self.metrics and target is not None:
                    preds.append(pred.numpy() if isinstance(pred, Tensor) else np.asarray(pred))
                    targets.append(target.numpy() if isinstance(target, Tensor) else np.asarray(target))
        out = {"loss": total / max(count, 1)}
        if preds:
            p, t = np.concatenate(preds), np.concatenate(targets)
            out.update({k: float(fn(t, p)) for k, fn in self.metrics.items()})
        return out

    def predict(self, data: Any, batch_size: int = 256) -> np.ndarray:
        """Model outputs for every batch, concatenated along axis 0."""
        if isinstance(data, (Tensor, np.ndarray)):
            data = DataLoader(TensorDataset(data), batch_size=batch_size)
        loader = _to_loader(data, batch_size, False)
        self.model.eval()
        outs = []
        with no_grad():
            for batch in loader:
                inputs, _ = self.split_batch(batch)
                outs.append(self.model(*inputs).numpy())
        return np.concatenate(outs)

    def save(self, path: str) -> None:
        """Save the full training state: model, optimizer, scheduler, epoch, step, history, RNG."""
        from .random import get_rng_state

        save_checkpoint(path, self.model, self.optimizer, self.scheduler, global_step=self.global_step,
                        epoch=self.epoch, history=dict(self.history.history), rng=get_rng_state())

    def load(self, path: str) -> None:
        """Restore a state written by :meth:`save` (files from older versions: weights and step only)."""
        from .random import set_rng_state
        from .serialization import load_checkpoint

        extra = load_checkpoint(path, self.model, self.optimizer, self.scheduler)
        self.global_step = int(extra.get("global_step", 0))
        self.epoch = int(extra.get("epoch", -1))
        if "history" in extra:
            self.history.history = {k: list(v) for k, v in extra["history"].items()}
        if "rng" in extra:
            set_rng_state(extra["rng"])

    def lr_find(self, train_data: Any, min_lr: float = 1e-7, max_lr: float = 10.0, num_steps: int = 100,
                batch_size: int = 32, smoothing: float = 0.05, diverge_factor: float = 4.0) -> dict:
        """Learning-rate range test (Smith 2017): raise the LR exponentially and record the loss.

        The model, optimizer and RNG are restored afterwards. Returns ``{"lrs", "losses"
        (smoothed), "suggestion"}``; the suggestion is the LR where the smoothed loss falls
        fastest (steepest negative slope against ``log(lr)``), before it diverges.
        """
        from .random import get_rng_state, set_rng_state

        if self.optimizer is None:
            raise ValueError("lr_find needs an optimizer")
        model_state = copy.deepcopy(self.model.state_dict())
        opt_state = copy.deepcopy(self.optimizer.state_dict())
        group_lrs = [g["lr"] for g in self.optimizer.param_groups]
        rng = get_rng_state()
        loader = _to_loader(train_data, batch_size, True)
        mult = (max_lr / min_lr) ** (1.0 / max(num_steps - 1, 1))
        lrs, losses = [], []
        avg, best = 0.0, math.inf
        self.model.train()
        try:
            step = 0
            while step < num_steps:
                for batch in loader:
                    lr = min_lr * mult ** step
                    for g in self.optimizer.param_groups:
                        g["lr"] = lr
                    self.optimizer.zero_grad()
                    loss, _, _ = self.compute_loss(batch)
                    loss.backward()
                    self.optimizer.step()
                    lv = float(loss.item())
                    avg = lv if step == 0 else smoothing * lv + (1 - smoothing) * avg  # starts at the first loss
                    smoothed = avg
                    lrs.append(lr)
                    losses.append(smoothed)
                    best = min(best, smoothed)
                    step += 1
                    if not math.isfinite(lv) or smoothed > diverge_factor * best or step >= num_steps:
                        step = num_steps
                        break
        finally:
            self.model.load_state_dict(model_state)
            self.optimizer.load_state_dict(opt_state)
            for g, lr in zip(self.optimizer.param_groups, group_lrs):
                g["lr"] = lr
            set_rng_state(rng)
            self.optimizer.zero_grad()
        suggestion = None
        if len(losses) >= 3:
            y = np.asarray(losses[:-1] if len(losses) > 3 else losses)
            x = np.log(np.asarray(lrs[:len(y)]))
            slope = np.gradient(y, x)
            suggestion = float(lrs[int(np.argmin(slope))])
        return {"lrs": lrs, "losses": losses, "suggestion": suggestion}

