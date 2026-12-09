"""CIFAR-10 classification with a production data + MLOps pipeline.

1. data: write the training set as shards, stream them with ``ShardedDataset`` through
   persistent *process* workers with augmentation (random crop + flip + colour jitter);
2. training: a CNN with a one-cycle learning-rate schedule and a validation split held out
   from the training data, with experiment tracking (parameters, per-epoch metrics, TensorBoard
   event files, the exported model as an artifact);
3. evaluation: a classification report (Markdown + HTML) with a confusion matrix;
4. registry: register the model with its metrics and promote it to production;
5. monitoring: detect data drift on a brightness-shifted copy of the test set.

By default a synthetic CIFAR-shaped dataset is used so the example runs offline in
under a minute. ``--cifar10`` trains on the real CIFAR-10 (downloads 163 MB once).
Run: python examples/22_cifar10_data_mlops.py [--cifar10] [--epochs N]
Then: tensorboard --logdir <printed experiments directory>

Expected output (synthetic data, Apple M-series laptop, ~20 s; the same on Linux OpenBLAS and NumPy 1.23):
    data: 2500 training images in 5 shards, 4 persistent worker processes
    epoch 1: val_accuracy 0.416 ... epoch 4: val_accuracy 0.990
    test accuracy 0.987, macro F1 0.987
    registry: clf version 1 -> production
    drift on the brightness-shifted test set: yes (input.mean, input.std drifted); on the clean test set: no
"""

import argparse
import os
import sys
import tempfile

import numpy as np

import axyvora as ax
import axyvora.nn as nn
from axyvora.data import DataLoader, ShardedDataset, datasets, transforms, write_shards
from axyvora.tracking import (
    DriftDetector,
    ModelRegistry,
    Tracker,
    TrackingCallback,
    evaluate_classification,
)
from axyvora.tracking.monitor import features_of
from axyvora.train import Trainer


def synthetic_cifar(n, seed):
    """CIFAR-shaped (3x32x32) images: digits drawn in a class-specific colour on a noisy background."""
    x, y = datasets.make_digits(n, size=32, noise=0.15, seed=seed)
    rng = np.random.default_rng(seed)
    palette = np.random.default_rng(1234).uniform(0.3, 1.0, (10, 3, 1, 1)).astype(np.float32)  # same for all splits
    imgs = np.clip(x * palette[y] + rng.uniform(0, 0.2, (n, 3, 1, 1)), 0, 1).astype(np.float32)
    return imgs, y.astype(np.int64)


class Augment:
    """Batch-level augmentation run inside the worker processes."""

    def __init__(self):
        self.ops = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
                                       transforms.ColorJitter(0.2, 0.2, 0.2)])

    def __call__(self, batch):
        x, y = batch
        return ax.tensor(self.ops(x.numpy())), y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cifar10", action="store_true", help="use the real CIFAR-10 (downloads 163 MB)")
    parser.add_argument("--epochs", type=int, default=4)
    # in a notebook cell the kernel has its own arguments (-f kernel.json): keep only ours
    args = parser.parse_known_args()[0] if "ipykernel" in sys.modules else parser.parse_args()

    if args.cifar10:
        x_tr, y_tr = datasets.CIFAR10(train=True).arrays()
        x_te, y_te = datasets.CIFAR10(train=False).arrays()
        names = datasets.CIFAR10.classes
    else:
        x_tr, y_tr = synthetic_cifar(3000, seed=0)
        x_te, y_te = synthetic_cifar(600, seed=1)
        names = [str(i) for i in range(10)]

    n_val = len(x_tr) // 6  # validation comes from the training data; the test set is only used once, at the end
    x_tr, y_tr, x_val, y_val = x_tr[n_val:], y_tr[n_val:], x_tr[:n_val], y_tr[:n_val]

    work = tempfile.mkdtemp(prefix="axyvora-ex22-")
    shard_paths = write_shards((x_tr, y_tr), os.path.join(work, "shards"), samples_per_shard=500)
    train_loader = DataLoader(ShardedDataset(os.path.join(work, "shards", "*.npz"), shuffle_shards=True,
                                             shuffle_buffer=1000, seed=0),
                              batch_size=64, num_workers=4, worker_type="process", persistent_workers=True,
                              transform=Augment())
    print(f"data: {len(x_tr)} training images in {len(shard_paths)} shards, 4 persistent worker processes")

    ax.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Linear(64, 10))
    params = {"epochs": args.epochs, "lr": 3e-3, "batch_size": 64, "dataset": "cifar10" if args.cifar10 else "synth"}
    tracker = Tracker(os.path.join(work, "experiments"))
    with tracker.start_run("cifar10", params=params, tensorboard=True) as run:
        opt = ax.optim.AdamW(model.parameters(), lr=params["lr"])
        steps = args.epochs * (-(-len(x_tr) // params["batch_size"]) + 1)  # +1 per epoch: shard boundaries
        # one-cycle: warm up, then anneal to ~0, so the last epoch ends on a settled model instead of
        # wherever a constant learning rate happens to leave it
        sched = ax.optim.lr_scheduler.OneCycleLR(opt, max_lr=params["lr"], total_steps=steps)
        trainer = Trainer(model, opt, nn.CrossEntropyLoss(), metrics=["accuracy"], scheduler=sched,
                          scheduler_interval="step", callbacks=[TrackingCallback(run)], verbose=0)
        for epoch in range(args.epochs):
            train_loader.dataset.set_epoch(epoch)
            trainer.fit(train_loader, val_data=(x_val, y_val), epochs=1)
            val = run.metric_history("val_accuracy")
            print(f"epoch {epoch + 1}: val_accuracy {val[-1][1]:.3f}" if val else f"epoch {epoch + 1}")
        train_loader.close()

        model.eval()
        with ax.no_grad():
            logits = np.concatenate([model(ax.tensor(x_te[i:i + 256])).numpy() for i in range(0, len(x_te), 256)])
        report = evaluate_classification(y_te, logits, class_names=names, name="cifar10-cnn")
        run.log_metrics({"test_accuracy": report.metrics["accuracy"], "test_macro_f1": report.metrics["macro_f1"]})
        run.log_artifact(report.to_html().encode(), "evaluation.html")
        model_path = run.log_model(model, x_te[:1], dynamic_batch=True)
    print(f"test accuracy {report.metrics['accuracy']:.3f}, macro F1 {report.metrics['macro_f1']:.3f}")
    print("\n".join(report.to_markdown().splitlines()[:8]))

    registry = ModelRegistry(os.path.join(work, "registry"))
    version = registry.register("clf", model_path, metrics=report.metrics, run_id=run.run_id)
    registry.transition("clf", version, "production")
    print(f"registry: clf version {version} -> {registry.get('clf', version)['stage']}")
    served = registry.load("clf", stage="production").run(x_te[:8])
    assert np.array_equal(served.argmax(1), logits[:8].argmax(1))

    detector = DriftDetector(features_of({"input": x_tr[:2000]}))
    clean = detector.detect(features_of({"input": x_te}))
    shifted = detector.detect(features_of({"input": np.clip(x_te * 0.6 + 0.3, 0, 1)}))
    print(f"drift on the brightness-shifted test set: {'yes' if shifted.dataset_drift else 'no'} "
          f"({', '.join(shifted.drifted)} drifted); on the clean test set: {'yes' if clean.dataset_drift else 'no'}")
    print(f"experiments, TensorBoard logs and the registry are in {work}")
    print(f"  tensorboard --logdir {os.path.join(work, 'experiments')}")

    assert report.metrics["accuracy"] > (0.5 if args.cifar10 else 0.8)
    assert shifted.dataset_drift and not clean.dataset_drift


if __name__ == "__main__":  # required: process workers re-import this module
    main()
