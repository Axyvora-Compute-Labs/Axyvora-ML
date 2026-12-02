"""Compiler and GPU: optimise an inference graph, profile it, and train on a GPU when one is present.

1. build a small CNN with BatchNorm and a LayerNorm head, train it briefly;
2. ``ax.compile`` it: BatchNorm folds into the convolutions, LayerNorm becomes one
   fused kernel, element-wise chains are fused — check the outputs are unchanged
   and print the per-op profile;
3. train the same model on ``cuda`` if an NVIDIA GPU + CuPy are available
   (otherwise say so and train in float16 on the CPU to show reduced precision).
Run: python examples/21_compile_and_gpu.py

Expected output (Apple M-series laptop, no CUDA GPU):
    graph: 29 nodes -> 11 nodes  (fold_affine removed 8, fuse_normalization removed 8)
    max |compiled - eager| = 3e-06
    op                   calls    ms/run      %
    Conv2d                   2     ...
    no CUDA GPU found: mixed-precision (float16) training on the CPU instead
    float16 training: loss 2.4 -> 0.1 (weights float16, master copies float32, skipped steps 3)
"""

import numpy as np

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora import gpu
from axyvora.data import datasets

ax.manual_seed(0)
x, y = datasets.make_digits(1024, size=12, noise=0.1, seed=0)  # (N, 1, 12, 12)
x, y = x.astype(np.float32), y.astype(np.int64)


def make_model():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 3 * 3, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 10))


def train(model, xs, ys, steps, lr=3e-3, device="cpu", dtype=np.float32):
    opt = ax.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(0)
    losses = []
    for _ in range(steps):
        idx = rng.integers(0, len(xs), 64)
        xb = ax.tensor(xs[idx].astype(dtype), device=device)
        yb = ax.tensor(ys[idx], device=device)
        loss = F.cross_entropy(model(xb).astype(np.float32), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    return losses


model = make_model()
train(model, x, y, 60)
model.eval()

fast = ax.compile(model)
with ax.no_grad():
    ref = model(ax.tensor(x[:256])).numpy()
out = fast(x[:256]).numpy()
rep = fast.report
print(f"graph: {rep['nodes_before']} nodes -> {rep['nodes_after']} nodes  "
      f"(fold_affine removed {rep['fold_affine']}, fuse_normalization removed {rep['fuse_normalization']})")
err = float(np.abs(out - ref).max())
print(f"max |compiled - eager| = {err:.0e}")
print(fast.profile(x[:256], runs=5).table(8))
assert err < 1e-4 and rep["nodes_after"] < rep["nodes_before"]

if gpu.is_available():
    print(f"training on {gpu.get_device_name(0)}")
    gmodel = make_model().to("cuda")
    losses = train(gmodel, x, y, 100, device="cuda")
    gpu.synchronize()
    print(f"GPU training: loss {losses[0]:.2f} -> {losses[-1]:.2f}; {gpu.memory_summary()}")
else:
    # Pure float16 Adam is unstable (eps=1e-8 underflows to 0 in float16); mixed precision keeps
    # float32 master weights and scales the loss, which is the correct way to train in float16.
    print("no CUDA GPU found: mixed-precision (float16) training on the CPU instead")
    hmodel = make_model()
    mp = ax.amp.MixedPrecisionOptimizer(hmodel, ax.optim.Adam, lr=3e-3)
    rng = np.random.default_rng(0)
    losses = []
    with np.errstate(over="ignore", invalid="ignore"):  # fp16 overflows are expected: the scaler skips them
        for _ in range(100):
            idx = rng.integers(0, len(x), 64)
            loss = F.cross_entropy(hmodel(mp.cast(x[idx])).astype(np.float32), ax.tensor(y[idx]))
            mp.zero_grad()
            mp.backward(loss)
            mp.step()
            losses.append(float(loss.item()))
    print(f"float16 training: loss {losses[0]:.1f} -> {losses[-1]:.1f} "
          f"(weights {hmodel[0].weight.dtype}, master copies float32, skipped steps {mp.skipped_steps})")
assert losses[-1] < 0.6 * losses[0]
