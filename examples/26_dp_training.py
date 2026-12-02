"""Differentially private training (DP-SGD) with privacy accounting.

Trains the same classifier with and without differential privacy and reports the
(epsilon, delta) guarantee of the private model. DP-SGD uses Poisson sampling,
per-example gradients (batched vmap), per-example clipping to norm C and Gaussian
noise sigma * C; the RDP accountant converts the noise and sampling rate into epsilon.
The noise multiplier is chosen for a target epsilon before training.
Run: python examples/26_dp_training.py

Expected output (Apple M-series laptop, ~30 s):
    non-private accuracy 0.888
    noise multiplier for epsilon=3.0 at delta=1e-05 over 310 steps: 1.174
    DP accuracy 0.690   privacy spent: epsilon = 3.00 (delta = 1e-05)
"""

import numpy as np

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora import privacy
from axyvora.data import datasets

ax.manual_seed(0)
x, y = datasets.make_digits(5000, size=16, noise=0.1, seed=0, flat=True)
x, y = x.astype(np.float32), y.astype(np.int64)
x_tr, y_tr, x_te, y_te = x[:4000], y[:4000], x[4000:], y[4000:]


def make_model():
    ax.manual_seed(0)
    return nn.Sequential(nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 10))  # no BatchNorm (mixes examples)


def accuracy(model):
    with ax.no_grad():
        return float((model(ax.tensor(x_te)).numpy().argmax(1) == y_te).mean())


baseline = make_model()
opt = ax.optim.Adam(baseline.parameters(), lr=3e-3)
for _ in range(10):
    for i in range(0, len(x_tr), 64):
        loss = F.cross_entropy(baseline(ax.tensor(x_tr[i:i + 64])), ax.tensor(y_tr[i:i + 64]))
        opt.zero_grad()
        loss.backward()
        opt.step()
print(f"non-private accuracy {accuracy(baseline):.3f}")

epochs, sample_rate, delta, target_eps = 10, 128 / len(x_tr), 1e-5, 3.0
steps = epochs * round(1 / sample_rate)
sigma = privacy.get_noise_multiplier(target_eps, delta, sample_rate, steps)
print(f"noise multiplier for epsilon={target_eps} at delta={delta} over {steps} steps: {sigma:.3f}")

model = make_model()
sampler = privacy.PoissonSampler(len(x_tr), sample_rate, seed=0)
dp = privacy.DPOptimizer(model, ax.optim.Adam(model.parameters(), lr=3e-3), noise_multiplier=sigma,
                         max_grad_norm=1.0, sample_rate=sample_rate, num_samples=len(x_tr), seed=0)
for _ in range(epochs):
    for idx in sampler:
        dp.step(F.cross_entropy, x_tr[idx], y_tr[idx])
eps = dp.epsilon(delta)
print(f"DP accuracy {accuracy(model):.3f}   privacy spent: epsilon = {eps:.2f} (delta = {delta})")
print("The guarantee holds for this training run: Poisson sampling, per-example clipping and the recorded noise;")
print("hyper-parameter search on the same data would consume additional privacy budget.")
assert dp.accountant.steps == steps and eps <= target_eps + 0.01 and accuracy(model) > 0.6
