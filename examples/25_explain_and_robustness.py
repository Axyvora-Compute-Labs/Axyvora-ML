"""Explainability and adversarial robustness for an image classifier.

1. train a small CNN on 16x16 digit images;
2. explain predictions with saliency maps and integrated gradients (with the
   completeness check), and save the heatmaps as PNG files;
3. attack the model with FGSM and PGD and print its robustness curve;
4. adversarially train it (PGD examples in every batch) and compare the curves.
Run: python examples/25_explain_and_robustness.py

Expected output (Apple M-series laptop, ~60 s):
    clean test accuracy 0.807
    integrated gradients completeness gap: max |sum(attr) - (f(x) - f(0))| = 1.5e-02
    attribution inside the digit strokes: 63% of |IG| (strokes cover 10% of pixels)
    robustness (PGD, L-inf)  eps=0.00: 0.81  eps=0.05: 0.32  eps=0.10: 0.01  eps=0.20: 0.00
    FGSM at eps=0.10: 0.03 (PGD is the stronger attack: 0.01)
    after adversarial training eps=0.00: 0.83  eps=0.05: 0.57  eps=0.10: 0.25  eps=0.20: 0.00
"""

import os
import tempfile

import numpy as np

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora import explain
from axyvora.data import datasets
from axyvora.tracking.tensorboard import encode_png

ax.manual_seed(0)
x, y = datasets.make_digits(2400, size=16, noise=0.1, seed=0)
x = np.clip(x, 0, 1).astype(np.float32)
x_tr, y_tr, x_te, y_te = x[:2000], y[:2000], x[2000:], y[2000:]


def make_model():
    return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Flatten(), nn.Linear(32 * 4 * 4, 10))


def train(model, epochs, adversarial=False):
    opt = ax.optim.Adam(model.parameters(), lr=2e-3)
    rng = np.random.default_rng(0)
    for _ in range(epochs):
        perm = rng.permutation(len(x_tr))
        for i in range(0, len(x_tr), 64):
            xb, yb = x_tr[perm[i:i + 64]], y_tr[perm[i:i + 64]]
            if adversarial:  # half clean, half PGD examples (Madry et al.)
                model.eval()
                adv = explain.pgd(model, xb[:32], yb[:32], eps=0.1, steps=5, seed=i).numpy()
                model.train()
                xb = np.concatenate([adv, xb[32:]])
            loss = F.cross_entropy(model(ax.tensor(xb)), ax.tensor(yb))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


model = train(make_model(), 4)
with ax.no_grad():
    acc = float((model(ax.tensor(x_te)).numpy().argmax(1) == y_te).mean())
print(f"clean test accuracy {acc:.3f}")

attr, delta = explain.integrated_gradients(model, x_te[:16], steps=64)
print(f"integrated gradients completeness gap: max |sum(attr) - (f(x) - f(0))| = {np.abs(delta.numpy()).max():.1e}")
strokes = x_te[:16, 0] > 0.5
a = np.abs(attr.numpy()[:, 0])
inside = float(a[strokes].sum() / a.sum())
print(f"attribution inside the digit strokes: {100 * inside:.0f}% of |IG| (strokes cover {100 * strokes.mean():.0f}% "
      "of pixels)")
out = tempfile.mkdtemp(prefix="axyvora-ex25-")
sal = explain.saliency(model, x_te[:4], reduce_channels=True).numpy()
for i in range(4):
    for name, m in (("ig", attr.numpy()[i, 0]), ("saliency", sal[i])):
        with open(os.path.join(out, f"{name}_{i}.png"), "wb") as f:
            f.write(encode_png(explain.attribution_heatmap(m, image=x_te[i])))
print(f"heatmaps written to {out}")

eps_values = [0.0, 0.05, 0.1, 0.2]
curve = explain.robustness_curve(model, x_te, y_te, eps_values, attack="pgd", steps=10, seed=0)
print("robustness (PGD, L-inf)  " + "  ".join(f"eps={e:.2f}: {v:.2f}" for e, v in curve.items()))
fgsm_acc = explain.robustness_curve(model, x_te, y_te, [0.1], attack="fgsm")[0.1]
print(f"FGSM at eps=0.10: {fgsm_acc:.2f} (PGD is the stronger attack: {curve[0.1]:.2f})")

ax.manual_seed(0)
robust = train(make_model(), 4, adversarial=True)
curve_r = explain.robustness_curve(robust, x_te, y_te, eps_values, attack="pgd", steps=10, seed=0)
print("after adversarial training " + "  ".join(f"eps={e:.2f}: {v:.2f}" for e, v in curve_r.items()))

assert acc > 0.75 and np.abs(delta.numpy()).max() < 0.05 and inside > strokes.mean()
assert curve[0.2] < curve[0.0] and fgsm_acc >= curve[0.1] - 0.02 and curve_r[0.1] > curve[0.1]
