"""Convolutional network for image classification, then export for production.

Uses procedurally generated 16x16 digit images by default (no download).
Pass ``--mnist`` to train on real MNIST (downloads ~11 MB, verified by MD5).
Run: python examples/03_cnn_image_classification.py [--mnist] [--epochs N]
"""

import argparse
import os
import sys
import tempfile
import time

import numpy as np

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora.data import DataLoader, TensorDataset, datasets, transforms

parser = argparse.ArgumentParser()
parser.add_argument("--mnist", action="store_true")
parser.add_argument("--epochs", type=int, default=4)
# in a notebook cell the kernel has its own arguments (-f kernel.json): keep only ours
args = parser.parse_known_args()[0] if "ipykernel" in sys.modules else parser.parse_args()
ax.manual_seed(0)

if args.mnist:
    train_ds, test_ds = datasets.MNIST(train=True), datasets.MNIST(train=False)
    x_train, y_train = train_ds.arrays()
    x_test, y_test = test_ds.arrays()
    x_train, y_train = x_train[:20000], y_train[:20000]  # keep the CPU demo short
    size = 28
else:
    x_all, y_all = datasets.make_digits(6000, size=16, noise=0.15, seed=0)
    x_train, y_train, x_test, y_test = x_all[:5000], y_all[:5000], x_all[5000:], y_all[5000:]
    size = 16


class SmallCNN(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(2)
        self.drop = nn.Dropout(0.25)
        self.fc = nn.Linear(32 * (size // 4) ** 2, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        return self.fc(self.drop(x.flatten(1)))


model = SmallCNN(size)
optimizer = ax.optim.Adam(model.parameters(), lr=2e-3)
augment = transforms.Compose([transforms.RandomCrop(size, padding=1), transforms.GaussianNoise(0.03)])
loader = DataLoader(TensorDataset(x_train, y_train), batch_size=64, shuffle=True,
                    transform=lambda b: (augment(b[0]), b[1]))
print(f"training on {len(x_train)} images of {size}x{size}, {model.num_parameters():,} parameters")

for epoch in range(args.epochs):
    model.train()
    t0, total, seen = time.time(), 0.0, 0
    for xb, yb in loader:
        loss = F.cross_entropy(model(xb), yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(yb)
        seen += len(yb)
    model.eval()
    with ax.no_grad():
        logits = np.concatenate([model(ax.tensor(x_test[i:i + 500])).numpy() for i in range(0, len(x_test), 500)])
    acc = (logits.argmax(1) == y_test).mean()
    print(f"epoch {epoch + 1}  loss {total / seen:.4f}  test acc {acc:.4f}  ({time.time() - t0:.1f}s)")

# --- export to a portable graph and verify the runtime ------------------------------------------
path = os.path.join(tempfile.gettempdir(), "cnn.axm")
prog = ax.export(model, ax.tensor(x_test[:2]), path, dynamic_batch=True,
                 metadata={"labels": [str(i) for i in range(10)], "input": f"1x{size}x{size} grayscale"})
print(prog.summary())
session = ax.load_model(path)
probs = session.run(x_test[:8])
print("exported model predictions:", probs.argmax(1), " labels:", y_test[:8])
assert np.array_equal(probs.argmax(1), logits[:8].argmax(1))
print(f"saved {path} ({os.path.getsize(path) / 1e3:.0f} kB). Serve it with:  axyvora serve {path}")
assert acc > 0.9
