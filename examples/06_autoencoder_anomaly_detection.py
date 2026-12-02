"""Unsupervised anomaly detection with a convolutional autoencoder.

The autoencoder is trained only on "normal" digit images (0-4).  Images of
unseen digits (5-9) reconstruct worse, so reconstruction error is an anomaly
score; we report ROC-AUC and pick a threshold at the 95th percentile of
normal errors.  The decoder outputs logits trained with BCE-with-logits, which
avoids the vanishing gradients of a saturated sigmoid + MSE on mostly-black images.
Run: python examples/06_autoencoder_anomaly_detection.py
"""

import numpy as np

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora import metrics
from axyvora.data import DataLoader, TensorDataset, datasets

ax.manual_seed(0)
x, y = datasets.make_digits(6000, size=16, noise=0.05, seed=1)
normal = y <= 4
x_train = x[normal][:2500]
x_eval, y_eval = x[2500 * 2:], y[2500 * 2:]
is_anomaly = (y_eval >= 5).astype(int)


class ConvAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),   # 16 -> 8
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),  # 8 -> 4
            nn.Flatten(), nn.Linear(32 * 16, 16),
        )
        self.dec_fc = nn.Linear(16, 32 * 16)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU(),  # 4 -> 8
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1),               # 8 -> 16
        )

    def forward(self, img):
        z = self.enc(img)
        h = F.relu(self.dec_fc(z)).reshape(-1, 32, 4, 4)
        return self.dec(h)  # logits


model = ConvAE()
opt = ax.optim.Adam(model.parameters(), lr=2e-3)
loader = DataLoader(TensorDataset(x_train), batch_size=64, shuffle=True)
for epoch in range(12):
    total = 0.0
    for (xb,) in loader:
        loss = F.binary_cross_entropy_with_logits(model(xb), xb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(xb)
    if epoch % 3 == 0 or epoch == 11:
        print(f"epoch {epoch + 1:2d}  reconstruction bce {total / len(x_train):.5f}")

model.eval()
with ax.no_grad():
    recon = ax.sigmoid(model(ax.tensor(x_eval))).numpy()
score = ((recon - x_eval) ** 2).mean(axis=(1, 2, 3))
auc = metrics.roc_auc_score(is_anomaly, score)
threshold = np.percentile(score[is_anomaly == 0], 95)
flagged = score > threshold
print(f"ROC-AUC (normal 0-4 vs anomalous 5-9): {auc:.3f}")
print(f"threshold {threshold:.4f}: recall on anomalies {flagged[is_anomaly == 1].mean():.2f}, "
      f"false-positive rate {flagged[is_anomaly == 0].mean():.2f}")
assert auc > 0.75
