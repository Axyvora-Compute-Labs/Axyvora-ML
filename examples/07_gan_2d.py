"""Generative adversarial network learning a ring of 8 Gaussians.

Shows two models / two optimizers, ``detach()`` for the discriminator step,
and the non-saturating generator loss.
Run: python examples/07_gan_2d.py
"""

import numpy as np

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F

ax.manual_seed(1)
rng = np.random.default_rng(1)
MODES = np.array([[2 * np.cos(a), 2 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)])


def real_batch(n: int) -> ax.Tensor:
    centers = MODES[rng.integers(0, 8, n)]
    return ax.tensor((centers + 0.05 * rng.standard_normal((n, 2))).astype(np.float32))


G = nn.Sequential(nn.Linear(8, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))
D = nn.Sequential(nn.Linear(2, 128), nn.LeakyReLU(0.2), nn.Linear(128, 128), nn.LeakyReLU(0.2), nn.Linear(128, 1))
opt_g = ax.optim.Adam(G.parameters(), lr=1e-3, betas=(0.5, 0.999))
opt_d = ax.optim.Adam(D.parameters(), lr=1e-3, betas=(0.5, 0.999))
ones, zeros = ax.ones(256, 1), ax.zeros(256, 1)

for step in range(2500):
    # discriminator: real -> 1, fake -> 0
    fake = G(ax.randn(256, 8)).detach()
    d_loss = (F.binary_cross_entropy_with_logits(D(real_batch(256)), ones)
              + F.binary_cross_entropy_with_logits(D(fake), zeros))
    opt_d.zero_grad()
    d_loss.backward()
    opt_d.step()
    # generator: make D believe fakes are real
    g_loss = F.binary_cross_entropy_with_logits(D(G(ax.randn(256, 8))), ones)
    opt_g.zero_grad()
    g_loss.backward()
    opt_g.step()
    if step % 500 == 0:
        print(f"step {step:5d}  d_loss {d_loss.item():.3f}  g_loss {g_loss.item():.3f}")

with ax.no_grad():
    samples = G(ax.randn(2000, 8)).numpy()
dist = np.linalg.norm(samples[:, None, :] - MODES[None], axis=-1)
nearest = dist.argmin(1)
close = dist.min(1) < 0.5
covered = len(np.unique(nearest[close]))
print(f"samples within 0.5 of a mode: {close.mean():.1%}; modes covered: {covered}/8")
assert close.mean() > 0.5 and covered >= 5
