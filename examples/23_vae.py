"""Variational autoencoder with ax.distributions (reparameterisation, analytic KL).

Trains a VAE on 12x12 digit images (144 pixels -> 16 latent dimensions): the encoder
outputs a diagonal Normal posterior q(z|x), samples are drawn with ``rsample``
(differentiable), the decoder outputs Bernoulli pixel logits (cross-entropy on
intensities in [0, 1]), and the KL term to the standard-normal prior is analytic
and annealed from 0 to 1 over the first 1000 steps (avoids posterior collapse).
Run: python examples/23_vae.py

Expected output (Apple M-series laptop, ~30 s):
    epoch  1  ELBO -60.5   ...   epoch 60  ELBO -43.9
    reconstruction error (mean |x - x_hat|): 0.08 vs 0.12 for the mean image
    5-NN accuracy on the 16-d latent mean: 0.60 (raw 144-pixel images: 0.79, chance 0.10)
"""

import numpy as np

import axyvora as ax
import axyvora.nn as nn
from axyvora import distributions as D
from axyvora.data import datasets

ax.manual_seed(0)
x, y = datasets.make_digits(2000, size=12, noise=0.05, seed=0, flat=True)
x = x.astype(np.float32)  # pixel intensities in [0, 1]
x_tr, x_te, y_te = x[:1600], x[1600:], y[1600:]

latent = 16
encoder = nn.Sequential(nn.Linear(144, 256), nn.ReLU(), nn.Linear(256, 2 * latent))
decoder = nn.Sequential(nn.Linear(latent, 256), nn.ReLU(), nn.Linear(256, 144))
opt = ax.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=2e-3)


def posterior(xb):
    h = encoder(xb)
    return D.Normal(h[:, :latent], ax.exp(0.5 * h[:, latent:]) + 1e-4)


def elbo(xb, beta=1.0):
    q = posterior(xb)
    z = q.rsample()
    prior = D.Normal(np.zeros(q.loc.shape, np.float32), np.ones(q.loc.shape, np.float32))
    rec = D.Bernoulli(logits=decoder(z)).log_prob(xb).sum(axis=-1)
    return (rec - beta * D.kl_divergence(q, prior).sum(axis=-1)).mean()


rng = np.random.default_rng(0)
step = 0
for epoch in range(60):
    perm = rng.permutation(len(x_tr))
    vals = []
    for i in range(0, len(x_tr), 64):
        xb = ax.tensor(x_tr[perm[i:i + 64]])
        loss = -elbo(xb, beta=min(1.0, step / 1000))
        step += 1
        opt.zero_grad()
        loss.backward()
        opt.step()
        vals.append(-float(loss.item()))
    if epoch in (0, 59):
        print(f"epoch {epoch + 1:2d}  ELBO {np.mean(vals):.1f}")

with ax.no_grad():
    q = posterior(ax.tensor(x_te))
    recon = ax.sigmoid(decoder(q.mean)).numpy()
    z_te = q.mean.numpy()
    z_tr = posterior(ax.tensor(x_tr[:800])).mean.numpy()
err = float(np.abs(recon - x_te).mean())
base = float(np.abs(x_tr.mean(0) - x_te).mean())
print(f"reconstruction error (mean |x - x_hat|): {err:.2f} vs {base:.2f} for the mean image")
d = ((z_te[:, None] - z_tr[None]) ** 2).sum(-1)
pred = y[:800][np.argsort(d, axis=1)[:, :5]]
knn = float((np.array([np.bincount(p, minlength=10).argmax() for p in pred]) == y_te).mean())
d_raw = ((x_te[:, None] - x_tr[None, :800]) ** 2).sum(-1)
pred_raw = y[:800][np.argsort(d_raw, axis=1)[:, :5]]
knn_raw = float((np.array([np.bincount(p, minlength=10).argmax() for p in pred_raw]) == y_te).mean())
print(f"5-NN accuracy on the {latent}-d latent mean: {knn:.2f} "
      f"(raw 144-pixel images: {knn_raw:.2f}, chance 0.10)")
assert err < 0.8 * base and knn > 0.5
