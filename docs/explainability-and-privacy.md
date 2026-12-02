# Explainability, robustness and differential privacy

## Attributions (`ax.explain`)

```python
from axyvora import explain

sal = explain.saliency(model, x)                                   # |d score / d x|
ixg = explain.input_x_gradient(model, x, target=y)
attr, gap = explain.integrated_gradients(model, x, baseline=None, steps=64)
sg = explain.smoothgrad(model, x, samples=25, noise=0.15)
png_rgb = explain.attribution_heatmap(attr[0], image=x[0])         # (H, W, 3) uint8 overlay
```

`model` maps a batch to class scores; `target` defaults to the predicted class. Integrated gradients uses the
trapezoidal rule and returns the **completeness gap** `sum(attr) - (f(x) - f(baseline))` per example — it is
exact for linear models and shrinks as `steps` grows (tested), so you can check that the attributions add up.
Heatmaps can be written with `axyvora.tracking.tensorboard.encode_png` or logged to TensorBoard.

## Adversarial robustness

```python
adv = explain.fgsm(model, x, y, eps=0.1)                                 # one signed-gradient step
adv = explain.pgd(model, x, y, eps=0.1, steps=20, norm="linf")           # or norm="l2"; targeted=True
curve = explain.robustness_curve(model, x, y, [0, 0.05, 0.1], attack="pgd")
```

Attacks clip to the valid input range (`clip=(0, 1)` by default; `None` disables) and PGD projects onto the
L∞ or L2 ball after every step (tested). `examples/25_explain_and_robustness.py` shows PGD driving a CNN's
accuracy from 0.81 to 0.01 at ε = 0.1, and PGD adversarial training raising it to 0.25.

## Differential privacy (`ax.privacy`)

```python
from axyvora import privacy

q = 128 / len(x_train)
sigma = privacy.get_noise_multiplier(target_epsilon=3.0, delta=1e-5, sample_rate=q, steps=steps)
sampler = privacy.PoissonSampler(len(x_train), q, seed=0)
dp = privacy.DPOptimizer(model, ax.optim.Adam(model.parameters(), lr=3e-3), noise_multiplier=sigma,
                         max_grad_norm=1.0, sample_rate=q, num_samples=len(x_train))
for idx in sampler:
    dp.step(F.cross_entropy, x_train[idx], y_train[idx])
print(dp.epsilon(delta=1e-5))
```

* **Mechanism:** Poisson sampling, per-example gradients (batched `vmap(grad)`), per-example clipping to
  `max_grad_norm`, Gaussian noise with standard deviation `noise_multiplier * max_grad_norm`, division by the
  expected batch size. `per_sample_gradients` and `clip_per_sample` are available separately.
* **Accounting:** `RDPAccountant` implements the Rényi-DP analysis of the subsampled Gaussian mechanism (Mironov,
  Talwar & Zhang, 2019) and the RDP→(ε, δ) conversion of Balle et al. (2020). Results match Opacus' RDP
  accountant to < 1e-8 relative difference, and `get_noise_multiplier` returns the same σ as Opacus (tested).
* **What the guarantee covers:** only training that uses `PoissonSampler` (the analysis assumes Poisson
  subsampling), the recorded noise multiplier and sample rate, and no other access to the data. Choosing
  hyper-parameters by evaluating many private runs on the same data spends additional, unaccounted privacy.
  Models with BatchNorm are rejected (it mixes examples); use GroupNorm or LayerNorm.
* **Cost:** example 26 trains a 256→128→10 classifier to 0.69 test accuracy at ε = 3, δ = 1e-5 versus 0.89
  without privacy.
