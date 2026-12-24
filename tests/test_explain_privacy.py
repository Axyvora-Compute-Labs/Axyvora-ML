"""Explainability, adversarial robustness and differential privacy."""

import time

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
import axyvora.nn.functional as F
from axyvora import explain, privacy

R = np.random.default_rng(0)


def f32(*s):
    return R.standard_normal(s).astype(np.float32)


def _clf(seed=0):
    ax.manual_seed(seed)
    return nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 3)).eval()


# --------------------------------------------------------------------------- #
# attributions
# --------------------------------------------------------------------------- #
def test_saliency_and_input_x_gradient_equal_analytic_gradients():
    w = f32(6, 3)
    model = lambda x: x @ ax.tensor(w)  # noqa: E731 - linear model: d score_c / dx = w[:, c]
    x = f32(4, 6)
    s = explain.saliency(model, x, target=[0, 1, 2, 1], abs=False).numpy()
    np.testing.assert_allclose(s, w[:, [0, 1, 2, 1]].T, rtol=1e-6)
    np.testing.assert_allclose(explain.input_x_gradient(model, x, target=2).numpy(), x * w[:, 2], rtol=1e-6)
    pred = (x @ w).argmax(1)
    np.testing.assert_allclose(explain.saliency(model, x).numpy(), np.abs(w[:, pred].T), rtol=1e-6)


def test_integrated_gradients_completeness_and_linear_exactness():
    w = f32(6, 3)
    x = f32(5, 6)
    attr, delta = explain.integrated_gradients(lambda v: v @ ax.tensor(w), x, target=1, steps=4)
    np.testing.assert_allclose(attr.numpy(), x * w[:, 1], rtol=1e-5, atol=1e-6)  # exact for linear models
    assert np.abs(delta.numpy()).max() < 1e-4
    model = _clf()
    gaps = [float(np.abs(explain.integrated_gradients(model, x, steps=s)[1].numpy()).max()) for s in (4, 32, 256)]
    assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 1e-3  # completeness gap shrinks with more steps
    base = f32(1, 6)
    attr, delta = explain.integrated_gradients(model, x, baseline=base, steps=128, batch_size=64)
    assert attr.shape == x.shape and np.abs(delta.numpy()).max() < 2e-3
    with pytest.raises(ValueError):
        explain.integrated_gradients(model, x, steps=0)


def test_smoothgrad_and_heatmap():
    model = _clf()
    x = f32(3, 6)
    sg = explain.smoothgrad(model, x, samples=10, noise=0.1, seed=0)
    assert sg.shape == x.shape
    np.testing.assert_allclose(explain.smoothgrad(model, x, samples=10, noise=0.0, seed=0).numpy(),
                               explain.saliency(model, x, abs=False).numpy(), rtol=1e-5, atol=1e-7)
    hm = explain.attribution_heatmap(f32(8, 9), image=R.random((1, 8, 9)))
    assert hm.shape == (8, 9, 3) and hm.dtype == np.uint8
    with pytest.raises(ValueError):
        explain.attribution_heatmap(f32(2, 3, 4, 5))


def test_cnn_saliency_with_channel_reduction():
    model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(4 * 5 * 5, 2)).eval()
    s = explain.saliency(model, R.random((2, 3, 5, 5)).astype(np.float32), reduce_channels=True)
    assert s.shape == (2, 5, 5) and np.all(s.numpy() >= 0)


# --------------------------------------------------------------------------- #
# adversarial attacks
# --------------------------------------------------------------------------- #
def _trained():
    ax.manual_seed(0)
    x = R.random((400, 6)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] > x[:, 2] + 0.5).astype(np.int64)
    model = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 2))
    opt = ax.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(300):
        loss = F.cross_entropy(model(ax.tensor(x)), ax.tensor(y))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval(), x, y


def test_fgsm_is_the_signed_gradient_step():
    model, x, y = _trained()
    adv = explain.fgsm(model, x[:20], y[:20], eps=0.05, clip=None).numpy()
    xt = ax.tensor(x[:20], requires_grad=True)
    F.cross_entropy(model(xt), ax.tensor(y[:20])).backward()
    np.testing.assert_allclose(adv, x[:20] + 0.05 * np.sign(xt.grad.numpy()), rtol=1e-6)
    clipped = explain.fgsm(model, x[:20], y[:20], eps=0.5).numpy()
    assert clipped.min() >= 0 and clipped.max() <= 1


@pytest.mark.parametrize("norm", ["linf", "l2"])
def test_pgd_stays_in_the_ball_and_beats_fgsm(norm):
    model, x, y = _trained()
    eps = 0.1 if norm == "linf" else 0.3
    adv = explain.pgd(model, x, y, eps=eps, steps=20, norm=norm, seed=0).numpy()
    d = adv - x
    if norm == "linf":
        assert np.abs(d).max() <= eps + 1e-6
    else:
        assert np.sqrt((d ** 2).sum(1)).max() <= eps + 1e-5
    assert adv.min() >= 0 and adv.max() <= 1

    def loss(v):
        with ax.no_grad():
            return float(F.cross_entropy(model(ax.tensor(v)), ax.tensor(y)).item())

    assert loss(adv) > loss(x)
    if norm == "linf":
        assert loss(adv) >= loss(explain.fgsm(model, x, y, eps=eps).numpy()) - 1e-6


def test_robustness_curve_decreases_and_targeted_attack():
    model, x, y = _trained()
    curve = explain.robustness_curve(model, x, y, [0.0, 0.05, 0.15, 0.3], attack="pgd", steps=10, seed=0)
    vals = list(curve.values())
    assert vals[0] > 0.9 and vals[0] >= vals[1] >= vals[2] >= vals[3] and vals[3] < vals[0] - 0.2
    target = 1 - y[:50]
    adv = explain.pgd(model, x[:50], target, eps=0.3, steps=30, targeted=True, seed=0)
    with ax.no_grad():
        hit = (model(adv).numpy().argmax(1) == target).mean()
    assert hit > 0.5
    with pytest.raises(ValueError):
        explain.robustness_curve(model, x, y, [0.1], attack="cw")


# --------------------------------------------------------------------------- #
# differential privacy
# --------------------------------------------------------------------------- #
def test_accountant_matches_opacus():
    rdp_ref = pytest.importorskip("opacus.accountants.analysis.rdp", reason="opacus is the reference accountant")
    for q, sigma, steps in ((0.01, 1.1, 1000), (0.004, 0.8, 5000), (0.1, 2.0, 50), (0.25, 1.5, 8), (1.0, 1.0, 3)):
        ours = privacy.compute_rdp(q, sigma, steps)
        ref = np.array(rdp_ref.compute_rdp(q=q, noise_multiplier=sigma, steps=steps, orders=privacy.DEFAULT_ORDERS))
        np.testing.assert_allclose(ours, ref, rtol=1e-8)
        e1 = privacy.rdp_to_epsilon(ours, 1e-5)[0]
        e2 = rdp_ref.get_privacy_spent(orders=privacy.DEFAULT_ORDERS, rdp=ref, delta=1e-5)[0]
        assert abs(e1 - e2) < 1e-8 * max(1, e2)


def test_accountant_properties():
    acc = privacy.RDPAccountant()
    assert acc.get_epsilon(1e-5) == 0.0
    acc.step(1.1, 0.01, steps=100)
    e100 = acc.get_epsilon(1e-5)
    acc.step(1.1, 0.01, steps=100)
    assert acc.steps == 200 and acc.get_epsilon(1e-5) > e100  # composition increases epsilon
    assert privacy.rdp_to_epsilon(privacy.compute_rdp(0.01, 2.0, 200), 1e-5)[0] < e100  # more noise: less loss
    # without subsampling the Gaussian mechanism has RDP alpha / (2 sigma^2) exactly
    np.testing.assert_allclose(privacy.compute_rdp(1.0, 2.0, 1, orders=[2, 8]), [2 / 8, 8 / 8])
    sigma = privacy.get_noise_multiplier(2.0, 1e-5, 0.01, 1000)
    assert abs(privacy.rdp_to_epsilon(privacy.compute_rdp(0.01, sigma, 1000), 1e-5)[0] - 2.0) < 0.02
    state = acc.state_dict()
    acc2 = privacy.RDPAccountant()
    acc2.load_state_dict(state)
    assert acc2.get_epsilon(1e-5) == acc.get_epsilon(1e-5)
    with pytest.raises(ValueError):
        privacy.rdp_to_epsilon([1.0], 0.0)


def test_accountant_is_fast_at_large_sample_rates():
    """The series for a fractional order near 1 has thousands of terms when the sample rate is large; each term
    must cost the same (a binomial recomputed per term made `get_noise_multiplier(3, 1e-5, 0.25, 8)` take 45 s)."""
    start = time.perf_counter()
    rdp = privacy.compute_rdp(0.5, 5.0, 1, orders=[1.05, 1.1])
    assert time.perf_counter() - start < 1.5  # 0.05 s, and 7.3 s with the recomputed binomial
    np.testing.assert_allclose(rdp, [0.0052787, 0.0055328], rtol=1e-4)


def test_per_sample_gradients_and_clipping():
    model = _clf()
    x, y = f32(8, 6), R.integers(0, 3, 8)
    g = privacy.per_sample_gradients(model, F.cross_entropy, x, y)
    for i in (0, 5):
        model.zero_grad()
        F.cross_entropy(model(ax.tensor(x[i:i + 1])), ax.tensor(y[i:i + 1])).backward()
        np.testing.assert_allclose(g["0.weight"].numpy()[i], model[0].weight.grad.numpy(), rtol=1e-5, atol=1e-7)
    clipped, norms = privacy.clip_per_sample(g, max_norm=0.1)
    cn = np.sqrt(sum((v.numpy().reshape(8, -1) ** 2).sum(1) for v in clipped.values()))
    assert np.all(cn <= 0.1 + 1e-6) and np.allclose(cn[norms > 0.1], 0.1, rtol=1e-4)


def test_dp_optimizer_noise_scale_and_noiseless_equivalence():
    model = _clf()
    x, y = f32(16, 6), R.integers(0, 3, 16)
    dp = privacy.DPOptimizer(model, ax.optim.SGD(model.parameters(), lr=0.1), noise_multiplier=0.0,
                             max_grad_norm=1e6, sample_rate=1.0, num_samples=16)
    noiseless = dp.privatize(F.cross_entropy, x, y)
    model.zero_grad()
    F.cross_entropy(model(ax.tensor(x)), ax.tensor(y)).backward()  # mean loss = average of per-example grads
    np.testing.assert_allclose(noiseless["0.weight"], model[0].weight.grad.numpy(), rtol=1e-5, atol=1e-7)
    dp2 = privacy.DPOptimizer(model, ax.optim.SGD(model.parameters(), lr=0.1), noise_multiplier=2.0,
                              max_grad_norm=0.5, sample_rate=0.5, num_samples=200, seed=0)
    noise = np.concatenate([dp2.privatize(F.cross_entropy, x[:0], y[:0])["0.weight"].ravel() for _ in range(50)])
    np.testing.assert_allclose(noise.std(), 2.0 * 0.5 / 100, rtol=0.05)  # sigma * C / expected batch size
    with pytest.raises(ValueError, match="BatchNorm"):
        privacy.DPOptimizer(nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2)), None, 1.0, 1.0, 0.1, 10)


def test_dp_training_learns_and_reports_epsilon():
    ax.manual_seed(0)
    x = R.random((1000, 6)).astype(np.float32)
    y = (x[:, 0] > 0.5).astype(np.int64)
    model = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 2))
    sampler = privacy.PoissonSampler(len(x), sample_rate=0.1, seed=0)
    dp = privacy.DPOptimizer(model, ax.optim.Adam(model.parameters(), lr=5e-3), noise_multiplier=1.0,
                             max_grad_norm=1.0, sample_rate=sampler.q, num_samples=len(x), seed=0)
    for _ in range(8):
        for idx in sampler:
            dp.step(F.cross_entropy, x[idx], y[idx])
    with ax.no_grad():
        acc = (model(ax.tensor(x)).numpy().argmax(1) == y).mean()
    eps = dp.epsilon(1e-5)
    assert acc > 0.85 and dp.accountant.steps == 80 and 0 < eps < 10
    sizes = [len(b) for b in privacy.PoissonSampler(1000, 0.05, steps=400, seed=1)]
    assert abs(np.mean(sizes) - 50) < 2 and np.std(sizes) > 3  # random batch sizes
