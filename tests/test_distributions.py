"""ax.distributions: densities, entropies, KL and gradients vs torch.distributions; sampling statistics."""

import numpy as np
import pytest

import axyvora as ax
from axyvora import distributions as D

try:
    import torch
    import torch.distributions as TD
except ImportError:  # pragma: no cover
    torch = TD = None
needs_torch = pytest.mark.skipif(torch is None, reason="needs PyTorch (reference implementation)")

R = np.random.default_rng(0)


def _pair(name):
    """(axyvora distribution, torch distribution, sample values) with identical float64 parameters."""
    mu, sig = R.standard_normal((3, 4)), R.random((3, 4)) + 0.3
    if name == "normal":
        return D.Normal(mu, sig), TD.Normal(torch.tensor(mu), torch.tensor(sig)), R.standard_normal((5, 3, 4))
    if name == "lognormal":
        return D.LogNormal(mu, sig), TD.LogNormal(torch.tensor(mu), torch.tensor(sig)), R.random((5, 3, 4)) + 0.1
    if name == "uniform":
        lo = R.standard_normal(4)
        return D.Uniform(lo, lo + 2), TD.Uniform(torch.tensor(lo), torch.tensor(lo + 2)), lo + R.random((6, 4)) * 2
    if name == "exponential":
        return D.Exponential(sig), TD.Exponential(torch.tensor(sig)), R.random((5, 3, 4)) * 3
    if name == "laplace":
        return D.Laplace(mu, sig), TD.Laplace(torch.tensor(mu), torch.tensor(sig)), R.standard_normal((5, 3, 4))
    if name == "bernoulli_logits":
        return D.Bernoulli(logits=mu), TD.Bernoulli(logits=torch.tensor(mu)), (R.random((5, 3, 4)) > 0.5) * 1.0
    if name == "bernoulli_probs":
        p = R.uniform(0.05, 0.95, (3, 4))
        return D.Bernoulli(probs=p), TD.Bernoulli(probs=torch.tensor(p)), (R.random((5, 3, 4)) > 0.5) * 1.0
    if name == "categorical":
        logits = R.standard_normal((3, 6))
        return (D.Categorical(logits=logits), TD.Categorical(logits=torch.tensor(logits)),
                R.integers(0, 6, (5, 3)))
    if name == "mvn":
        loc = R.standard_normal((2, 3))
        a = R.standard_normal((2, 3, 3))
        cov = a @ a.transpose(0, 2, 1) + np.eye(3)
        return (D.MultivariateNormal(loc, covariance_matrix=cov),
                TD.MultivariateNormal(torch.tensor(loc), covariance_matrix=torch.tensor(cov)),
                R.standard_normal((4, 2, 3)))
    if name == "independent":
        return (D.Independent(D.Normal(mu, sig), 1), TD.Independent(TD.Normal(torch.tensor(mu), torch.tensor(sig)), 1),
                R.standard_normal((5, 3, 4)))
    raise KeyError(name)


NAMES = ["normal", "lognormal", "uniform", "exponential", "laplace", "bernoulli_logits", "bernoulli_probs",
         "categorical", "mvn", "independent"]


@needs_torch
@pytest.mark.parametrize("name", NAMES)
def test_log_prob_entropy_moments_match_torch(name):
    ours, ref, x = _pair(name)
    assert ours.batch_shape == tuple(ref.batch_shape) and ours.event_shape == tuple(ref.event_shape)
    np.testing.assert_allclose(ours.log_prob(x).numpy(), ref.log_prob(torch.tensor(x)).numpy(), rtol=1e-9,
                               atol=1e-9)
    np.testing.assert_allclose(ours.entropy().numpy(), ref.entropy().numpy(), rtol=1e-9, atol=1e-9)
    if name != "categorical":
        np.testing.assert_allclose(ours.mean.numpy(), ref.mean.numpy(), rtol=1e-9)
        np.testing.assert_allclose(ours.variance.numpy(), ref.variance.numpy(), rtol=1e-9)
    if hasattr(ours, "cdf"):
        np.testing.assert_allclose(ours.cdf(x).numpy(), ref.cdf(torch.tensor(x)).numpy(), rtol=1e-7, atol=1e-9)


KL_PAIRS = ["normal", "bernoulli_logits", "categorical", "uniform", "exponential", "laplace", "mvn", "independent"]


@needs_torch
@pytest.mark.parametrize("name", KL_PAIRS)
def test_kl_divergence_matches_torch(name):
    p, tp, _ = _pair(name)
    q, tq, _ = _pair(name)
    if name == "uniform":  # p inside q
        q, tq = D.Uniform(p.low - 1, p.high + 0.5), TD.Uniform(tp.low - 1, tp.high + 0.5)
    np.testing.assert_allclose(D.kl_divergence(p, q).numpy(), TD.kl_divergence(tp, tq).numpy(), rtol=1e-8,
                               atol=1e-10)


@needs_torch
@pytest.mark.parametrize("name", ["normal", "laplace", "mvn", "lognormal", "exponential"])
def test_log_prob_gradients_match_torch(name):
    if name == "mvn":
        loc, a = R.standard_normal(3), R.standard_normal((3, 3))
        L = np.linalg.cholesky(a @ a.T + np.eye(3))
        x = R.standard_normal((4, 3))
        al, aL = ax.tensor(loc, requires_grad=True), ax.tensor(L, requires_grad=True)
        D.MultivariateNormal(al, scale_tril=aL).log_prob(x).sum().backward()
        tl, tL = torch.tensor(loc, requires_grad=True), torch.tensor(L, requires_grad=True)
        TD.MultivariateNormal(tl, scale_tril=tL).log_prob(torch.tensor(x)).sum().backward()
        np.testing.assert_allclose(al.grad.numpy(), tl.grad.numpy(), rtol=1e-8)
        np.testing.assert_allclose(np.tril(aL.grad.numpy()), np.tril(tL.grad.numpy()), rtol=1e-7, atol=1e-10)
        return
    ours, ref, x = _pair(name)
    params = {"normal": ("loc", "scale"), "laplace": ("loc", "scale"), "lognormal": ("loc", "scale"),
              "exponential": ("rate",)}[name]
    a = [ax.tensor(getattr(ours, k).numpy(), requires_grad=True) for k in params]
    t = [torch.tensor(getattr(ours, k).numpy(), requires_grad=True) for k in params]
    cls_a, cls_t = type(ours), type(ref)
    cls_a(*a).log_prob(x).sum().backward()
    cls_t(*t).log_prob(torch.tensor(x)).sum().backward()
    for g1, g2 in zip(a, t):
        np.testing.assert_allclose(g1.grad.numpy(), g2.grad.numpy(), rtol=1e-8, atol=1e-10)


def test_rsample_is_reparameterised_and_sampling_statistics():
    mu = ax.tensor(np.array([1.0, -2.0]), requires_grad=True)
    sig = ax.tensor(np.array([0.5, 2.0]), requires_grad=True)
    z = D.Normal(mu, sig).rsample((20000,), key=ax.random.key(0))
    assert z.shape == (20000, 2)
    z.mean(axis=0).sum().backward()
    np.testing.assert_allclose(mu.grad.numpy(), [1.0, 1.0])  # d mean(loc + scale*eps)/d loc = 1
    np.testing.assert_allclose(z.numpy().mean(0), [1.0, -2.0], atol=0.05)
    np.testing.assert_allclose(z.numpy().std(0), [0.5, 2.0], rtol=0.03)
    same = D.Normal(mu, sig).sample((5,), key=ax.random.key(0)).numpy()
    np.testing.assert_array_equal(same, z.numpy()[:5])  # functional keys are reproducible
    ax.manual_seed(1)
    for dist, mean, var in [(D.Uniform(-1.0, 3.0), 1.0, 16 / 12), (D.Exponential(2.0), 0.5, 0.25),
                            (D.Laplace(1.0, 0.5), 1.0, 0.5), (D.LogNormal(0.0, 0.5), np.exp(0.125),
                                                               (np.exp(0.25) - 1) * np.exp(0.25))]:
        s = dist.sample((40000,)).numpy()
        assert abs(s.mean() - mean) < 0.03 * max(1, abs(mean)) and abs(s.var() - var) < 0.06 * max(var, 0.5)
    c = D.Categorical(probs=np.array([0.2, 0.5, 0.3])).sample((30000,)).numpy()
    np.testing.assert_allclose(np.bincount(c, minlength=3) / 30000, [0.2, 0.5, 0.3], atol=0.01)
    b = D.Bernoulli(probs=0.3).sample((30000,)).numpy()
    assert abs(b.mean() - 0.3) < 0.01
    cov = np.array([[2.0, 0.6], [0.6, 1.0]])
    m = D.MultivariateNormal(np.array([1.0, -1.0]), covariance_matrix=cov).sample((40000,)).numpy()
    np.testing.assert_allclose(np.cov(m.T), cov, atol=0.05)


def test_monte_carlo_kl_agrees_with_analytic():
    p, q = D.Normal(0.3, 0.8), D.Normal(-0.5, 1.4)
    x = p.sample((200000,), key=ax.random.key(3))
    mc = float((p.log_prob(x) - q.log_prob(x)).mean().item())
    assert abs(mc - float(D.kl_divergence(p, q).item())) < 0.01


def test_validation_and_errors():
    with pytest.raises(ValueError):
        D.Normal(0.0, -1.0)
    with pytest.raises(ValueError):
        D.Bernoulli(probs=1.5)
    with pytest.raises(ValueError):
        D.Bernoulli()
    with pytest.raises(ValueError):
        D.Uniform(1.0, 0.0)
    with pytest.raises(ValueError, match="positive definite"):
        D.MultivariateNormal(np.zeros(2), covariance_matrix=np.array([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(NotImplementedError):
        D.kl_divergence(D.Normal(0.0, 1.0), D.Laplace(0.0, 1.0))
    with pytest.raises(NotImplementedError):
        D.Categorical(logits=np.zeros(3)).rsample()
    assert float(D.Uniform(0.0, 1.0).log_prob(2.0).item()) == float("-inf")


def test_vae_trains_with_reparameterisation():
    """Tiny VAE on 2-D data: the ELBO improves and the KL term behaves."""
    import axyvora.nn as nn

    ax.manual_seed(0)
    x = ax.tensor(R.standard_normal((256, 2)).astype(np.float32) @ np.array([[2.0, 0.0], [1.0, 0.3]], np.float32))
    enc, dec = nn.Linear(2, 4), nn.Linear(2, 2)
    opt = ax.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=2e-2)
    prior = D.Normal(np.zeros((256, 2), np.float32), np.ones((256, 2), np.float32))
    elbos = []
    for _ in range(200):
        h = enc(x)
        q = D.Normal(h[:, :2], ax.exp(0.5 * h[:, 2:]) + 1e-4)
        z = q.rsample()
        rec = D.Normal(dec(z), 0.5).log_prob(x).sum(axis=-1)
        elbo = (rec - D.kl_divergence(q, prior).sum(axis=-1)).mean()
        opt.zero_grad()
        (-elbo).backward()
        opt.step()
        elbos.append(float(elbo.item()))
    assert np.mean(elbos[-20:]) > np.mean(elbos[:20]) + 1.0


def test_policy_gradient_with_categorical():
    """REINFORCE on a 3-armed bandit converges to the best arm."""
    ax.manual_seed(0)
    logits = ax.tensor(np.zeros(3, np.float32), requires_grad=True)
    opt = ax.optim.Adam([logits], lr=0.1)
    rewards = np.array([0.1, 1.0, 0.3])
    for _ in range(150):
        dist = D.Categorical(logits=logits)
        a = dist.sample((32,))
        r = ax.tensor(rewards[a.numpy()].astype(np.float32))
        loss = -(dist.log_prob(a) * (r - r.mean())).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert int(np.argmax(logits.numpy())) == 1 and D.Categorical(logits=logits).probs.numpy()[1] > 0.8
