"""Explainability and adversarial robustness (``ax.explain``).

Attribution methods (which input features drive a model's output):

* :func:`saliency` — ``|d score / d x|`` (Simonyan et al., 2014);
* :func:`input_x_gradient` — ``x * d score / d x``;
* :func:`integrated_gradients` — path integral of gradients from a baseline
  (Sundararajan et al., 2017); returns the *completeness* gap
  ``sum(attr) - (f(x) - f(baseline))`` so the approximation error is visible;
* :func:`smoothgrad` — gradients averaged over noisy copies of the input.

Adversarial attacks and evaluation:

* :func:`fgsm` — fast gradient sign method (Goodfellow et al., 2015);
* :func:`pgd` — projected gradient descent in an L-inf or L2 ball (Madry et al., 2018);
* :func:`robustness_curve` — accuracy under attack for several budgets.

``model`` is any callable mapping a batch of inputs to a batch of scores
(logits); ``target`` selects the class whose score is explained (default: the
predicted class). Everything runs in batches with Axyvora's autograd.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

from . import ops as _ops
from ._state import enable_grad, no_grad
from ._tensor import Tensor, _make
from .autograd import grad as _grad
from .nn import functional as F

__all__ = ["saliency", "input_x_gradient", "integrated_gradients", "smoothgrad", "fgsm", "pgd",
           "robustness_curve", "attribution_heatmap"]

Model = Callable[[Tensor], Tensor]


def _as(x: Any) -> Tensor:
    t = x.detach() if isinstance(x, Tensor) else _make(np.asarray(x))
    return t.astype(np.float32) if t.dtype.kind != "f" else t


def _targets(model: Model, x: Tensor, target: Any) -> np.ndarray:
    if target is None:
        with no_grad():
            return model(x).numpy().argmax(axis=-1)
    t = np.asarray(target.numpy() if isinstance(target, Tensor) else target, dtype=np.int64)
    return np.broadcast_to(t, (x.shape[0],)).copy()


def _score_grad(model: Model, x: Tensor, target: np.ndarray) -> tuple[Tensor, Tensor]:
    """(scores of the target classes, d sum(scores) / d x)."""
    with enable_grad():
        xi = x.detach()
        xi.requires_grad_(True)
        out = model(xi)
        if out.ndim != 2:
            raise ValueError(f"model must return (batch, classes) scores, got shape {out.shape}")
        sel = _ops.take_along_axis(out, _make(target[:, None]), axis=1)[:, 0]
        (g,) = _grad(sel.sum(), [xi])
    return sel.detach(), g


def saliency(model: Model, x: Any, target: Any = None, abs: bool = True,  # noqa: A002
             reduce_channels: bool = False) -> Tensor:
    """Gradient of the target score w.r.t. the input (absolute value by default).

    ``reduce_channels`` takes the max over axis 1 (e.g. RGB) to give one map per image."""
    x = _as(x)
    _, g = _score_grad(model, x, _targets(model, x, target))
    out = g.abs() if abs else g
    return out.max(axis=1) if reduce_channels else out


def input_x_gradient(model: Model, x: Any, target: Any = None) -> Tensor:
    x = _as(x)
    _, g = _score_grad(model, x, _targets(model, x, target))
    return x * g


def integrated_gradients(model: Model, x: Any, target: Any = None, baseline: Any = None, steps: int = 50,
                         batch_size: int = 512, return_delta: bool = True) -> Union[Tensor, tuple[Tensor, Tensor]]:
    """Integrated gradients with the trapezoidal rule over ``steps`` intervals.

    Returns the attributions (same shape as ``x``) and, with ``return_delta``, the
    per-example completeness gap ``sum(attr) - (f(x) - f(baseline))``, which goes
    to zero as ``steps`` grows (for models differentiable along the path).
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    x = _as(x)
    base = _make(np.zeros(x.shape, x.dtype)) if baseline is None else _as(baseline)
    if base.shape != x.shape:
        base = _ops.broadcast_to(base, x.shape)
    tgt = _targets(model, x, target)
    alphas = np.linspace(0.0, 1.0, steps + 1, dtype=x.dtype)
    weights = np.full(steps + 1, 1.0 / steps, dtype=x.dtype)
    weights[[0, -1]] *= 0.5
    n = x.shape[0]
    diff = (x - base).numpy()
    total = np.zeros(x.shape, dtype=x.dtype)
    per_chunk = max(1, batch_size // max(n, 1))
    for s in range(0, steps + 1, per_chunk):
        a = alphas[s:s + per_chunk]
        pts = base.numpy()[None] + a.reshape((-1,) + (1,) * x.ndim) * diff[None]
        flat = _make(pts.reshape((-1,) + x.shape[1:]))
        _, g = _score_grad(model, flat, np.tile(tgt, len(a)))
        g = g.numpy().reshape((len(a),) + x.shape)
        total += np.tensordot(weights[s:s + per_chunk], g, axes=1)
    attr = _make(total * diff)
    if not return_delta:
        return attr
    with no_grad():
        idx = _make(tgt[:, None])
        fx = _ops.take_along_axis(model(x), idx, axis=1)[:, 0].numpy()
        fb = _ops.take_along_axis(model(base), idx, axis=1)[:, 0].numpy()
    delta = attr.numpy().reshape(n, -1).sum(axis=1) - (fx - fb)
    return attr, _make(delta)


def smoothgrad(model: Model, x: Any, target: Any = None, samples: int = 25, noise: float = 0.15,
               seed: Optional[int] = None) -> Tensor:
    """Average gradient over ``samples`` copies of ``x`` with Gaussian noise of std ``noise * (max - min)``."""
    x = _as(x)
    tgt = _targets(model, x, target)
    rng = np.random.default_rng(seed)
    xa = x.numpy()
    span = float(xa.max() - xa.min()) or 1.0
    acc = np.zeros(xa.shape, dtype=xa.dtype)
    for _ in range(samples):
        noisy = _make((xa + rng.normal(0.0, noise * span, xa.shape)).astype(xa.dtype))
        acc += _score_grad(model, noisy, tgt)[1].numpy()
    return _make(acc / samples)


# --------------------------------------------------------------------------- #
# adversarial attacks
# --------------------------------------------------------------------------- #
def _loss_grad(model: Model, x: Tensor, y: Tensor, loss_fn: Callable) -> Tensor:
    with enable_grad():
        xi = x.detach()
        xi.requires_grad_(True)
        (g,) = _grad(loss_fn(model(xi), y), [xi])
    return g


def _clip(x: np.ndarray, clip: Optional[tuple]) -> np.ndarray:
    return np.clip(x, clip[0], clip[1]) if clip is not None else x


def fgsm(model: Model, x: Any, y: Any, eps: float, loss_fn: Callable = F.cross_entropy,
         clip: Optional[tuple[float, float]] = (0.0, 1.0), targeted: bool = False) -> Tensor:
    """``x + eps * sign(grad_x loss)`` (``-`` for targeted attacks towards label ``y``), clipped to ``clip``."""
    if eps < 0:
        raise ValueError("eps must be >= 0")
    x, y = _as(x), _make(np.asarray(y.numpy() if isinstance(y, Tensor) else y))
    g = _loss_grad(model, x, y, loss_fn).numpy()
    step = -eps if targeted else eps
    return _make(_clip(x.numpy() + step * np.sign(g), clip).astype(x.dtype))


def _project_l2(delta: np.ndarray, eps: float) -> np.ndarray:
    norms = np.sqrt((delta.reshape(len(delta), -1) ** 2).sum(axis=1))
    factor = np.minimum(1.0, eps / np.maximum(norms, 1e-12))
    return delta * factor.reshape((-1,) + (1,) * (delta.ndim - 1))


def pgd(model: Model, x: Any, y: Any, eps: float, alpha: Optional[float] = None, steps: int = 10,
        norm: str = "linf", random_start: bool = True, loss_fn: Callable = F.cross_entropy,
        clip: Optional[tuple[float, float]] = (0.0, 1.0), seed: Optional[int] = None,
        targeted: bool = False) -> Tensor:
    """Projected gradient descent attack within an ``eps`` ball (``norm="linf"`` or ``"l2"``)."""
    if norm not in ("linf", "l2"):
        raise ValueError("norm must be 'linf' or 'l2'")
    x, y = _as(x), _make(np.asarray(y.numpy() if isinstance(y, Tensor) else y))
    alpha = alpha if alpha is not None else 2.5 * eps / max(steps, 1)
    x0 = x.numpy()
    rng = np.random.default_rng(seed)
    delta = np.zeros_like(x0)
    if random_start and eps > 0:
        if norm == "linf":
            delta = rng.uniform(-eps, eps, x0.shape).astype(x0.dtype)
        else:
            d = rng.standard_normal(x0.shape)
            delta = _project_l2(d / np.sqrt((d.reshape(len(d), -1) ** 2).sum(1)).reshape((-1,) + (1,) * (d.ndim - 1))
                                * eps * rng.random((len(d),) + (1,) * (d.ndim - 1)), eps).astype(x0.dtype)
    sign = -1.0 if targeted else 1.0
    for _ in range(steps):
        adv = _clip(x0 + delta, clip)
        g = _loss_grad(model, _make(adv.astype(x0.dtype)), y, loss_fn).numpy()
        if norm == "linf":
            delta = np.clip(delta + sign * alpha * np.sign(g), -eps, eps)
        else:
            gn = np.sqrt((g.reshape(len(g), -1) ** 2).sum(1)).reshape((-1,) + (1,) * (g.ndim - 1))
            delta = _project_l2(delta + sign * alpha * g / np.maximum(gn, 1e-12), eps)
        delta = _clip(x0 + delta, clip) - x0
    return _make(_clip(x0 + delta, clip).astype(x0.dtype))


def robustness_curve(model: Model, x: Any, y: Any, eps_values: Sequence[float], attack: str = "pgd",
                     batch_size: int = 256, **attack_kw: Any) -> dict[float, float]:
    """Accuracy on ``(x, y)`` under ``attack`` (``"fgsm"`` or ``"pgd"``) for every budget in ``eps_values``."""
    if attack not in ("fgsm", "pgd"):
        raise ValueError("attack must be 'fgsm' or 'pgd'")
    x = _as(x)
    ys = np.asarray(y.numpy() if isinstance(y, Tensor) else y)
    out = {}
    for eps in eps_values:
        correct = 0
        for i in range(0, x.shape[0], batch_size):
            xb, yb = x[i:i + batch_size], ys[i:i + batch_size]
            adv = xb if eps == 0 else (fgsm(model, xb, yb, eps, **attack_kw) if attack == "fgsm"
                                       else pgd(model, xb, yb, eps, **attack_kw))
            with no_grad():
                correct += int((model(adv).numpy().argmax(-1) == yb).sum())
        out[float(eps)] = correct / x.shape[0]
    return out


def attribution_heatmap(attr: Any, image: Any = None, alpha: float = 0.6) -> np.ndarray:
    """RGB ``uint8`` heatmap ``(H, W, 3)`` of a 2-D attribution (optionally blended over a grey/RGB image).

    Positive attributions are red, negative blue (symmetric scale), so the result can be
    saved with :func:`axyvora.tracking.tensorboard.encode_png` or a TensorBoard ``add_image``.
    """
    a = np.asarray(attr.numpy() if isinstance(attr, Tensor) else attr, dtype=np.float64)
    if a.ndim == 3:
        a = a.sum(axis=0)
    if a.ndim != 2:
        raise ValueError("attribution must be (H, W) or (C, H, W)")
    m = np.abs(a).max() or 1.0
    v = a / m
    rgb = np.stack([np.clip(v, 0, 1), np.zeros_like(v), np.clip(-v, 0, 1)], axis=-1)
    if image is not None:
        img = np.asarray(image.numpy() if isinstance(image, Tensor) else image, dtype=np.float64)
        if img.ndim == 3 and img.shape[0] in (1, 3):
            img = np.transpose(img, (1, 2, 0))
        if img.ndim == 2:
            img = img[..., None]
        img = np.repeat(img, 3, axis=-1) if img.shape[-1] == 1 else img
        rng = img.max() - img.min()
        img = (img - img.min()) / rng if rng > 0 else img * 0
        rgb = (1 - alpha) * img + alpha * rgb
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
