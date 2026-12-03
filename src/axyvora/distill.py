"""Knowledge distillation: train a small *student* to imitate a large *teacher*.

::

    from axyvora import distill

    kd = distill.Distiller(student, teacher, temperature=4.0, alpha=0.3,
                           features=[("2", "4", None)])        # optional (student layer, teacher layer, projector)
    trainer = distill.DistillationTrainer(kd, ax.optim.AdamW(kd.parameters(), lr=1e-3))
    trainer.fit((x, y), epochs=20)

    loss = distill.kd_loss(student_logits, teacher_logits, temperature=4.0)   # the functional form

* **Logit distillation** (Hinton et al. 2015): ``T^2 * KL(softmax(t/T) || softmax(s/T))`` — the
  ``T^2`` factor keeps gradient magnitudes comparable across temperatures. The total loss is
  ``alpha * hard_loss(student, labels) + (1 - alpha) * kd_loss``; with ``alpha=0`` no labels are
  needed (distillation on unlabelled data).
* **Feature distillation** (FitNets, Romero et al. 2015): mean-squared error between
  intermediate activations, captured with forward hooks by module name; a projector (e.g. a
  ``Linear``) maps student features to the teacher's width when they differ.

The teacher runs in eval mode without gradients; only the student (and projectors) train.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

from ._state import no_grad
from ._tensor import Tensor
from .nn import functional as F
from .nn.modules.module import Module, ModuleList
from .train import Trainer

__all__ = ["kd_loss", "feature_loss", "Distiller", "DistillationTrainer"]


def kd_loss(student_logits: Tensor, teacher_logits: Tensor, temperature: float = 4.0) -> Tensor:
    """``T^2 * KL(teacher || student)`` on temperature-softened distributions (mean over the batch)."""
    t = float(temperature)
    if t <= 0:
        raise ValueError("temperature must be > 0")
    log_s = F.log_softmax(student_logits / t, axis=-1)
    log_t = F.log_softmax(teacher_logits.detach() / t, axis=-1)
    kl = (log_t.exp() * (log_t - log_s)).sum(axis=-1)
    return kl.mean() * (t * t)


def feature_loss(student_feat: Tensor, teacher_feat: Tensor, projector: Optional[Callable] = None) -> Tensor:
    s = projector(student_feat) if projector is not None else student_feat
    if s.shape != teacher_feat.shape:
        raise ValueError(f"feature shapes differ: student {tuple(s.shape)} vs teacher {tuple(teacher_feat.shape)}; "
                         "pass a projector")
    return ((s - teacher_feat.detach()) ** 2).mean()


def _module(model: Module, name: str) -> Module:
    m = model
    for part in name.split("."):
        m = m._modules[part] if part in m._modules else getattr(m, part)
    return m


class Distiller(Module):
    """Wraps ``student`` + frozen ``teacher``; ``forward`` returns the student's output.

    Args:
        temperature, alpha: see the module docstring.
        hard_loss: loss against labels (default cross-entropy).
        features: ``[(student_module, teacher_module, projector_or_None), ...]`` by dotted name.
        feature_weight: weight of the summed feature losses.
    """

    def __init__(self, student: Module, teacher: Module, temperature: float = 4.0, alpha: float = 0.5,
                 hard_loss: Optional[Callable] = None, features: Sequence[tuple] = (),
                 feature_weight: float = 1.0) -> None:
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.student = student
        self.__dict__["teacher"] = teacher.eval()  # not a submodule: not trained, not saved with the student
        for p in teacher.parameters():
            p.requires_grad_(False)
        self.temperature, self.alpha, self.feature_weight = float(temperature), float(alpha), float(feature_weight)
        self.hard_loss = hard_loss or F.cross_entropy
        self.feature_pairs = [(s, t) for s, t, _ in features]
        self.projectors = ModuleList([p for _, _, p in features if p is not None])
        self._proj_of = {}
        k = 0
        for s, t, p in features:
            self._proj_of[(s, t)] = k if p is not None else None
            k += p is not None
        self._acts: dict = {}
        self._hooks = []
        for s, t in self.feature_pairs:
            self._hooks.append(_module(student, s).register_forward_hook(self._save(("s", s))))
            self._hooks.append(_module(teacher, t).register_forward_hook(self._save(("t", t))))
        self.last: dict = {}

    def _save(self, key: tuple) -> Callable:
        def hook(module: Any, inputs: Any, output: Any) -> None:
            self._acts[key] = output

        return hook

    def forward(self, *inputs: Any) -> Any:
        return self.student(*inputs)

    def loss(self, inputs: Sequence[Any], target: Any = None) -> tuple[Tensor, Any]:
        """Combined loss for one batch; also returns the student's predictions."""
        self._acts.clear()
        s_out = self.student(*inputs)
        with no_grad():
            t_out = self.teacher(*inputs)
        soft = kd_loss(s_out, t_out, self.temperature)
        total = soft * (1.0 - self.alpha)
        parts = {"kd": float(soft.item())}
        if self.alpha > 0:
            if target is None:
                raise ValueError("alpha > 0 needs labels; use alpha=0 for unlabelled distillation")
            hard = self.hard_loss(s_out, target)
            total = total + hard * self.alpha
            parts["hard"] = float(hard.item())
        for s, t in self.feature_pairs:
            k = self._proj_of[(s, t)]
            fl = feature_loss(self._acts[("s", s)], self._acts[("t", t)], self.projectors[k] if k is not None else None)
            total = total + fl * self.feature_weight
            parts[f"feat:{s}"] = float(fl.item())
        self.last = parts
        return total, s_out

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []


class DistillationTrainer(Trainer):
    """A :class:`~axyvora.train.Trainer` whose loss is :meth:`Distiller.loss` (metrics use the student)."""

    def __init__(self, distiller: Distiller, optimizer: Any, **kwargs: Any) -> None:
        super().__init__(distiller, optimizer, loss_fn=lambda p, t: p, **kwargs)
        self.distiller = distiller

    def compute_loss(self, batch: Any) -> tuple[Tensor, Any, Any]:
        inputs, target = self.split_batch(batch)
        if not self.distiller.training or not self.model.training:  # evaluation: plain hard loss of the student
            pred = self.distiller.student(*inputs)
            loss = self.distiller.hard_loss(pred, target) if target is not None else pred.sum() * 0
            return loss, pred, target
        loss, pred = self.distiller.loss(inputs, target)
        return loss, pred, target
