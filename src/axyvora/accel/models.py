"""Benchmark models, each with a PyTorch twin that has the same weights.

=================  =========================================================================
``mlp``            256 -> 512 -> 512 -> 10 with GELU (tabular / embedding heads)
``cnn``            a small ResNet: 3x3 stem, four basic blocks (32 and 64 channels), BatchNorm in
                   eval mode with non-trivial running statistics, global pooling, 10 classes;
                   32x32 RGB inputs (aliases ``resnet``, ``resnet-mini``)
``transformer``    a small BERT-style encoder: token + learned position embeddings, two
                   post-norm encoder layers (d=128, 4 heads, FFN 512, GELU), mean pooling,
                   2 classes; 64-token inputs (aliases ``bert``, ``bert-mini``)
=================  =========================================================================

These are deliberately small (they must run in seconds on a laptop CPU). Full-size models
(ResNet-50, BERT-base) are not bundled; benchmark your own with ``--model package.module:factory``
where ``factory()`` returns a :class:`ModelSpec` or a ``(model, make_inputs)`` pair, ``model`` being
an Axyvora, PyTorch or Keras model and ``make_inputs(batch, seed)`` a tuple of NumPy arrays.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

from .base import framework_of, to_numpy

__all__ = ["ModelSpec", "MODELS", "ALIASES", "get_model", "list_models", "torch_twin"]


@dataclass
class ModelSpec:
    """A benchmark model: how to build it, its inputs, and (optionally) its PyTorch twin."""

    name: str
    description: str
    build: Callable[[], Any]
    make_inputs: Callable[[int, int], tuple]
    torch_twin: Optional[Callable[[Any], Any]] = None


def torch_twin(make_torch: Callable[[], Any]) -> Callable[[Any], Any]:
    """A twin factory: builds the torch model and copies the Axyvora model's state dict into it."""

    def twin(ax_model: Any) -> Any:
        import torch

        state = {k: torch.from_numpy(np.array(to_numpy(v))) for k, v in ax_model.state_dict().items()}
        floating = [t.dtype for t in state.values() if t.is_floating_point()]
        tm = make_torch()
        if floating:  # match the source precision whatever torch's default dtype is
            tm = tm.to(dtype=floating[0])
        tm.load_state_dict(state, strict=True)
        return tm.eval()

    return twin


def _randomize(model: Any, seed: int, keys: tuple = ("running_mean", "running_var", "pos")) -> Any:
    """Give buffers that start at 0/1 (BatchNorm statistics, position tables) realistic values."""
    rng = np.random.default_rng(seed)
    sd = {k: np.array(to_numpy(v)) for k, v in model.state_dict().items()}
    for k, v in sd.items():
        if k.endswith("running_mean"):
            sd[k] = rng.normal(0.0, 0.2, v.shape).astype(v.dtype)
        elif k.endswith("running_var"):
            sd[k] = rng.uniform(0.5, 1.5, v.shape).astype(v.dtype)
        elif k.split(".")[-1] == "pos":
            sd[k] = rng.normal(0.0, 0.02, v.shape).astype(v.dtype)
    model.load_state_dict(sd)
    return model


# --------------------------------------------------------------------------- #
# definitions written once against an `nn` namespace (axyvora.nn or torch.nn)
# --------------------------------------------------------------------------- #
def _mlp(nnm: Any) -> Any:
    return nnm.Sequential(nnm.Linear(256, 512), nnm.GELU(), nnm.Linear(512, 512), nnm.GELU(), nnm.Linear(512, 10))


def _resnet_classes(nnm: Any) -> Any:
    class Block(nnm.Module):
        def __init__(self, cin: int, cout: int, stride: int) -> None:
            super().__init__()
            self.conv1 = nnm.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
            self.bn1 = nnm.BatchNorm2d(cout)
            self.conv2 = nnm.Conv2d(cout, cout, 3, padding=1, bias=False)
            self.bn2 = nnm.BatchNorm2d(cout)
            self.relu = nnm.ReLU()
            if stride != 1 or cin != cout:
                self.down = nnm.Sequential(nnm.Conv2d(cin, cout, 1, stride=stride, bias=False), nnm.BatchNorm2d(cout))
            else:
                self.down = nnm.Identity()

        def forward(self, x: Any) -> Any:
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            return self.relu(out + self.down(x))

    class ResNetMini(nnm.Module):
        def __init__(self, classes: int = 10) -> None:
            super().__init__()
            self.stem = nnm.Sequential(nnm.Conv2d(3, 32, 3, padding=1, bias=False), nnm.BatchNorm2d(32), nnm.ReLU())
            self.layer1 = nnm.Sequential(Block(32, 32, 1), Block(32, 32, 1))
            self.layer2 = nnm.Sequential(Block(32, 64, 2), Block(64, 64, 1))
            self.pool = nnm.AdaptiveAvgPool2d(1)
            self.flatten = nnm.Flatten()
            self.fc = nnm.Linear(64, classes)

        def forward(self, x: Any) -> Any:
            return self.fc(self.flatten(self.pool(self.layer2(self.layer1(self.stem(x))))))

    return ResNetMini


def _encoder_class(nnm: Any, param: Callable[[tuple], Any]) -> Any:
    class EncoderMini(nnm.Module):
        def __init__(self, vocab: int = 1000, d: int = 128, heads: int = 4, ff: int = 512, layers: int = 2,
                     seq: int = 64, classes: int = 2) -> None:
            super().__init__()
            self.tok = nnm.Embedding(vocab, d)
            self.pos = param((1, seq, d))
            layer = nnm.TransformerEncoderLayer(d, heads, ff, dropout=0.0, activation="gelu", batch_first=True)
            self.encoder = nnm.TransformerEncoder(layer, layers)
            self.head = nnm.Linear(d, classes)

        def forward(self, ids: Any) -> Any:
            h = self.tok(ids) + self.pos[:, :ids.shape[1]]
            return self.head(self.encoder(h).mean(1))

    return EncoderMini


# --------------------------------------------------------------------------- #
# the registry
# --------------------------------------------------------------------------- #
def _ax_nn() -> Any:
    import axyvora.nn as nnm

    return nnm


def _torch_nn() -> Any:
    import torch

    return torch.nn


def _seeded(build: Callable[[], Any], seed: int = 0) -> Callable[[], Any]:
    def make() -> Any:
        from ..random import manual_seed

        manual_seed(seed)
        return _randomize(build(), seed).eval()

    return make


def _ax_param(shape: tuple) -> Any:
    from .._tensor import Parameter

    return Parameter(np.zeros(shape, np.float32))


def _torch_param(shape: tuple) -> Any:
    import torch

    return torch.nn.Parameter(torch.zeros(shape))


def _floats(*shape: int) -> Callable[[int, int], tuple]:
    def make(batch: int, seed: int) -> tuple:
        return (np.random.default_rng(seed).standard_normal((batch,) + shape).astype(np.float32),)

    return make


def _tokens(batch: int, seed: int) -> tuple:
    return (np.random.default_rng(seed).integers(0, 1000, (batch, 64)).astype(np.int64),)


MODELS: dict = {
    "mlp": ModelSpec("mlp", "MLP 256-512-512-10, GELU", _seeded(lambda: _mlp(_ax_nn())), _floats(256),
                     torch_twin(lambda: _mlp(_torch_nn()))),
    "cnn": ModelSpec("cnn", "small ResNet (4 basic blocks, 32/64 channels), 3x32x32 inputs",
                     _seeded(lambda: _resnet_classes(_ax_nn())()), _floats(3, 32, 32),
                     torch_twin(lambda: _resnet_classes(_torch_nn())())),
    "transformer": ModelSpec("transformer", "BERT-style encoder: 2 layers, d=128, 4 heads, 64 tokens",
                             _seeded(lambda: _encoder_class(_ax_nn(), _ax_param)()), _tokens,
                             torch_twin(lambda: _encoder_class(_torch_nn(), _torch_param)())),
}

ALIASES = {"resnet": "cnn", "resnet-mini": "cnn", "bert": "transformer", "bert-mini": "transformer"}


def list_models() -> list:
    return sorted(MODELS)


def get_model(name: str) -> ModelSpec:
    """A built-in model (see the module docstring) or ``package.module:factory``."""
    key = ALIASES.get(name, name)
    if key in MODELS:
        return MODELS[key]
    if ":" not in name:
        raise KeyError(f"unknown model {name!r}: built in are {list_models()} (aliases {sorted(ALIASES)}); "
                       "benchmark your own with 'package.module:factory'")
    module, attr = name.split(":", 1)
    factory = getattr(importlib.import_module(module), attr)
    made = factory()
    if isinstance(made, ModelSpec):
        return made
    if isinstance(made, tuple) and len(made) == 2 and callable(made[1]):
        model, make_inputs = made
        return ModelSpec(name, f"{framework_of(model)} model from {name}", lambda m=model: m, make_inputs)
    raise TypeError(f"{name} must return a ModelSpec or a (model, make_inputs) tuple, got {type(made).__name__}")
