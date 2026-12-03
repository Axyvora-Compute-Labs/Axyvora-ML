"""Lower an exported model to a chain of dense layers and elementwise activations.

Shared by :mod:`axyvora.firmware` (which writes the chain as C99) and :mod:`axyvora.hft`
(which runs it with preallocated NumPy buffers). A chain is what most edge and low-latency
models are: an MLP over a flat feature vector. Anything else is rejected with an
explanation instead of being compiled wrongly.

Supported graph ops: ``Linear`` (with or without bias), ``Relu``, ``LeakyRelu``, ``Tanh``,
``Sigmoid``, ``Silu``, ``Gelu`` (exact and tanh), ``Softmax`` over the last axis, and
``Flatten`` / ``Reshape`` that only flatten the per-sample dimensions.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple, Optional

import numpy as np

ACTIVATIONS = ("relu", "leaky_relu", "tanh", "sigmoid", "silu", "gelu", "gelu_tanh", "softmax")
_OPS = {"Relu": "relu", "LeakyRelu": "leaky_relu", "Tanh": "tanh", "Sigmoid": "sigmoid", "Silu": "silu",
        "Softmax": "softmax"}


class ChainError(ValueError):
    """The model is not a chain of dense layers and activations."""


class Layer(NamedTuple):
    """``kind`` is ``"dense"`` (``weight`` is ``(out, in)``) or one of :data:`ACTIVATIONS`."""

    kind: str
    weight: Optional[np.ndarray] = None
    bias: Optional[np.ndarray] = None
    alpha: float = 0.0  # negative slope of leaky_relu


class Chain(NamedTuple):
    layers: tuple
    input_size: int
    output_size: int
    input_shape: tuple  # per-sample shape of the model's input, e.g. (2, 2) for a model that flattens first

    @property
    def dense(self) -> list:
        return [lay for lay in self.layers if lay.kind == "dense"]

    @property
    def max_width(self) -> int:
        widths = [self.input_size] + [lay.weight.shape[0] for lay in self.dense]
        return max(widths)

    @property
    def num_weights(self) -> int:
        return sum(lay.weight.size + (0 if lay.bias is None else lay.bias.size) for lay in self.dense)


def _program(model: Any, example_inputs: Any = None):
    from . import deploy

    if isinstance(model, deploy.ExportedProgram):
        return model
    if isinstance(model, (str, bytes)) or hasattr(model, "__fspath__"):
        if isinstance(model, bytes):
            return deploy.ExportedProgram.from_bytes(model)
        with open(model, "rb") as f:
            return deploy.ExportedProgram.from_bytes(f.read())
    if example_inputs is None:
        raise ChainError("pass example_inputs (one batch of inputs) to export a model, or pass an .axm file / "
                         "an ExportedProgram")
    if hasattr(model, "eval"):
        model.eval()
    return deploy.export(model, example_inputs)


def lower(model: Any, example_inputs: Any = None) -> Chain:
    """The :class:`Chain` of ``model``: an ``.axm`` path or bytes, an ``ExportedProgram``, or a model
    plus ``example_inputs`` (exported first)."""
    prog = _program(model, example_inputs)
    g = prog.graph
    if len(g.inputs) != 1 or len(g.outputs) != 1:
        raise ChainError(f"a chain has one input and one output; this graph has {len(g.inputs)} and {len(g.outputs)}")
    shape = tuple(prog.inputs[0].shape)
    if len(shape) < 2:
        raise ChainError(f"the input must be (batch, features...); got shape {shape}")
    sample_shape = tuple(shape[1:])
    if not all(isinstance(d, int) for d in sample_shape):
        raise ChainError(f"only the batch dimension may be dynamic; input shape is {shape}")
    consts = g.constants
    current = g.inputs[0]
    width = int(np.prod(sample_shape))
    layers = []
    for node in g.nodes:
        if not node.inputs or node.inputs[0] != current:
            raise ChainError(f"{node.op} does not consume the previous layer's output: only straight chains "
                             "(no residual connections or branches) can be lowered")
        extra = node.inputs[1:]
        if any(v not in consts for v in extra):
            raise ChainError(f"{node.op} takes a second runtime input: only weights may be extra inputs")
        if node.op == "Linear":
            w = np.asarray(consts[extra[0]], dtype=np.float32)
            b = np.asarray(consts[extra[1]], dtype=np.float32).reshape(-1) if len(extra) > 1 else None
            if w.ndim != 2 or w.shape[1] != width:
                raise ChainError(f"Linear weight {w.shape} does not fit an input of width {width}")
            layers.append(Layer("dense", np.ascontiguousarray(w), b))
            width = w.shape[0]
        elif node.op in ("Flatten", "Reshape"):
            if extra:
                raise ChainError(f"{node.op} with a runtime shape is not supported")
            if node.op == "Flatten" and node.attrs.get("start_dim", 1) not in (1, -len(shape) + 1):
                raise ChainError("Flatten must keep the batch dimension (start_dim=1)")
            if node.op == "Reshape":
                target = node.attrs.get("shape")
                if target is None or len(tuple(target)) != 2:
                    raise ChainError(f"Reshape to {target} is not a flatten of the per-sample dimensions")
        elif node.op == "Gelu":
            layers.append(Layer("gelu_tanh" if node.attrs.get("approximate") == "tanh" else "gelu"))
        elif node.op in _OPS:
            if node.op == "Softmax" and node.attrs.get("axis", -1) not in (-1, 1):
                raise ChainError("Softmax must run over the last axis")
            layers.append(Layer(_OPS[node.op], alpha=float(node.attrs.get("negative_slope", 0.0))))
        elif node.op == "Identity":
            pass
        else:
            raise ChainError(f"op {node.op!r} is not supported; supported: Linear, {', '.join(sorted(_OPS))}, Gelu, "
                             "Flatten")
        current = node.output
    if current != g.outputs[0]:
        raise ChainError("the graph's output is not the last layer of the chain")
    if not any(lay.kind == "dense" for lay in layers):
        raise ChainError("the model has no Linear layer")
    return Chain(tuple(layers), int(np.prod(sample_shape)), width, sample_shape)


def quantize_rows(w: np.ndarray) -> tuple:
    """Symmetric per-output-row int8: ``w ~= q * scale[:, None]``."""
    amax = np.abs(w).max(axis=1)
    scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale


def dequantized(chain: Chain) -> Chain:
    """The chain with every dense weight replaced by its int8 round trip (what int8 firmware computes)."""
    layers = []
    for lay in chain.layers:
        if lay.kind == "dense":
            q, s = quantize_rows(lay.weight)
            lay = lay._replace(weight=(q.astype(np.float32) * s[:, None]))
        layers.append(lay)
    return chain._replace(layers=tuple(layers))


_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def apply_activation(kind: str, x: np.ndarray, alpha: float = 0.0) -> np.ndarray:
    """Activation over the last axis of ``x`` (a new array; the reference the C code is checked against)."""
    if kind == "relu":
        return np.maximum(x, 0)
    if kind == "leaky_relu":
        return np.where(x >= 0, x, alpha * x)
    if kind == "tanh":
        return np.tanh(x)
    if kind == "sigmoid":
        return 1.0 / (1.0 + np.exp(-x))
    if kind == "silu":
        return x / (1.0 + np.exp(-x))
    if kind == "gelu":
        from .ops.elementwise import erf_array

        return 0.5 * x * (1.0 + erf_array(x / math.sqrt(2.0)))
    if kind == "gelu_tanh":
        return 0.5 * x * (1.0 + np.tanh(_SQRT_2_OVER_PI * (x + 0.044715 * x ** 3)))
    if kind == "softmax":
        e = np.exp(x - x.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)
    raise ChainError(f"unknown activation {kind!r}")


def run(chain: Chain, x: Any) -> np.ndarray:
    """Reference forward pass in float64: ``x`` is ``(batch, *input_shape)`` or ``(batch, input_size)``."""
    h = np.asarray(x, dtype=np.float64).reshape(-1, chain.input_size)
    for lay in chain.layers:
        if lay.kind == "dense":
            h = h @ lay.weight.astype(np.float64).T
            if lay.bias is not None:
                h = h + lay.bias
        else:
            h = apply_activation(lay.kind, h, lay.alpha)
    return h
