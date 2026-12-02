"""Recurrent layers: RNN, LSTM, GRU and their single-step cells.

Parameter names and gate orderings match PyTorch (``weight_ih_l0``,
``bias_hh_l1_reverse``; LSTM gates ``i, f, g, o``; GRU gates ``r, z, n``), so
PyTorch state dicts can be loaded directly.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from ... import dtypes as _dt
from ... import ops as _ops
from ..._tensor import Parameter, Tensor
from .. import functional as F
from .. import init
from .module import Module

__all__ = ["RNNCell", "LSTMCell", "GRUCell", "RNN", "LSTM", "GRU"]


def _param(*shape: int) -> Parameter:
    return Parameter(np.zeros(shape, dtype=_dt.get_default_dtype()))


def _lstm_step(x_proj: Tensor, h: Tensor, c: Tensor, w_hh: Tensor, b_hh: Optional[Tensor]):
    gates = x_proj + F.linear(h, w_hh, b_hh)
    i, f, g, o = _ops.chunk(gates, 4, axis=-1)
    c = _ops.sigmoid(f) * c + _ops.sigmoid(i) * _ops.tanh(g)
    h = _ops.sigmoid(o) * _ops.tanh(c)
    return h, c


def _gru_step(x_proj: Tensor, h: Tensor, w_hh: Tensor, b_hh: Optional[Tensor]):
    hp = F.linear(h, w_hh, b_hh)
    xr, xz, xn = _ops.chunk(x_proj, 3, axis=-1)
    hr, hz, hn = _ops.chunk(hp, 3, axis=-1)
    r = _ops.sigmoid(xr + hr)
    z = _ops.sigmoid(xz + hz)
    n = _ops.tanh(xn + r * hn)
    return (1.0 - z) * n + z * h


def _rnn_step(x_proj: Tensor, h: Tensor, w_hh: Tensor, b_hh: Optional[Tensor], nonlinearity: str):
    pre = x_proj + F.linear(h, w_hh, b_hh)
    return _ops.tanh(pre) if nonlinearity == "tanh" else _ops.relu(pre)


# --------------------------------------------------------------------------- #
# cells
# --------------------------------------------------------------------------- #
class _CellBase(Module):
    _gates = 1

    def __init__(self, input_size: int, hidden_size: int, bias: bool = True) -> None:
        super().__init__()
        self.input_size, self.hidden_size = input_size, hidden_size
        g = self._gates * hidden_size
        self.weight_ih = _param(g, input_size)
        self.weight_hh = _param(g, hidden_size)
        if bias:
            self.bias_ih = _param(g)
            self.bias_hh = _param(g)
        else:
            self.register_parameter("bias_ih", None)
            self.register_parameter("bias_hh", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.hidden_size)
        for p in self.parameters():
            init.uniform_(p, -bound, bound)

    def _zeros(self, x: Tensor) -> Tensor:
        shape = (x.shape[0], self.hidden_size) if x.ndim == 2 else (self.hidden_size,)
        return _ops.zeros(shape, dtype=x.dtype)

    def extra_repr(self) -> str:
        return f"{self.input_size}, {self.hidden_size}"


class RNNCell(_CellBase):
    def __init__(self, input_size: int, hidden_size: int, bias: bool = True, nonlinearity: str = "tanh") -> None:
        super().__init__(input_size, hidden_size, bias)
        if nonlinearity not in ("tanh", "relu"):
            raise ValueError("nonlinearity must be 'tanh' or 'relu'")
        self.nonlinearity = nonlinearity

    def forward(self, x: Tensor, h: Optional[Tensor] = None) -> Tensor:
        h = self._zeros(x) if h is None else h
        return _rnn_step(F.linear(x, self.weight_ih, self.bias_ih), h, self.weight_hh, self.bias_hh,
                         self.nonlinearity)


class LSTMCell(_CellBase):
    _gates = 4

    def forward(self, x: Tensor, state: Optional[tuple[Tensor, Tensor]] = None) -> tuple[Tensor, Tensor]:
        if state is None:
            state = (self._zeros(x), self._zeros(x))
        h, c = state
        return _lstm_step(F.linear(x, self.weight_ih, self.bias_ih), h, c, self.weight_hh, self.bias_hh)


class GRUCell(_CellBase):
    _gates = 3

    def forward(self, x: Tensor, h: Optional[Tensor] = None) -> Tensor:
        h = self._zeros(x) if h is None else h
        return _gru_step(F.linear(x, self.weight_ih, self.bias_ih), h, self.weight_hh, self.bias_hh)


# --------------------------------------------------------------------------- #
# multi-layer sequence modules
# --------------------------------------------------------------------------- #
class _RNNBase(Module):
    _mode = "RNN"
    _gates = 1

    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1, bias: bool = True,
                 batch_first: bool = False, dropout: float = 0.0, bidirectional: bool = False,
                 nonlinearity: str = "tanh") -> None:
        super().__init__()
        self.input_size, self.hidden_size, self.num_layers = input_size, hidden_size, num_layers
        self.bias, self.batch_first, self.dropout = bias, batch_first, float(dropout)
        self.bidirectional = bidirectional
        self.nonlinearity = nonlinearity
        dirs = 2 if bidirectional else 1
        g = self._gates * hidden_size
        for layer in range(num_layers):
            in_size = input_size if layer == 0 else hidden_size * dirs
            for d in range(dirs):
                sfx = f"_l{layer}" + ("_reverse" if d == 1 else "")
                setattr(self, "weight_ih" + sfx, _param(g, in_size))
                setattr(self, "weight_hh" + sfx, _param(g, hidden_size))
                if bias:
                    setattr(self, "bias_ih" + sfx, _param(g))
                    setattr(self, "bias_hh" + sfx, _param(g))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.hidden_size)
        for p in self.parameters():
            init.uniform_(p, -bound, bound)

    def _weights(self, layer: int, reverse: bool):
        sfx = f"_l{layer}" + ("_reverse" if reverse else "")
        get = self._parameters.get
        return get("weight_ih" + sfx), get("weight_hh" + sfx), get("bias_ih" + sfx), get("bias_hh" + sfx)

    def _run_direction(self, x: Tensor, h0: Tensor, c0: Optional[Tensor], layer: int, reverse: bool):
        w_ih, w_hh, b_ih, b_hh = self._weights(layer, reverse)
        xp = F.linear(x, w_ih, b_ih)  # all time steps in one GEMM: (T, B, G)
        steps = range(x.shape[0] - 1, -1, -1) if reverse else range(x.shape[0])
        h, c = h0, c0
        outs = []
        for t in steps:
            if self._mode == "LSTM":
                h, c = _lstm_step(xp[t], h, c, w_hh, b_hh)
            elif self._mode == "GRU":
                h = _gru_step(xp[t], h, w_hh, b_hh)
            else:
                h = _rnn_step(xp[t], h, w_hh, b_hh, self.nonlinearity)
            outs.append(h)
        if reverse:
            outs.reverse()
        return _ops.stack(outs, axis=0), h, c

    def forward(self, x: Tensor, hx: Any = None):
        x = _ops.as_tensor(x)
        unbatched = x.ndim == 2
        if unbatched:
            x = x.unsqueeze(1)
        elif self.batch_first:
            x = x.swapaxes(0, 1)  # -> (T, B, F)
        dirs = 2 if self.bidirectional else 1
        batch = x.shape[1]
        if hx is None:
            h0 = _ops.zeros((self.num_layers * dirs, batch, self.hidden_size), dtype=x.dtype)
            c0 = h0 if self._mode == "LSTM" else None
        elif self._mode == "LSTM":
            h0, c0 = hx
            if unbatched:
                h0, c0 = h0.unsqueeze(1), c0.unsqueeze(1)
        else:
            h0, c0 = hx, None
            if unbatched:
                h0 = h0.unsqueeze(1)
        hs, cs = [], []
        layer_in = x
        for layer in range(self.num_layers):
            outs = []
            for d in range(dirs):
                idx = layer * dirs + d
                out, h, c = self._run_direction(layer_in, h0[idx], c0[idx] if c0 is not None else None,
                                                layer, d == 1)
                outs.append(out)
                hs.append(h)
                if c is not None:
                    cs.append(c)
            layer_in = outs[0] if dirs == 1 else _ops.concatenate(outs, axis=-1)
            if self.dropout > 0 and self.training and layer < self.num_layers - 1:
                layer_in = F.dropout(layer_in, self.dropout, True)
        output = layer_in
        h_n = _ops.stack(hs, axis=0)
        c_n = _ops.stack(cs, axis=0) if cs else None
        if unbatched:
            output = output.squeeze(1)
            h_n = h_n.squeeze(1)
            c_n = c_n.squeeze(1) if c_n is not None else None
        elif self.batch_first:
            output = output.swapaxes(0, 1)
        if self._mode == "LSTM":
            return output, (h_n, c_n)
        return output, h_n

    def extra_repr(self) -> str:
        s = f"{self.input_size}, {self.hidden_size}"
        if self.num_layers != 1:
            s += f", num_layers={self.num_layers}"
        if self.batch_first:
            s += ", batch_first=True"
        if self.dropout:
            s += f", dropout={self.dropout}"
        if self.bidirectional:
            s += ", bidirectional=True"
        return s


class RNN(_RNNBase):
    """Elman RNN: ``h_t = tanh(W_ih x_t + b_ih + W_hh h_{t-1} + b_hh)``."""

    _mode = "RNN"


class LSTM(_RNNBase):
    """Long short-term memory. Returns ``output, (h_n, c_n)``."""

    _mode = "LSTM"
    _gates = 4

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.pop("nonlinearity", None)
        super().__init__(*args, **kwargs)


class GRU(_RNNBase):
    """Gated recurrent unit. Returns ``output, h_n``."""

    _mode = "GRU"
    _gates = 3

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.pop("nonlinearity", None)
        super().__init__(*args, **kwargs)
