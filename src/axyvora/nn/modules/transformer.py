"""Attention and Transformer building blocks.

Parameter names follow PyTorch (``in_proj_weight``, ``out_proj``, ``linear1``,
``norm1`` ...), as do the mask conventions of :class:`MultiheadAttention`:
boolean ``attn_mask`` / ``key_padding_mask`` entries that are ``True`` are
**not** attended to; float masks are added to the attention scores.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Optional, Union

import numpy as np

from ... import dtypes as _dt
from ... import ops as _ops
from ..._tensor import Parameter, Tensor
from .. import functional as F
from .. import init
from .layers import Dropout, LayerNorm, Linear
from .module import Module, ModuleList

__all__ = [
    "MultiheadAttention", "TransformerEncoderLayer", "TransformerEncoder", "TransformerDecoderLayer",
    "TransformerDecoder", "Transformer", "PositionalEncoding", "MLP",
]


def _neg(dtype: Any) -> float:
    return float(np.finfo(dtype).min) if np.dtype(dtype).kind == "f" else -1e9


def _merge_masks(scores: Tensor, attn_mask: Optional[Tensor], key_padding_mask: Optional[Tensor],
                 is_causal: bool) -> Tensor:
    neg = _neg(scores.dtype)
    if is_causal:
        n_q, n_k = scores.shape[-2], scores.shape[-1]
        blocked = _ops.triu(_ops.ones((n_q, n_k), dtype=np.bool_), 1 + n_k - n_q)
        scores = _ops.where(blocked, neg, scores)
    if attn_mask is not None:
        attn_mask = _ops.as_tensor(attn_mask)
        if attn_mask.ndim == 3:  # (N * H, L, S) -> (N, H, L, S)
            attn_mask = attn_mask.reshape((scores.shape[0], scores.shape[1]) + attn_mask.shape[1:])
        if attn_mask.dtype == np.bool_:
            scores = _ops.where(attn_mask, neg, scores)
        else:
            with np.errstate(over="ignore"):  # a mask holding the dtype minimum must not overflow to -inf
                scores = _ops.maximum(scores + attn_mask, neg)
    if key_padding_mask is not None:
        kpm = _ops.as_tensor(key_padding_mask)
        kpm = kpm.reshape((kpm.shape[0], 1, 1, kpm.shape[-1]))
        if kpm.dtype == np.bool_:
            scores = _ops.where(kpm, neg, scores)
        else:
            with np.errstate(over="ignore"):
                scores = _ops.maximum(scores + kpm, neg)
    return scores


def _fused_mask(attn_mask: Optional[Tensor], key_padding_mask: Optional[Tensor], dtype: Any,
                n: int, h: int) -> Optional[Tensor]:
    """PyTorch-convention masks (True / -inf = blocked) -> one additive mask for fused attention."""
    neg = _neg(dtype)
    out = None
    if attn_mask is not None:
        attn_mask = _ops.as_tensor(attn_mask)
        if attn_mask.ndim == 3:  # (N * H, L, S) -> (N, H, L, S)
            attn_mask = attn_mask.reshape((n, h) + attn_mask.shape[1:])
        out = _ops.where(attn_mask, neg, 0.0).astype(dtype) if attn_mask.dtype == np.bool_ else attn_mask
    if key_padding_mask is not None:
        kpm = _ops.as_tensor(key_padding_mask)
        if kpm.dtype == np.bool_:
            kpm = _ops.where(kpm, neg, 0.0).astype(dtype)
        kpm = kpm[:, None, None, :]
        if out is None:
            out = kpm
        else:  # where both masks block, two dtype minimums would overflow to -inf: clamp to one
            with np.errstate(over="ignore"):
                out = _ops.maximum(out + kpm, neg)
    return out


class MultiheadAttention(Module):
    """Multi-head attention (Vaswani et al., 2017).

    ``forward(query, key, value, key_padding_mask=None, need_weights=True,
    attn_mask=None, average_attn_weights=True, is_causal=False)`` returns
    ``(attn_output, attn_weights | None)``.  Inputs are ``(L, N, E)`` or, with
    ``batch_first=True``, ``(N, L, E)``.
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, bias: bool = True,
                 kdim: Optional[int] = None, vdim: Optional[int] = None, batch_first: bool = False) -> None:
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim, self.num_heads = embed_dim, num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout, self.batch_first = float(dropout), batch_first
        self.kdim = kdim if kdim is not None else embed_dim
        self.vdim = vdim if vdim is not None else embed_dim
        self._qkv_same = self.kdim == embed_dim and self.vdim == embed_dim
        dt = _dt.get_default_dtype()
        if self._qkv_same:
            self.in_proj_weight = Parameter(np.zeros((3 * embed_dim, embed_dim), dtype=dt))
            init.xavier_uniform_(self.in_proj_weight)
        else:
            self.q_proj_weight = Parameter(np.zeros((embed_dim, embed_dim), dtype=dt))
            self.k_proj_weight = Parameter(np.zeros((embed_dim, self.kdim), dtype=dt))
            self.v_proj_weight = Parameter(np.zeros((embed_dim, self.vdim), dtype=dt))
            for w in (self.q_proj_weight, self.k_proj_weight, self.v_proj_weight):
                init.xavier_uniform_(w)
        if bias:
            self.in_proj_bias = Parameter(np.zeros(3 * embed_dim, dtype=dt))
        else:
            self.register_parameter("in_proj_bias", None)
        self.out_proj = Linear(embed_dim, embed_dim, bias=bias)
        if bias:
            init.zeros_(self.out_proj.bias)

    def _proj(self, x: Tensor, i: int) -> Tensor:
        e = self.embed_dim
        b = self.in_proj_bias[i * e:(i + 1) * e] if self.in_proj_bias is not None else None
        if self._qkv_same:
            w = self.in_proj_weight[i * e:(i + 1) * e]
        else:
            w = (self.q_proj_weight, self.k_proj_weight, self.v_proj_weight)[i]
        return F.linear(x, w, b)

    def _heads(self, x: Tensor) -> Tensor:
        n, length = x.shape[0], x.shape[1]
        return x.reshape((n, length, self.num_heads, self.head_dim)).permute(0, 2, 1, 3)

    def forward(self, query: Tensor, key: Tensor, value: Tensor, key_padding_mask: Optional[Tensor] = None,
                need_weights: bool = True, attn_mask: Optional[Tensor] = None,
                average_attn_weights: bool = True, is_causal: bool = False):
        self_attention = query is key and key is value
        if not self.batch_first:
            if self_attention:
                query = key = value = query.swapaxes(0, 1)
            else:
                query, key, value = (t.swapaxes(0, 1) for t in (query, key, value))
        if self._qkv_same and self_attention and self.in_proj_bias is not None:
            qkv = F.linear(query, self.in_proj_weight, self.in_proj_bias)
            q, k, v = _ops.chunk(qkv, 3, axis=-1)
        else:
            q, k, v = self._proj(query, 0), self._proj(key, 1), self._proj(value, 2)
        q, k, v = self._heads(q), self._heads(k), self._heads(v)
        if not need_weights and (self.dropout == 0 or not self.training):
            # fused attention: one primitive, no materialised attention-weight tensor
            mask = _fused_mask(attn_mask, key_padding_mask, q.dtype, q.shape[0], self.num_heads)
            out = F.scaled_dot_product_attention(q, k, v, mask, is_causal=is_causal)
            out = out.permute(0, 2, 1, 3)
            out = self.out_proj(out.reshape((out.shape[0], out.shape[1], self.embed_dim)))
            return (out if self.batch_first else out.swapaxes(0, 1)), None
        scores = (q @ k.swapaxes(-1, -2)) * (1.0 / math.sqrt(self.head_dim))
        scores = _merge_masks(scores, attn_mask, key_padding_mask, is_causal)
        attn = _ops.softmax(scores, -1)
        attn_d = F.dropout(attn, self.dropout, self.training) if self.dropout > 0 else attn
        out = (attn_d @ v).permute(0, 2, 1, 3)
        out = out.reshape((out.shape[0], out.shape[1], self.embed_dim))
        out = self.out_proj(out)
        if not self.batch_first:
            out = out.swapaxes(0, 1)
        weights = None
        if need_weights:
            weights = attn.mean(axis=1) if average_attn_weights else attn
        return out, weights

    def extra_repr(self) -> str:
        return f"embed_dim={self.embed_dim}, num_heads={self.num_heads}, batch_first={self.batch_first}"


_ACTIVATIONS: dict[str, Callable] = {
    "relu": F.relu, "gelu": F.gelu, "gelu_tanh": lambda x: F.gelu(x, approximate="tanh"), "silu": F.silu,
    "swish": F.silu, "tanh": F.tanh, "sigmoid": F.sigmoid, "leaky_relu": F.leaky_relu, "elu": F.elu,
    "selu": F.selu, "mish": F.mish, "softplus": F.softplus, "identity": lambda x: x,
}


def _activation(act: Union[str, Callable]) -> Callable:
    if callable(act):
        return act
    if act in _ACTIVATIONS:
        return _ACTIVATIONS[act]
    raise ValueError(f"unknown activation {act!r}; choose from {sorted(_ACTIVATIONS)}")


class TransformerEncoderLayer(Module):
    """Self-attention + feed-forward block (post-norm by default, ``norm_first`` for pre-norm)."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1,
                 activation: Union[str, Callable] = "relu", layer_norm_eps: float = 1e-5,
                 batch_first: bool = False, norm_first: bool = False, bias: bool = True) -> None:
        super().__init__()
        self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout, bias=bias, batch_first=batch_first)
        self.linear1 = Linear(d_model, dim_feedforward, bias=bias)
        self.dropout = Dropout(dropout)
        self.linear2 = Linear(dim_feedforward, d_model, bias=bias)
        self.norm_first = norm_first
        self.norm1 = LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)
        self.activation = _activation(activation)

    def _sa(self, x: Tensor, mask: Any, kpm: Any, is_causal: bool) -> Tensor:
        out, _ = self.self_attn(x, x, x, attn_mask=mask, key_padding_mask=kpm, need_weights=False,
                                is_causal=is_causal)
        return self.dropout1(out)

    def _ff(self, x: Tensor) -> Tensor:
        return self.dropout2(self.linear2(self.dropout(self.activation(self.linear1(x)))))

    def forward(self, src: Tensor, src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None, is_causal: bool = False) -> Tensor:
        x = src
        if self.norm_first:
            x = x + self._sa(self.norm1(x), src_mask, src_key_padding_mask, is_causal)
            x = x + self._ff(self.norm2(x))
        else:
            x = self.norm1(x + self._sa(x, src_mask, src_key_padding_mask, is_causal))
            x = self.norm2(x + self._ff(x))
        return x


class TransformerEncoder(Module):
    def __init__(self, encoder_layer: TransformerEncoderLayer, num_layers: int, norm: Optional[Module] = None) -> None:
        super().__init__()
        self.layers = ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, src: Tensor, mask: Optional[Tensor] = None, src_key_padding_mask: Optional[Tensor] = None,
                is_causal: bool = False) -> Tensor:
        x = src
        ckpt = self._checkpointing()
        for layer in self.layers:
            if ckpt:
                from ...func import checkpoint

                x = checkpoint(lambda h, layer=layer: layer(h, src_mask=mask, src_key_padding_mask=src_key_padding_mask,
                                                            is_causal=is_causal), x)
            else:
                x = layer(x, src_mask=mask, src_key_padding_mask=src_key_padding_mask, is_causal=is_causal)
        return self.norm(x) if self.norm is not None else x


class TransformerDecoderLayer(Module):
    """Masked self-attention, cross-attention over ``memory`` and feed-forward."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1,
                 activation: Union[str, Callable] = "relu", layer_norm_eps: float = 1e-5,
                 batch_first: bool = False, norm_first: bool = False, bias: bool = True) -> None:
        super().__init__()
        self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout, bias=bias, batch_first=batch_first)
        self.multihead_attn = MultiheadAttention(d_model, nhead, dropout=dropout, bias=bias,
                                                 batch_first=batch_first)
        self.linear1 = Linear(d_model, dim_feedforward, bias=bias)
        self.dropout = Dropout(dropout)
        self.linear2 = Linear(dim_feedforward, d_model, bias=bias)
        self.norm_first = norm_first
        self.norm1 = LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = LayerNorm(d_model, eps=layer_norm_eps)
        self.norm3 = LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)
        self.dropout3 = Dropout(dropout)
        self.activation = _activation(activation)

    def _sa(self, x: Tensor, mask: Any, kpm: Any, is_causal: bool) -> Tensor:
        out, _ = self.self_attn(x, x, x, attn_mask=mask, key_padding_mask=kpm, need_weights=False,
                                is_causal=is_causal)
        return self.dropout1(out)

    def _mha(self, x: Tensor, mem: Tensor, mask: Any, kpm: Any) -> Tensor:
        out, _ = self.multihead_attn(x, mem, mem, attn_mask=mask, key_padding_mask=kpm, need_weights=False)
        return self.dropout2(out)

    def _ff(self, x: Tensor) -> Tensor:
        return self.dropout3(self.linear2(self.dropout(self.activation(self.linear1(x)))))

    def forward(self, tgt: Tensor, memory: Tensor, tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None, tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None, tgt_is_causal: bool = False) -> Tensor:
        x = tgt
        if self.norm_first:
            x = x + self._sa(self.norm1(x), tgt_mask, tgt_key_padding_mask, tgt_is_causal)
            x = x + self._mha(self.norm2(x), memory, memory_mask, memory_key_padding_mask)
            x = x + self._ff(self.norm3(x))
        else:
            x = self.norm1(x + self._sa(x, tgt_mask, tgt_key_padding_mask, tgt_is_causal))
            x = self.norm2(x + self._mha(x, memory, memory_mask, memory_key_padding_mask))
            x = self.norm3(x + self._ff(x))
        return x


class TransformerDecoder(Module):
    def __init__(self, decoder_layer: TransformerDecoderLayer, num_layers: int, norm: Optional[Module] = None) -> None:
        super().__init__()
        self.layers = ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, tgt: Tensor, memory: Tensor, tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None, tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None, tgt_is_causal: bool = False) -> Tensor:
        x = tgt
        for layer in self.layers:
            x = layer(x, memory, tgt_mask, memory_mask, tgt_key_padding_mask, memory_key_padding_mask,
                      tgt_is_causal)
        return self.norm(x) if self.norm is not None else x


class Transformer(Module):
    """Encoder-decoder Transformer with PyTorch's constructor signature."""

    def __init__(self, d_model: int = 512, nhead: int = 8, num_encoder_layers: int = 6,
                 num_decoder_layers: int = 6, dim_feedforward: int = 2048, dropout: float = 0.1,
                 activation: Union[str, Callable] = "relu", layer_norm_eps: float = 1e-5,
                 batch_first: bool = False, norm_first: bool = False) -> None:
        super().__init__()
        enc = TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, activation, layer_norm_eps,
                                      batch_first, norm_first)
        dec = TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, activation, layer_norm_eps,
                                      batch_first, norm_first)
        self.encoder = TransformerEncoder(enc, num_encoder_layers, LayerNorm(d_model, eps=layer_norm_eps))
        self.decoder = TransformerDecoder(dec, num_decoder_layers, LayerNorm(d_model, eps=layer_norm_eps))
        self.d_model, self.nhead, self.batch_first = d_model, nhead, batch_first

    def forward(self, src: Tensor, tgt: Tensor, src_mask: Optional[Tensor] = None,
                tgt_mask: Optional[Tensor] = None, memory_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None, tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None, tgt_is_causal: bool = False) -> Tensor:
        memory = self.encoder(src, mask=src_mask, src_key_padding_mask=src_key_padding_mask)
        return self.decoder(tgt, memory, tgt_mask, memory_mask, tgt_key_padding_mask, memory_key_padding_mask,
                            tgt_is_causal)

    @staticmethod
    def generate_square_subsequent_mask(sz: int, dtype: Any = None) -> Tensor:
        """Float mask with ``-inf`` above the diagonal (PyTorch-compatible)."""
        mask = np.triu(np.full((sz, sz), -np.inf), 1).astype(dtype or _dt.get_default_dtype())
        return _ops.tensor(mask)


class PositionalEncoding(Module):
    """Sinusoidal positional encoding added to ``(N, L, E)`` (or ``(L, N, E)``) inputs."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.0, batch_first: bool = True) -> None:
        super().__init__()
        pos = np.arange(max_len)[:, None]
        div = np.exp(np.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = np.zeros((max_len, d_model))
        pe[:, 0::2] = np.sin(pos * div)
        pe[:, 1::2] = np.cos(pos * div)[:, : d_model // 2]
        self.register_buffer("pe", _ops.tensor(pe.astype(_dt.get_default_dtype())), persistent=False)
        self.dropout = Dropout(dropout)
        self.batch_first = batch_first

    def forward(self, x: Tensor) -> Tensor:
        if self.batch_first:
            x = x + self.pe[: x.shape[1]]
        else:
            x = x + self.pe[: x.shape[0]].unsqueeze(1)
        return self.dropout(x)


class MLP(Module):
    """Multi-layer perceptron: ``MLP(in, [hidden...], out, activation="relu", dropout=0.0)``."""

    def __init__(self, in_features: int, hidden: Any, out_features: int, activation: Union[str, Callable] = "relu",
                 dropout: float = 0.0, norm: Optional[str] = None) -> None:
        super().__init__()
        sizes = [in_features] + list(hidden) + [out_features]
        self.layers = ModuleList([Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:])])
        if norm == "layer":
            self.norms = ModuleList([LayerNorm(s) for s in sizes[1:-1]])
        else:
            self.norms = None
        self.act = _activation(activation) if isinstance(activation, str) else activation
        self.drop = Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        n = len(self.layers)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < n - 1:
                if self.norms is not None:
                    x = self.norms[i](x)
                x = self.drop(self.act(x))
        return x
