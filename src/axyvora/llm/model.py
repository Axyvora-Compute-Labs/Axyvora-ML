"""Decoder-only transformer language models with a KV-cache."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .. import ops as _ops
from .._state import no_grad
from .._tensor import Tensor, _make
from ..nn import functional as F
from ..nn import init
from ..nn.modules.layers import Embedding, LayerNorm, Linear, RMSNorm
from ..nn.modules.module import Module, ModuleList
from ..nn.modules.moe import _tracing
from .config import LLMConfig

__all__ = ["CausalLM", "KVCache", "DecoderBlock", "SelfAttention"]


# --------------------------------------------------------------------------- #
# KV-cache
# --------------------------------------------------------------------------- #
class KVCache:
    """Pre-allocated key/value buffers for incremental decoding.

    Keys and values of every layer live in one contiguous array per layer of
    shape ``(batch, kv_heads, capacity, head_dim)``; each decoding step writes
    the new positions in place instead of concatenating, so generation does
    O(1) allocations per token. The buffer doubles if ``capacity`` is exceeded.

    The cache stores plain arrays: it is meant for inference (``no_grad``).
    """

    def __init__(self, config: LLMConfig, batch_size: int, capacity: int, dtype: Any = np.float32) -> None:
        self.config = config
        self.batch_size = int(batch_size)
        self.dtype = np.dtype(dtype)
        shape = (self.batch_size, config.num_kv_heads, max(1, int(capacity)), config.head_dim)
        self.keys = [np.zeros(shape, dtype=self.dtype) for _ in range(config.num_layers)]
        self.values = [np.zeros(shape, dtype=self.dtype) for _ in range(config.num_layers)]
        self.length = 0

    @property
    def capacity(self) -> int:
        return self.keys[0].shape[2]

    def nbytes(self) -> int:
        return sum(k.nbytes + v.nbytes for k, v in zip(self.keys, self.values))

    def _grow(self, needed: int) -> None:
        new_cap = max(needed, 2 * self.capacity)
        for store in (self.keys, self.values):
            for i, buf in enumerate(store):
                bigger = np.zeros(buf.shape[:2] + (new_cap,) + buf.shape[3:], dtype=buf.dtype)
                bigger[:, :, :self.length] = buf[:, :, :self.length]
                store[i] = bigger

    def update(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """Append ``k``/``v`` (``(B, Hkv, T, D)``) at the current position; return all cached keys/values."""
        t = k.shape[2]
        end = self.length + t
        if end > self.capacity:
            self._grow(end)
        self.keys[layer][:, :, self.length:end] = k.data
        self.values[layer][:, :, self.length:end] = v.data
        return _make(self.keys[layer][:, :, :end]), _make(self.values[layer][:, :, :end])

    def advance(self, t: int) -> None:
        self.length += int(t)

    def truncate(self, length: int) -> None:
        """Forget every position from ``length`` on (e.g. rejected speculative tokens)."""
        if not 0 <= length <= self.length:
            raise ValueError(f"cannot truncate a cache of length {self.length} to {length}")
        self.length = int(length)

    def reorder(self, index: np.ndarray) -> None:
        """Select batch rows (e.g. to drop finished sequences)."""
        self.keys = [k[index] for k in self.keys]
        self.values = [v[index] for v in self.values]
        self.batch_size = len(index)


# --------------------------------------------------------------------------- #
# rotary embeddings
# --------------------------------------------------------------------------- #
class _Rope:
    def __init__(self, config: LLMConfig) -> None:
        self.inv_freq = config.rope_inv_freq()
        self._table = (np.zeros((0, config.head_dim)),) * 2

    def tables(self, positions: np.ndarray, dtype: Any) -> tuple[Tensor, Tensor]:
        """cos/sin of shape (B, 1, T, D) for integer ``positions`` of shape (B, T)."""
        need = int(positions.max()) + 1 if positions.size else 1
        table = self._table  # one tuple, read once: another thread may replace it with a larger or smaller one
        if need > table[0].shape[0]:
            n = max(need, 2 * table[0].shape[0], 64)
            freqs = np.outer(np.arange(n, dtype=np.float64), self.inv_freq)
            emb = np.concatenate([freqs, freqs], axis=-1)
            table = self._table = (np.cos(emb), np.sin(emb))
        pos = np.clip(positions, 0, None)
        return _make(table[0][pos][:, None].astype(dtype)), _make(table[1][pos][:, None].astype(dtype))

    def traced(self, positions: Tensor, dtype: Any) -> tuple[Tensor, Tensor]:
        """The same values up to rounding as tensor ops, so a captured graph holds for any length and any mask."""
        angle = positions.astype(np.float64)[:, None, :, None] * _make(self.inv_freq)
        if np.dtype(dtype) != np.float64:
            # The ONNX Runtimes for Python 3.9, 3.10 and Intel Macs have cos and sin for float32 only. The angle keeps
            # its float64 precision until it is brought into [-pi, pi], where float32 is as good as the result's.
            angle = (angle - _ops.floor(angle / (2 * np.pi) + 0.5) * (2 * np.pi)).astype(np.float32)
        emb = _ops.concatenate([angle, angle], axis=-1)
        return _ops.cos(emb).astype(dtype), _ops.sin(emb).astype(dtype)


def _rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    return _ops.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    return x * cos + _rotate_half(x) * sin


# --------------------------------------------------------------------------- #
# layers
# --------------------------------------------------------------------------- #
def _act(name: str):
    if name in ("gelu_new", "gelu_pytorch_tanh", "gelu_fast", "gelu_tanh"):
        return lambda x: F.gelu(x, approximate="tanh")
    if name == "gelu":
        return F.gelu
    if name in ("silu", "swish"):
        return F.silu
    if name == "relu":
        return F.relu
    raise ValueError(f"unsupported activation {name!r}")


class SelfAttention(Module):
    def __init__(self, config: LLMConfig) -> None:
        super().__init__()
        c = config
        self.num_heads, self.num_kv_heads, self.head_dim = c.num_heads, c.num_kv_heads, c.head_dim
        gpt2 = c.arch == "gpt2"
        qkv_bias = gpt2 or c.attention_bias or c.qkv_bias
        self.q_proj = Linear(c.hidden_size, c.num_heads * c.head_dim, bias=qkv_bias)
        self.k_proj = Linear(c.hidden_size, c.num_kv_heads * c.head_dim, bias=qkv_bias)
        self.v_proj = Linear(c.hidden_size, c.num_kv_heads * c.head_dim, bias=qkv_bias)
        self.o_proj = Linear(c.num_heads * c.head_dim, c.hidden_size, bias=gpt2 or c.attention_bias)
        self.scale = 1.0 / float(np.sqrt(c.head_dim))

    def forward(self, x: Tensor, rope: Optional[tuple[Tensor, Tensor]], mask: Optional[Tensor],
                cache: Optional[KVCache], layer: int) -> Tensor:
        b, t = x.shape[0], x.shape[1]
        q = self.q_proj(x).reshape((b, t, self.num_heads, self.head_dim)).permute(0, 2, 1, 3)
        k = self.k_proj(x).reshape((b, t, self.num_kv_heads, self.head_dim)).permute(0, 2, 1, 3)
        v = self.v_proj(x).reshape((b, t, self.num_kv_heads, self.head_dim)).permute(0, 2, 1, 3)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        if cache is not None:
            k, v = cache.update(layer, k, v)
        out = F.scaled_dot_product_attention(q, k, v, mask, is_causal=True, scale=self.scale)
        out = out.permute(0, 2, 1, 3).reshape((b, t, self.num_heads * self.head_dim))
        return self.o_proj(out)


class MLP(Module):
    def __init__(self, config: LLMConfig) -> None:
        super().__init__()
        c = config
        self.gated = c.arch == "llama"
        self.act = _act(c.activation)
        if self.gated:
            self.gate_proj = Linear(c.hidden_size, c.intermediate_size, bias=c.mlp_bias)
            self.up_proj = Linear(c.hidden_size, c.intermediate_size, bias=c.mlp_bias)
            self.down_proj = Linear(c.intermediate_size, c.hidden_size, bias=c.mlp_bias)
        else:
            self.fc = Linear(c.hidden_size, c.intermediate_size)
            self.proj = Linear(c.intermediate_size, c.hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        if self.gated:
            return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))
        return self.proj(self.act(self.fc(x)))


class DecoderBlock(Module):
    def __init__(self, config: LLMConfig) -> None:
        super().__init__()
        norm = (lambda: LayerNorm(config.hidden_size, eps=config.norm_eps)) if config.arch == "gpt2" else \
            (lambda: RMSNorm(config.hidden_size, eps=config.norm_eps))
        self.norm1 = norm()
        self.attn = SelfAttention(config)
        self.norm2 = norm()
        self.mlp = MLP(config)

    def forward(self, x: Tensor, rope: Any, mask: Any, cache: Optional[KVCache], layer: int) -> Tensor:
        x = x + self.attn(self.norm1(x), rope, mask, cache, layer)
        return x + self.mlp(self.norm2(x))


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
class CausalLM(Module):
    """A decoder-only language model (GPT-2 or LLaMA family, see :class:`LLMConfig`).

    ``forward(input_ids, cache=None, attention_mask=None, position_ids=None, last_only=False)``
    returns logits of shape ``(batch, seq, vocab)`` (or ``(batch, 1, vocab)`` with
    ``last_only``). With a :class:`KVCache` the input continues the cached
    sequence and the cache is advanced. ``attention_mask`` (``(batch, total_len)``,
    1 = token, 0 = padding) supports left-padded batches.
    """

    def __init__(self, config: LLMConfig) -> None:
        super().__init__()
        self.config = config
        c = config
        self.embed_tokens = Embedding(c.vocab_size, c.hidden_size)
        if c.arch == "gpt2":
            self.pos_embed = Embedding(c.max_position_embeddings, c.hidden_size)
            self.norm = LayerNorm(c.hidden_size, eps=c.norm_eps)
        else:
            self.norm = RMSNorm(c.hidden_size, eps=c.norm_eps)
        self.layers = ModuleList([DecoderBlock(c) for _ in range(c.num_layers)])
        if not c.tie_word_embeddings:
            self.lm_head = Linear(c.hidden_size, c.vocab_size, bias=False)
        for i, layer in enumerate(self.layers):
            if not c.extra.get("scale_attn_weights", True):
                layer.attn.scale = 1.0
            if c.extra.get("scale_attn_by_inverse_layer_idx"):
                layer.attn.scale /= i + 1
        self._rope = _Rope(c) if c.arch == "llama" else None
        self.reset_parameters()

    def reset_parameters(self, std: float = 0.02) -> None:
        for name, p in self.named_parameters():
            if name.endswith("bias"):
                init.zeros_(p)
            elif "norm" in name:
                init.ones_(p)
            else:
                init.normal_(p, 0.0, std)

    @property
    def lm_weight(self) -> Tensor:
        return self.embed_tokens.weight if self.config.tie_word_embeddings else self.lm_head.weight

    def new_cache(self, batch_size: int, capacity: Optional[int] = None, dtype: Any = None) -> KVCache:
        dtype = dtype if dtype is not None else self.embed_tokens.weight.dtype
        return KVCache(self.config, batch_size, capacity or self.config.max_position_embeddings, dtype)

    def forward(self, input_ids: Any, cache: Optional[KVCache] = None, attention_mask: Any = None,
                position_ids: Any = None, last_only: bool = False) -> Tensor:
        ids = input_ids if isinstance(input_ids, Tensor) else _make(np.asarray(input_ids, dtype=np.int64))
        if ids.ndim == 1:
            ids = ids[None]
        b, t = ids.shape
        past = cache.length if cache is not None else 0
        if past + t > self.config.max_position_embeddings and self.config.arch == "gpt2":
            raise ValueError(f"sequence length {past + t} exceeds max_position_embeddings "
                             f"({self.config.max_position_embeddings})")
        if attention_mask is not None and np.shape(attention_mask) != (b, past + t):
            raise ValueError(f"attention_mask must have shape {(b, past + t)}, got {np.shape(attention_mask)}")
        x = self.embed_tokens(ids)
        mask, pos = (self._traced_inputs if _tracing() else self._inputs)(attention_mask, position_ids, past, t)
        rope = None
        if self.config.arch == "gpt2":
            x = x + self.pos_embed(pos)
        else:
            rope = self._rope.traced(pos, x.dtype) if _tracing() else self._rope.tables(pos.data, x.dtype)
        masks = [mask if w is None or not (_tracing() or w < past + t) else self._window_mask(mask, w, past, t)
                 for w in map(self.config.sliding_window, range(len(self.layers)))]
        ckpt = cache is None and self._checkpointing()
        for i, layer in enumerate(self.layers):
            if ckpt:
                from ..func import checkpoint

                x = checkpoint(lambda h, layer=layer, i=i: layer(h, rope, masks[i], None, i), x)
            else:
                x = layer(x, rope, masks[i], cache, i)
        if cache is not None:
            cache.advance(t)
        if last_only:
            x = x[:, -1:]
        return F.linear(self.norm(x), self.lm_weight)

    @staticmethod
    def _inputs(attention_mask: Any, position_ids: Any, past: int, t: int) -> tuple[Optional[Tensor], Tensor]:
        """Boolean key mask (``None`` if nothing is masked) and int64 positions, ``(batch or 1, t)``."""
        keep = None if attention_mask is None else np.asarray(
            attention_mask.numpy() if isinstance(attention_mask, Tensor) else attention_mask) > 0
        if position_ids is not None:
            pos = np.asarray(position_ids.numpy() if isinstance(position_ids, Tensor) else position_ids)
            pos = np.atleast_2d(pos)
        elif keep is not None:
            pos = np.maximum(np.cumsum(keep, axis=-1) - 1, 0)[:, past:past + t]
        else:
            pos = np.arange(past, past + t)[None]
        mask = None if keep is None or keep.all() else _make(keep[:, None, None, :])
        return mask, _make(pos.astype(np.int64))

    @staticmethod
    def _traced_inputs(attention_mask: Any, position_ids: Any, past: int, t: int) -> tuple[Optional[Tensor], Tensor]:
        """:meth:`_inputs` as tensor ops, for export and jit: the mask may be a model input."""
        keep = None if attention_mask is None else _ops.as_tensor(attention_mask) > 0
        if position_ids is not None:
            pos = _ops.as_tensor(position_ids).astype(np.int64)
            pos = pos[None] if pos.ndim == 1 else pos
        elif keep is not None:
            pos = _ops.maximum(_ops.cumsum(keep.astype(np.int64), axis=1) - 1, 0)[:, past:past + t]
        else:
            pos = _ops.arange(past, past + t)[None]
        return None if keep is None else keep[:, None, None, :], pos

    @staticmethod
    def _window_mask(mask: Optional[Tensor], window: int, past: int, t: int) -> Tensor:
        """``mask`` and: the last ``window`` positions only (the causal part is applied by the attention)."""
        band = _ops.arange(past + t)[None] > _ops.arange(past, past + t)[:, None] - window
        return band[None, None] if mask is None else mask & band[None, None]

    def num_parameters(self) -> int:
        return int(sum(p.data.size for p in self.parameters()))

    @no_grad()
    def score(self, input_ids: Any) -> np.ndarray:
        """Per-token log-likelihood of ``input_ids`` (``(batch, seq-1)``)."""
        ids = np.atleast_2d(np.asarray(input_ids, dtype=np.int64))
        logp = F.log_softmax(self.forward(ids[:, :-1]), axis=-1).numpy()
        return np.take_along_axis(logp, ids[:, 1:, None], axis=-1)[..., 0]
