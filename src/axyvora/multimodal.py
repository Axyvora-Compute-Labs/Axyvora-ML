"""Multimodal models: Vision Transformer, text encoder, CLIP-style contrastive image-text learning.

::

    from axyvora import multimodal as mm

    vit = mm.VisionTransformer(img_size=32, patch_size=4, in_channels=3, dim=128, depth=4, heads=4)
    txt = mm.TextEncoder(vocab_size=1000, dim=128, depth=2, heads=4, max_len=32)
    clip = mm.CLIP(vit, txt, embed_dim=64)
    loss = clip.loss(images, token_ids)                 # symmetric InfoNCE over the batch
    probs = clip.zero_shot(images, class_token_ids)     # classify with text prompts, no labels needed

* :class:`PatchEmbed` / :class:`VisionTransformer` (Dosovitskiy et al. 2021): non-overlapping
  patches projected by a strided convolution, a learned class token and position embeddings,
  then a pre-norm transformer encoder. With ``num_classes`` it is a classifier, otherwise an
  encoder returning the class-token features.
* :class:`TextEncoder`: token + position embeddings, transformer encoder, masked mean pooling
  (padding id 0 is ignored).
* :class:`CLIP` (Radford et al. 2021): linear projections into a shared space, L2
  normalisation, learnable temperature (initialised to 1/0.07, clamped at 100), symmetric
  cross-entropy over the image-text similarity matrix.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from . import ops as _ops
from ._tensor import Parameter, Tensor, _make
from .nn import functional as F
from .nn import init
from .nn.modules.layers import Conv2d, Embedding, LayerNorm, Linear
from .nn.modules.module import Module
from .nn.modules.transformer import TransformerEncoder, TransformerEncoderLayer

__all__ = ["PatchEmbed", "VisionTransformer", "TextEncoder", "CLIP", "clip_loss", "char_tokenize"]


class PatchEmbed(Module):
    def __init__(self, img_size: int, patch_size: int, in_channels: int, dim: int) -> None:
        super().__init__()
        if img_size % patch_size:
            raise ValueError("img_size must be divisible by patch_size")
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = Conv2d(in_channels, dim, patch_size, stride=patch_size)

    def forward(self, x: Tensor) -> Tensor:
        h = self.proj(x)  # (B, D, H', W')
        b, d = h.shape[0], h.shape[1]
        return h.reshape((b, d, -1)).permute(0, 2, 1)  # (B, N, D)


def _encoder(dim: int, depth: int, heads: int, mlp_ratio: float, dropout: float) -> TransformerEncoder:
    layer = TransformerEncoderLayer(dim, heads, int(dim * mlp_ratio), dropout=dropout, activation="gelu",
                                    batch_first=True, norm_first=True)
    return TransformerEncoder(layer, depth, norm=LayerNorm(dim))


class VisionTransformer(Module):
    def __init__(self, img_size: int = 32, patch_size: int = 4, in_channels: int = 3, dim: int = 128,
                 depth: int = 4, heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.0,
                 num_classes: Optional[int] = None) -> None:
        super().__init__()
        self.patch = PatchEmbed(img_size, patch_size, in_channels, dim)
        self.cls_token = Parameter(np.zeros((1, 1, dim), np.float32))
        self.pos = Parameter(np.zeros((1, self.patch.num_patches + 1, dim), np.float32))
        init.normal_(self.pos, 0.0, 0.02)
        init.normal_(self.cls_token, 0.0, 0.02)
        self.encoder = _encoder(dim, depth, heads, mlp_ratio, dropout)
        self.dim = dim
        self.head = Linear(dim, num_classes) if num_classes else None

    def forward(self, x: Tensor) -> Tensor:
        tokens = self.patch(x)
        b = tokens.shape[0]
        if tokens.shape[1] + 1 != self.pos.shape[1]:
            raise ValueError(f"images of shape {tuple(x.shape)} give {tokens.shape[1]} patches; this model was built "
                             f"for {self.patch.num_patches} (see img_size)")
        cls = _ops.broadcast_to(self.cls_token, (b, 1, self.dim))
        h = self.encoder(_ops.concatenate([cls, tokens], axis=1) + self.pos)
        feat = h[:, 0]
        return self.head(feat) if self.head is not None else feat


class TextEncoder(Module):
    def __init__(self, vocab_size: int, dim: int = 128, depth: int = 2, heads: int = 4, max_len: int = 64,
                 mlp_ratio: float = 2.0, dropout: float = 0.0, pad_id: int = 0) -> None:
        super().__init__()
        self.tok = Embedding(vocab_size, dim)
        self.pos = Parameter(np.zeros((1, max_len, dim), np.float32))
        init.normal_(self.pos, 0.0, 0.02)
        self.encoder = _encoder(dim, depth, heads, mlp_ratio, dropout)
        self.pad_id, self.max_len, self.dim = pad_id, max_len, dim

    def forward(self, ids: Any) -> Tensor:
        ids = ids if isinstance(ids, Tensor) else _make(np.asarray(ids, dtype=np.int64))
        if ids.ndim != 2:
            raise ValueError(f"expected token ids of shape (batch, length), got {ids.shape}")
        if ids.shape[1] > self.max_len:
            raise ValueError(f"sequence length {ids.shape[1]} > max_len {self.max_len}")
        keep = ids != self.pad_id  # tensor ops only: the padding mask is part of an exported graph
        h = self.encoder(self.tok(ids) + self.pos[:, :ids.shape[1]], src_key_padding_mask=~keep)
        w = keep.astype(h.dtype)[:, :, None]
        return (h * w).sum(axis=1) / _ops.maximum(w.sum(axis=1), 1.0)


def _unit(e: Tensor) -> Tensor:
    """L2-normalised rows. An all-zero row (a caption that is only padding) stays zero, with a zero gradient."""
    sq = (e * e).sum(axis=-1, keepdims=True)
    zero = sq == 0  # sqrt has an infinite slope at 0, which would turn every gradient into NaN
    return e / (_ops.where(zero, 1.0, sq).sqrt() + 1e-12)


def clip_loss(image_emb: Tensor, text_emb: Tensor, logit_scale: Any = 1 / 0.07) -> Tensor:
    """Symmetric InfoNCE: matched image-text pairs on the diagonal are the positives."""
    logits = (_unit(image_emb) @ _unit(text_emb).T) * logit_scale
    labels = _make(np.arange(logits.shape[0]))
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) * 0.5


class CLIP(Module):
    def __init__(self, image_encoder: Module, text_encoder: Module, embed_dim: int = 64,
                 image_dim: Optional[int] = None, text_dim: Optional[int] = None) -> None:
        super().__init__()
        self.image_encoder, self.text_encoder = image_encoder, text_encoder
        self.image_proj = Linear(image_dim or image_encoder.dim, embed_dim, bias=False)
        self.text_proj = Linear(text_dim or text_encoder.dim, embed_dim, bias=False)
        self.log_scale = Parameter(np.array(math.log(1 / 0.07), np.float32))

    def encode_image(self, images: Any) -> Tensor:
        x = images if isinstance(images, Tensor) else _make(np.asarray(images, np.float32))
        return _unit(self.image_proj(self.image_encoder(x)))

    def encode_text(self, ids: Any) -> Tensor:
        return _unit(self.text_proj(self.text_encoder(ids)))

    @property
    def logit_scale(self) -> Tensor:
        return self.log_scale.clip(None, math.log(100.0)).exp()

    def forward(self, images: Any, ids: Any) -> Tensor:
        """Image-text similarity logits ``(n_images, n_texts)``."""
        return (self.encode_image(images) @ self.encode_text(ids).T) * self.logit_scale

    def loss(self, images: Any, ids: Any) -> Tensor:
        return clip_loss(self.encode_image(images), self.encode_text(ids), self.logit_scale)

    def zero_shot(self, images: Any, class_ids: Any) -> np.ndarray:
        """Class probabilities from text prompts (``class_ids``: one tokenised prompt per class)."""
        from ._state import no_grad

        with no_grad():
            return F.softmax(self.forward(images, class_ids), axis=-1).numpy()


def char_tokenize(texts: list, max_len: int) -> np.ndarray:
    """Byte-level ids (1..256; 0 = padding), padded / truncated to ``max_len`` (for small experiments)."""
    out = np.zeros((len(texts), max_len), np.int64)
    for i, t in enumerate(texts):
        b = list(t.encode("utf-8"))[:max_len]
        out[i, :len(b)] = np.asarray(b) + 1
    return out
