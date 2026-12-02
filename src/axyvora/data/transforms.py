"""Array transforms for data augmentation and preprocessing.

Transforms operate on NumPy arrays shaped ``(C, H, W)`` (one sample) or
``(N, C, H, W)`` (a batch, with independent randomness per sample), so they
can be used per-sample in a ``Dataset`` or per-batch via
``DataLoader(transform=...)``.  Batched transforms also accept tensors.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np

from .._state import RNG
from .._tensor import Tensor, _make

__all__ = [
    "Compose", "Lambda", "Normalize", "ToFloat", "RandomHorizontalFlip", "RandomVerticalFlip", "RandomCrop",
    "GaussianNoise", "RandomErasing", "ColorJitter", "Tokenize", "PadOrTruncate",
]


def _unwrap(x: Any) -> tuple[np.ndarray, bool]:
    if isinstance(x, Tensor):
        return x.numpy(), True
    return np.asarray(x), False


def _wrap(x: np.ndarray, was_tensor: bool) -> Any:
    return _make(x) if was_tensor else x


class Compose:
    def __init__(self, transforms: Sequence[Callable]) -> None:
        self.transforms = list(transforms)

    def __call__(self, x: Any) -> Any:
        for t in self.transforms:
            x = t(x)
        return x

    def __repr__(self) -> str:
        return "Compose(" + ", ".join(repr(t) for t in self.transforms) + ")"


class Lambda:
    def __init__(self, fn: Callable) -> None:
        self.fn = fn

    def __call__(self, x: Any) -> Any:
        return self.fn(x)


class ToFloat:
    """Cast to float32 and scale (e.g. ``uint8`` images by ``1/255``)."""

    def __init__(self, scale: float = 1.0 / 255.0) -> None:
        self.scale = scale

    def __call__(self, x: Any) -> Any:
        arr, t = _unwrap(x)
        return _wrap(arr.astype(np.float32) * self.scale, t)


class Normalize:
    """Channel-wise ``(x - mean) / std``."""

    def __init__(self, mean: Sequence[float], std: Sequence[float]) -> None:
        self.mean = np.asarray(mean, dtype=np.float32).reshape(-1, 1, 1)
        self.std = np.asarray(std, dtype=np.float32).reshape(-1, 1, 1)

    def __call__(self, x: Any) -> Any:
        arr, t = _unwrap(x)
        return _wrap(((arr - self.mean) / self.std).astype(np.float32), t)

    def __repr__(self) -> str:
        return f"Normalize(mean={self.mean.ravel().tolist()}, std={self.std.ravel().tolist()})"


def _batched(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    if arr.ndim == 3:
        return arr[None], True
    return arr, False


class RandomHorizontalFlip:
    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, x: Any) -> Any:
        arr, t = _unwrap(x)
        b, single = _batched(arr)
        flip = RNG.generator.random(len(b)) < self.p
        out = b.copy()
        out[flip] = out[flip][..., ::-1]
        return _wrap(out[0] if single else out, t)


class RandomVerticalFlip(RandomHorizontalFlip):
    def __call__(self, x: Any) -> Any:
        arr, t = _unwrap(x)
        b, single = _batched(arr)
        flip = RNG.generator.random(len(b)) < self.p
        out = b.copy()
        out[flip] = out[flip][..., ::-1, :]
        return _wrap(out[0] if single else out, t)


class RandomCrop:
    """Random ``size x size`` crop after optional zero padding (CIFAR-style augmentation)."""

    def __init__(self, size: int, padding: int = 0) -> None:
        self.size, self.padding = size, padding

    def __call__(self, x: Any) -> Any:
        arr, t = _unwrap(x)
        b, single = _batched(arr)
        p = self.padding
        if p:
            b = np.pad(b, ((0, 0), (0, 0), (p, p), (p, p)))
        n, _, h, w = b.shape
        s = self.size
        tops = RNG.generator.integers(0, h - s + 1, size=n)
        lefts = RNG.generator.integers(0, w - s + 1, size=n)
        out = np.stack([b[i, :, tops[i]:tops[i] + s, lefts[i]:lefts[i] + s] for i in range(n)])
        return _wrap(out[0] if single else out, t)


class GaussianNoise:
    def __init__(self, std: float = 0.05, clip: Optional[tuple[float, float]] = None) -> None:
        self.std, self.clip = std, clip

    def __call__(self, x: Any) -> Any:
        arr, t = _unwrap(x)
        out = arr + RNG.generator.normal(scale=self.std, size=arr.shape).astype(arr.dtype)
        if self.clip is not None:
            out = np.clip(out, *self.clip)
        return _wrap(out, t)


class RandomErasing:
    """Erase a random rectangle (Zhong et al., 2017) with probability ``p``."""

    def __init__(self, p: float = 0.5, scale: tuple[float, float] = (0.02, 0.2), value: float = 0.0) -> None:
        self.p, self.scale, self.value = p, scale, value

    def __call__(self, x: Any) -> Any:
        arr, t = _unwrap(x)
        b, single = _batched(arr)
        out = b.copy()
        n, _, h, w = out.shape
        for i in range(n):
            if RNG.generator.random() >= self.p:
                continue
            area = RNG.generator.uniform(*self.scale) * h * w
            eh = int(min(h, max(1, round(np.sqrt(area)))))
            ew = int(min(w, max(1, round(area / eh))))
            top = RNG.generator.integers(0, h - eh + 1)
            left = RNG.generator.integers(0, w - ew + 1)
            out[i, :, top:top + eh, left:left + ew] = self.value
        return _wrap(out[0] if single else out, t)


class ColorJitter:
    """Random brightness / contrast / saturation changes of ``(C, H, W)`` images in ``[0, 1]``.

    Each factor is drawn uniformly from ``[1 - x, 1 + x]`` per sample; saturation
    blends with the grey image (needs 3 channels). Output is clipped to ``[0, 1]``.
    """

    def __init__(self, brightness: float = 0.0, contrast: float = 0.0, saturation: float = 0.0) -> None:
        for name, v in (("brightness", brightness), ("contrast", contrast), ("saturation", saturation)):
            if not 0 <= v < 1:
                raise ValueError(f"{name} must be in [0, 1)")
        self.brightness, self.contrast, self.saturation = brightness, contrast, saturation

    def _factors(self, n: int, amount: float) -> np.ndarray:
        if amount == 0:
            return np.ones((n, 1, 1, 1), dtype=np.float32)
        return RNG.generator.uniform(1 - amount, 1 + amount, size=(n, 1, 1, 1)).astype(np.float32)

    def __call__(self, x: Any) -> Any:
        arr, t = _unwrap(x)
        b, single = _batched(arr)
        out = b.astype(np.float32, copy=True)
        n = len(out)
        out *= self._factors(n, self.brightness)
        mean = out.mean(axis=(1, 2, 3), keepdims=True)
        out = (out - mean) * self._factors(n, self.contrast) + mean
        if self.saturation:
            if out.shape[1] != 3:
                raise ValueError("saturation jitter needs 3-channel images")
            grey = (0.299 * out[:, 0] + 0.587 * out[:, 1] + 0.114 * out[:, 2])[:, None]
            out = (out - grey) * self._factors(n, self.saturation) + grey
        out = np.clip(out, 0.0, 1.0).astype(b.dtype if b.dtype.kind == "f" else np.float32)
        return _wrap(out[0] if single else out, t)


class Tokenize:
    """Text -> int64 token ids with any ``tokenizer.encode`` (for text datasets / pipelines)."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def __call__(self, text: str) -> np.ndarray:
        return np.asarray(self.tokenizer.encode(text), dtype=np.int64)


class PadOrTruncate:
    """Fix the length of a 1-D id sequence (truncate from the end, pad with ``pad_id``)."""

    def __init__(self, length: int, pad_id: int = 0, side: str = "right") -> None:
        if side not in ("left", "right"):
            raise ValueError("side must be 'left' or 'right'")
        self.length, self.pad_id, self.side = int(length), int(pad_id), side

    def __call__(self, ids: Any) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64)[: self.length]
        pad = np.full(self.length - len(ids), self.pad_id, dtype=np.int64)
        return np.concatenate([ids, pad]) if self.side == "right" else np.concatenate([pad, ids])
