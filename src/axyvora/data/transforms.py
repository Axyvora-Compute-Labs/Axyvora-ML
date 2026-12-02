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
    "GaussianNoise", "RandomErasing",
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
