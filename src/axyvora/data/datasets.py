"""Ready-to-use datasets.

* Synthetic generators (no download): ``make_moons``, ``make_circles``,
  ``make_blobs``, ``make_spirals``, ``make_classification``, ``make_regression``,
  ``make_friedman1``, ``make_sine_waves``, ``make_digits`` (procedurally rendered
  16x16 digit images), ``make_addition_task`` (sequence-to-sequence arithmetic).
* Downloaders with checksum verification: :class:`MNIST`, :class:`FashionMNIST`.

All generators return float32 features and int64 labels.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import shutil
import tempfile
import urllib.request
from typing import Any, Callable, Optional

import numpy as np

from .dataset import Dataset

__all__ = [
    "make_moons", "make_circles", "make_blobs", "make_spirals", "make_classification", "make_regression",
    "make_friedman1", "make_sine_waves", "make_digits", "make_addition_task", "MNIST", "FashionMNIST", "CIFAR10",
    "IMDB", "default_data_home",
]


def _rng(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(seed)


def make_moons(n_samples: int = 200, noise: float = 0.1, seed: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
    """Two interleaving half circles (binary classification)."""
    rng = _rng(seed)
    n_out = n_samples // 2
    n_in = n_samples - n_out
    t_out = np.linspace(0, np.pi, n_out)
    t_in = np.linspace(0, np.pi, n_in)
    x = np.concatenate([np.stack([np.cos(t_out), np.sin(t_out)], 1),
                        np.stack([1 - np.cos(t_in), 0.5 - np.sin(t_in)], 1)])
    y = np.concatenate([np.zeros(n_out), np.ones(n_in)]).astype(np.int64)
    x = x + rng.normal(scale=noise, size=x.shape)
    perm = rng.permutation(n_samples)
    return x[perm].astype(np.float32), y[perm]


def make_circles(n_samples: int = 200, noise: float = 0.05, factor: float = 0.5,
                 seed: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
    """A small circle inside a large one (binary classification)."""
    rng = _rng(seed)
    n_out = n_samples // 2
    n_in = n_samples - n_out
    t_out = np.linspace(0, 2 * np.pi, n_out, endpoint=False)
    t_in = np.linspace(0, 2 * np.pi, n_in, endpoint=False)
    x = np.concatenate([np.stack([np.cos(t_out), np.sin(t_out)], 1),
                        factor * np.stack([np.cos(t_in), np.sin(t_in)], 1)])
    y = np.concatenate([np.zeros(n_out), np.ones(n_in)]).astype(np.int64)
    x = x + rng.normal(scale=noise, size=x.shape)
    perm = rng.permutation(n_samples)
    return x[perm].astype(np.float32), y[perm]


def make_blobs(n_samples: int = 300, centers: Any = 3, n_features: int = 2, cluster_std: float = 1.0,
               center_box: tuple[float, float] = (-10.0, 10.0),
               seed: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
    """Isotropic Gaussian blobs (clustering / classification)."""
    rng = _rng(seed)
    if isinstance(centers, int):
        centers = rng.uniform(center_box[0], center_box[1], size=(centers, n_features))
    centers = np.asarray(centers, dtype=np.float64)
    k = len(centers)
    counts = [n_samples // k + (1 if i < n_samples % k else 0) for i in range(k)]
    xs, ys = [], []
    for i, (c, n) in enumerate(zip(centers, counts)):
        xs.append(rng.normal(c, cluster_std, size=(n, centers.shape[1])))
        ys.append(np.full(n, i))
    x, y = np.concatenate(xs), np.concatenate(ys).astype(np.int64)
    perm = rng.permutation(n_samples)
    return x[perm].astype(np.float32), y[perm]


def make_spirals(n_samples: int = 300, n_classes: int = 3, noise: float = 0.2,
                 seed: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
    """Interleaved spiral arms — a classic non-linearly-separable problem."""
    rng = _rng(seed)
    per = n_samples // n_classes
    xs, ys = [], []
    for c in range(n_classes):
        r = np.linspace(0.0, 1.0, per)
        t = np.linspace(c * 4, (c + 1) * 4, per) + rng.normal(scale=noise, size=per)
        xs.append(np.stack([r * np.sin(t), r * np.cos(t)], 1))
        ys.append(np.full(per, c))
    x, y = np.concatenate(xs), np.concatenate(ys).astype(np.int64)
    perm = rng.permutation(len(x))
    return x[perm].astype(np.float32), y[perm]


def make_classification(n_samples: int = 500, n_features: int = 20, n_informative: int = 5, n_classes: int = 2,
                        class_sep: float = 1.5, seed: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian classes separated along ``n_informative`` random directions plus noise features."""
    rng = _rng(seed)
    means = rng.normal(scale=class_sep, size=(n_classes, n_informative))
    y = rng.integers(0, n_classes, size=n_samples)
    informative = means[y] + rng.normal(size=(n_samples, n_informative))
    mix = rng.normal(size=(n_informative, n_informative)) / np.sqrt(n_informative) + np.eye(n_informative)
    informative = informative @ mix
    noise = rng.normal(size=(n_samples, n_features - n_informative))
    x = np.concatenate([informative, noise], axis=1)
    x = x[:, rng.permutation(n_features)]
    return x.astype(np.float32), y.astype(np.int64)


def make_regression(n_samples: int = 200, n_features: int = 5, n_informative: Optional[int] = None,
                    noise: float = 0.1, bias: float = 0.0, seed: Optional[int] = None,
                    return_coef: bool = False) -> Any:
    """Linear regression problem ``y = X @ coef + bias + noise``."""
    rng = _rng(seed)
    n_informative = n_features if n_informative is None else n_informative
    x = rng.normal(size=(n_samples, n_features))
    coef = np.zeros(n_features)
    coef[:n_informative] = rng.uniform(1.0, 10.0, size=n_informative) * rng.choice([-1, 1], size=n_informative)
    y = x @ coef + bias + rng.normal(scale=noise, size=n_samples)
    out = (x.astype(np.float32), y.astype(np.float32))
    return out + (coef,) if return_coef else out


def make_friedman1(n_samples: int = 500, noise: float = 0.0, seed: Optional[int] = None):
    """Friedman #1 non-linear regression benchmark (10 features, 5 informative)."""
    rng = _rng(seed)
    x = rng.uniform(size=(n_samples, 10))
    y = (10 * np.sin(np.pi * x[:, 0] * x[:, 1]) + 20 * (x[:, 2] - 0.5) ** 2 + 10 * x[:, 3] + 5 * x[:, 4]
         + rng.normal(scale=noise, size=n_samples))
    return x.astype(np.float32), y.astype(np.float32)


def make_sine_waves(n_series: int = 256, length: int = 64, horizon: int = 1, noise: float = 0.05,
                    seed: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
    """Forecasting windows from random mixtures of sinusoids.

    Returns ``x`` of shape ``(n_series, length, 1)`` and the next ``horizon`` values
    ``y`` of shape ``(n_series, horizon)``.
    """
    rng = _rng(seed)
    t = np.arange(length + horizon)[None, :]
    f1, f2 = rng.uniform(0.02, 0.15, (n_series, 1)), rng.uniform(0.15, 0.3, (n_series, 1))
    p1, p2 = rng.uniform(0, 2 * np.pi, (n_series, 1)), rng.uniform(0, 2 * np.pi, (n_series, 1))
    a2 = rng.uniform(0.1, 0.5, (n_series, 1))
    s = np.sin(2 * np.pi * f1 * t + p1) + a2 * np.sin(2 * np.pi * f2 * t + p2)
    s = s + rng.normal(scale=noise, size=s.shape)
    return s[:, :length, None].astype(np.float32), s[:, length:].astype(np.float32)


_GLYPHS = {
    0: [".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."],
    1: ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
    2: [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"],
    3: ["#####", "...#.", "..#..", "...#.", "....#", "#...#", ".###."],
    4: ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."],
    5: ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."],
    6: ["..##.", ".#...", "#....", "####.", "#...#", "#...#", ".###."],
    7: ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."],
    8: [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."],
    9: [".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."],
}


def _glyph(d: int) -> np.ndarray:
    return np.array([[c == "#" for c in row] for row in _GLYPHS[d]], dtype=np.float64)


def _affine_sample(img: np.ndarray, out: int, mat: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Bilinear sampling of ``img`` at ``mat @ [y, x] + offset`` for every output pixel."""
    yy, xx = np.meshgrid(np.arange(out), np.arange(out), indexing="ij")
    coords = np.stack([yy.ravel(), xx.ravel()]).astype(np.float64)
    src = mat @ coords + offset[:, None]
    y0, x0 = np.floor(src[0]).astype(int), np.floor(src[1]).astype(int)
    wy, wx = src[0] - y0, src[1] - x0
    h, w = img.shape

    def px(y: np.ndarray, x: np.ndarray) -> np.ndarray:
        valid = (y >= 0) & (y < h) & (x >= 0) & (x < w)
        vals = np.zeros(y.shape)
        vals[valid] = img[y[valid], x[valid]]
        return vals

    v = (px(y0, x0) * (1 - wy) * (1 - wx) + px(y0, x0 + 1) * (1 - wy) * wx
         + px(y0 + 1, x0) * wy * (1 - wx) + px(y0 + 1, x0 + 1) * wy * wx)
    return v.reshape(out, out)


def make_digits(n_samples: int = 2000, size: int = 16, noise: float = 0.1, seed: Optional[int] = None,
                flat: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Procedurally rendered hand-written-style digits (an offline MNIST stand-in).

    Each sample is a 5x7 digit glyph randomly scaled, rotated, sheared, shifted,
    thickened and corrupted with noise.  Returns images ``(n, 1, size, size)`` in
    ``[0, 1]`` (or ``(n, size*size)`` with ``flat=True``) and labels ``(n,)``.
    """
    rng = _rng(seed)
    glyphs = {d: _glyph(d) for d in range(10)}
    xs = np.zeros((n_samples, size, size), dtype=np.float32)
    ys = rng.integers(0, 10, size=n_samples)
    for i, d in enumerate(ys):
        g = glyphs[int(d)]
        if rng.random() < 0.5:  # thicken strokes
            g = np.clip(g + np.roll(g, 1, axis=1) * 0.7, 0, 1)
        scale = rng.uniform(0.75, 1.05) * size / 10.0
        angle = rng.normal(scale=0.15)
        shear = rng.normal(scale=0.12)
        c, s = np.cos(angle), np.sin(angle)
        fwd = scale * np.array([[c, -s], [s, c]]) @ np.array([[1, shear], [0, 1]])
        inv = np.linalg.inv(fwd)
        center_out = np.array([size / 2, size / 2]) + rng.normal(scale=0.9, size=2)
        center_in = np.array([(g.shape[0] - 1) / 2, (g.shape[1] - 1) / 2])
        offset = center_in - inv @ center_out
        img = _affine_sample(g, size, inv, offset)
        img = img * rng.uniform(0.7, 1.0) + rng.normal(scale=noise, size=img.shape)
        xs[i] = np.clip(img, 0.0, 1.0)
    images = xs.reshape(n_samples, -1) if flat else xs[:, None]
    return images.astype(np.float32), ys.astype(np.int64)


def make_addition_task(n_samples: int = 2000, max_value: int = 99, seed: Optional[int] = None):
    """Character-level "a+b=" -> "c" sequence task (toy machine translation).

    Returns ``(src, tgt, vocab)`` where ``src``/``tgt`` are int64 token arrays
    padded with 0 and ``vocab`` maps characters to ids (``0`` pad, ``1`` BOS,
    ``2`` EOS).
    """
    rng = _rng(seed)
    chars = list("0123456789+=")
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, **{ch: i + 3 for i, ch in enumerate(chars)}}
    a = rng.integers(0, max_value + 1, size=n_samples)
    b = rng.integers(0, max_value + 1, size=n_samples)
    src_len = 2 * len(str(max_value)) + 2
    tgt_len = len(str(2 * max_value)) + 2
    src = np.zeros((n_samples, src_len), dtype=np.int64)
    tgt = np.zeros((n_samples, tgt_len), dtype=np.int64)
    for i in range(n_samples):
        s = f"{a[i]}+{b[i]}="
        t = str(a[i] + b[i])
        src[i, :len(s)] = [vocab[ch] for ch in s]
        tgt[i, : len(t) + 2] = [1] + [vocab[ch] for ch in t] + [2]
    return src, tgt, vocab


# --------------------------------------------------------------------------- #
# downloadable datasets
# --------------------------------------------------------------------------- #
def default_data_home() -> str:
    """``$AXYVORA_DATA`` or ``~/.cache/axyvora/datasets``."""
    return os.environ.get("AXYVORA_DATA", os.path.join(os.path.expanduser("~"), ".cache", "axyvora", "datasets"))


def _md5(path: str) -> str:
    h = hashlib.md5(usedforsecurity=False)  # integrity check only, not a security boundary
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, path: str, md5: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".part")
    os.close(fd)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "axyvora-ml"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:  # noqa: S310 - fixed https/http mirrors
            shutil.copyfileobj(resp, out)
        got = _md5(tmp)
        if got != md5:
            raise RuntimeError(f"checksum mismatch for {url}: expected {md5}, got {got}")
        from ..serialization import FILE_MODE

        os.chmod(tmp, FILE_MODE)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _read_idx(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        data = f.read()
    magic = int.from_bytes(data[:4], "big")
    ndim = magic & 0xFF
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


class MNIST(Dataset):
    """MNIST handwritten digits (60k train / 10k test, 28x28 grayscale).

    Images are returned as float32 ``(1, 28, 28)`` arrays in ``[0, 1]``.  Files
    are downloaded once into ``root`` and verified with MD5 checksums.
    """

    mirrors = ["https://ossci-datasets.s3.amazonaws.com/mnist/"]
    resources = {
        "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
        "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
        "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
        "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
    }
    classes = [str(i) for i in range(10)]

    def __init__(self, root: Optional[str] = None, train: bool = True, download: bool = True,
                 transform: Optional[Callable] = None) -> None:
        self.root = os.path.join(root or default_data_home(), type(self).__name__)
        self.train, self.transform = train, transform
        prefix = "train" if train else "t10k"
        files = {k: v for k, v in self.resources.items() if k.startswith(prefix)}
        for name, md5 in files.items():
            path = os.path.join(self.root, name)
            if os.path.exists(path) and _md5(path) == md5:
                continue
            if not download:
                raise FileNotFoundError(f"{path} not found; pass download=True")
            last: Optional[Exception] = None
            for mirror in self.mirrors:
                try:
                    _download(mirror + name, path, md5)
                    last = None
                    break
                except Exception as e:  # noqa: BLE001 - try next mirror
                    last = e
            if last is not None:
                raise RuntimeError(f"could not download {name}: {last}")
        img_name = next(k for k in files if "images" in k)
        lbl_name = next(k for k in files if "labels" in k)
        self.images = _read_idx(os.path.join(self.root, img_name))
        self.labels = _read_idx(os.path.join(self.root, lbl_name)).astype(np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def _prep(self, imgs: np.ndarray) -> np.ndarray:
        out = imgs.astype(np.float32)[..., None, :, :] / 255.0
        return self.transform(out) if self.transform is not None else out

    def __getitem__(self, i: int) -> tuple[np.ndarray, int]:
        return self._prep(self.images[i]), int(self.labels[i])

    def __getitems__(self, idx: Any) -> tuple[np.ndarray, np.ndarray]:
        idx = np.asarray(idx)
        return self._prep(self.images[idx]), self.labels[idx]

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """All images ``(N, 1, 28, 28)`` float32 and labels ``(N,)``."""
        return self.images.astype(np.float32)[:, None] / 255.0, self.labels


class FashionMNIST(MNIST):
    """Zalando Fashion-MNIST (drop-in replacement for MNIST with clothing images)."""

    mirrors = ["http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"]
    resources = {
        "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
        "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
        "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
        "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
    }
    classes = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag",
               "Ankle boot"]


def _fetch_archive(root: str, urls: list[str], filename: str, md5: str, download: bool) -> str:
    """Path of a verified archive in ``root`` (downloaded from the first working mirror if needed)."""
    path = os.path.join(root, filename)
    if os.path.exists(path) and _md5(path) == md5:
        return path
    if not download:
        raise FileNotFoundError(f"{path} not found; pass download=True")
    last: Optional[Exception] = None
    for url in urls:
        try:
            _download(url, path, md5)
            return path
        except Exception as e:  # noqa: BLE001 - try the next mirror
            last = e
    raise RuntimeError(f"could not download {filename}: {last}")


class CIFAR10(Dataset):
    """CIFAR-10: 50k training / 10k test colour images (32x32) in 10 classes.

    Uses the *binary* distribution (no pickled Python objects are ever loaded).
    Images are returned as float32 ``(3, 32, 32)`` arrays in ``[0, 1]`` (``transform``
    is applied after scaling); the archive is downloaded once into ``root`` and
    verified with its MD5 checksum.
    """

    urls = ["https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"]
    archive = "cifar-10-binary.tar.gz"
    md5 = "c32a1d4ab5d03f1284b67883e8d87530"
    classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    _train = [f"cifar-10-batches-bin/data_batch_{i}.bin" for i in range(1, 6)]
    _test = ["cifar-10-batches-bin/test_batch.bin"]

    def __init__(self, root: Optional[str] = None, train: bool = True, download: bool = True,
                 transform: Optional[Callable] = None) -> None:
        import tarfile

        self.root = os.path.join(root or default_data_home(), "CIFAR10")
        self.train, self.transform = train, transform
        members = self._train if train else self._test
        cache = os.path.join(self.root, "train.npz" if train else "test.npz")
        if not os.path.exists(cache):
            path = _fetch_archive(self.root, self.urls, self.archive, self.md5, download)
            chunks = []
            with tarfile.open(path, "r:gz") as tf:
                for name in members:  # read by exact name: nothing else in the archive is touched
                    f = tf.extractfile(name)
                    if f is None:
                        raise RuntimeError(f"{self.archive} has no member {name}")
                    chunks.append(np.frombuffer(f.read(), dtype=np.uint8).reshape(-1, 3073))
            raw = np.concatenate(chunks)
            np.savez(cache, images=raw[:, 1:].reshape(-1, 3, 32, 32), labels=raw[:, 0].astype(np.int64))
        with np.load(cache, allow_pickle=False) as z:
            self.images, self.labels = z["images"], z["labels"]

    def __len__(self) -> int:
        return len(self.labels)

    def _prep(self, imgs: np.ndarray) -> np.ndarray:
        out = imgs.astype(np.float32) / 255.0
        return self.transform(out) if self.transform is not None else out

    def __getitem__(self, i: int) -> tuple[np.ndarray, int]:
        return self._prep(self.images[i]), int(self.labels[i])

    def __getitems__(self, idx: Any) -> tuple[np.ndarray, np.ndarray]:
        idx = np.asarray(idx)
        return self._prep(self.images[idx]), self.labels[idx]

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """All images ``(N, 3, 32, 32)`` float32 in [0, 1] and labels ``(N,)``."""
        return self.images.astype(np.float32) / 255.0, self.labels


class IMDB(Dataset):
    """IMDB movie reviews for binary sentiment classification (25k train / 25k test).

    Items are ``(text, label)`` with label 1 = positive; pass ``tokenizer`` (anything
    with ``encode(str) -> list[int]``) to get token ids instead of text, and
    ``max_length`` to truncate them. On first use the reviews are extracted from the
    MD5-verified archive into a compact ``.jsonl`` cache (in a fixed, sorted order).
    """

    urls = ["https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"]
    archive = "aclImdb_v1.tar.gz"
    md5 = "7c2ac02c03563afcf9b574c7e56c153a"

    def __init__(self, root: Optional[str] = None, train: bool = True, download: bool = True,
                 tokenizer: Any = None, max_length: Optional[int] = None) -> None:
        import json

        self.root = os.path.join(root or default_data_home(), "IMDB")
        self.train, self.tokenizer, self.max_length = train, tokenizer, max_length
        split = "train" if train else "test"
        cache = os.path.join(self.root, f"{split}.jsonl")
        if not os.path.exists(cache):
            self._build_cache(_fetch_archive(self.root, self.urls, self.archive, self.md5, download))
        self.texts, labels = [], []
        with open(cache, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                self.texts.append(rec["text"])
                labels.append(rec["label"])
        self.labels = np.asarray(labels, dtype=np.int64)

    def _build_cache(self, archive: str) -> None:
        import json
        import re
        import tarfile

        pattern = re.compile(r"^aclImdb/(train|test)/(pos|neg)/\d+_\d+\.txt$")
        found: dict[str, list] = {"train": [], "test": []}
        with tarfile.open(archive, "r:gz") as tf:
            for member in tf:
                m = pattern.match(member.name)
                if m is None or not member.isfile():
                    continue
                text = tf.extractfile(member).read().decode("utf-8")  # type: ignore[union-attr]
                found[m.group(1)].append((member.name, text, int(m.group(2) == "pos")))
        for split, items in found.items():
            if not items:
                raise RuntimeError(f"{self.archive} contains no {split} reviews")
            tmp = os.path.join(self.root, f"{split}.jsonl.part")
            with open(tmp, "w", encoding="utf-8") as f:
                for _, text, label in sorted(items):
                    f.write(json.dumps({"text": text, "label": label}) + "\n")
            os.replace(tmp, os.path.join(self.root, f"{split}.jsonl"))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> tuple[Any, int]:
        text = self.texts[i]
        if self.tokenizer is None:
            return text, int(self.labels[i])
        ids = self.tokenizer.encode(text)
        if self.max_length is not None:
            ids = ids[: self.max_length]
        return np.asarray(ids, dtype=np.int64), int(self.labels[i])
