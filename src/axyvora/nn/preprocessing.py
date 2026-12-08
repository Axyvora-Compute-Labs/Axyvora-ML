"""Preprocessing layers in the style of Keras: feature preparation that lives inside the model.

::

    norm = nn.preprocessing.Normalization()
    norm.adapt(train_features)                  # learns mean and variance (streams over batches too)
    model = nn.Sequential(norm, nn.Linear(8, 1))

    vec = nn.preprocessing.TextVectorization(max_tokens=20_000, output_sequence_length=64)
    vec.adapt(train_texts)                      # builds the vocabulary
    ids = vec(["the movie was great", "boring"])            # (2, 64) int64 Tensor

Numeric layers are ordinary modules: they train, save (``state_dict``) and export with the model.
That covers ``Normalization``, ``Rescaling``, ``Discretization``, ``CategoryEncoding`` and the image
layers. The lookup and text layers (``StringLookup``, ``IntegerLookup``, ``Hashing``,
``TextVectorization``) turn Python strings or integers into ids. Strings are not tensors, so
these layers run in the input pipeline (``Pipeline.map(vec)``) or before the model, and they are
not part of exported graphs. Their vocabularies round-trip through ``get_config()`` /
``from_config()``.

Image layers take ``(N, C, H, W)`` or ``(C, H, W)`` batches (channels first, as everywhere in
Axyvora). Random augmentation layers act only in training mode and pass inputs through in eval
mode. ``RandomCrop`` is the exception: it centre-crops in eval mode, so the output size is the
same in both modes.
"""

from __future__ import annotations

import collections
import hashlib
import re
import string
from typing import Any, Callable, Iterable, Optional, Sequence, Union

import numpy as np

from .._state import RNG
from .._tensor import Tensor, _make
from .modules.module import Module

__all__ = [
    "Normalization", "Rescaling", "Discretization", "CategoryEncoding", "Hashing", "StringLookup", "IntegerLookup",
    "TextVectorization", "Resizing", "CenterCrop", "RandomFlip", "RandomCrop", "RandomTranslation",
    "RandomRotation", "RandomZoom", "RandomContrast", "RandomBrightness",
]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _array(x: Any) -> np.ndarray:
    if isinstance(x, Tensor):
        return x.numpy()
    return np.asarray(x)


def _batches(data: Any) -> Iterable[np.ndarray]:
    """``data`` as a stream of sample batches (first axis = samples).

    Accepts one array or Tensor, a list of values (one sample each), a list of rows (one sample
    per row, rows may differ in length), a list of arrays, or any iterable of batches such as a
    ``Pipeline`` or ``DataLoader`` (from ``(x, y)`` batches only ``x`` is used).
    """
    if isinstance(data, (np.ndarray, Tensor)):
        yield _array(data)
        return
    if isinstance(data, (str, bytes)):
        yield np.asarray([data], dtype=object)
        return
    if isinstance(data, (list, tuple)):
        if not data:
            return
        first = data[0]
        if isinstance(first, (list, tuple)):  # rows of items
            for row in data:
                yield np.asarray(list(row), dtype=object if row and isinstance(row[0], (str, bytes)) else None)[None]
            return
        if not isinstance(first, (np.ndarray, Tensor)):  # one value per sample
            yield np.asarray(data, dtype=object if isinstance(first, (str, bytes)) else None)
            return
        for b in data:
            yield _array(b)
        return
    for batch in data:
        if isinstance(batch, (tuple, list)) and batch and isinstance(batch[0], (np.ndarray, Tensor, list)):
            batch = batch[0]
        if isinstance(batch, (str, bytes)):
            yield np.asarray([batch], dtype=object)
        elif isinstance(batch, list):
            yield np.asarray(batch, dtype=object if batch and isinstance(batch[0], (str, bytes)) else None)
        else:
            yield _array(batch)


def _encode(ids: np.ndarray, depth: int, mode: str, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """``one_hot`` adds a dimension; ``multi_hot``/``count``/``tf_idf`` reduce the last one."""
    if ids.size and (ids.min() < 0 or ids.max() >= depth):
        raise ValueError(f"ids must be in [0, {depth}), got values in [{ids.min()}, {ids.max()}]")
    if mode == "one_hot":
        out = np.zeros(ids.shape + (depth,), dtype=np.float32)
        np.put_along_axis(out, ids[..., None].astype(np.int64), 1.0, axis=-1)
        return out
    batch = ids.reshape(1, -1) if ids.ndim <= 1 else ids.reshape(-1, ids.shape[-1])
    out = np.zeros((batch.shape[0], depth), dtype=np.float32)
    rows = np.repeat(np.arange(batch.shape[0]), batch.shape[1])
    np.add.at(out, (rows, batch.ravel()), 1.0)
    if mode == "multi_hot":
        np.minimum(out, 1.0, out=out)
    elif mode == "tf_idf":
        out *= weights[None, :]
    elif mode != "count":
        raise ValueError(f"unknown output_mode {mode!r}")
    if ids.ndim <= 1:
        return out[0] if ids.ndim == 1 and mode != "one_hot" else out
    return out.reshape(ids.shape[:-1] + (depth,))


_U64 = np.uint64


def _mix64(x: np.ndarray) -> np.ndarray:
    """SplitMix64 finaliser: a fast, well-mixed integer hash (vectorised)."""
    with np.errstate(over="ignore"):
        z = x.astype(_U64) + _U64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> _U64(30))) * _U64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> _U64(27))) * _U64(0x94D049BB133111EB)
        return z ^ (z >> _U64(31))


def _hash_values(values: np.ndarray, salt: int) -> np.ndarray:
    """Stable 64-bit hashes (the same in every process, unlike Python's ``hash``)."""
    flat = values.ravel()
    if flat.dtype.kind in "iub":
        return _mix64(flat.astype(np.int64).view(np.uint64) ^ _U64(salt)).reshape(values.shape)
    key = int(salt).to_bytes(8, "little")
    out = np.empty(flat.shape, dtype=_U64)
    for i, v in enumerate(flat):
        b = v if isinstance(v, bytes) else str(v).encode("utf-8")
        out[i] = int.from_bytes(hashlib.blake2b(b, digest_size=8, key=key).digest(), "little")
    return out.reshape(values.shape)


class _Rng:
    """Per-layer randomness: a private seeded generator, or the global one (follows ``ax.manual_seed``)."""

    def __init__(self, seed: Optional[int]) -> None:
        self.seed = seed
        self._gen = np.random.default_rng(seed) if seed is not None else None

    @property
    def gen(self) -> np.random.Generator:
        return self._gen if self._gen is not None else RNG.generator


def _images(x: Any) -> tuple[Tensor, bool]:
    t = x if isinstance(x, Tensor) else _make(np.asarray(x))
    if t.ndim == 3:
        return t.reshape((1,) + tuple(t.shape)), True
    if t.ndim != 4:
        raise ValueError(f"image layers take (N, C, H, W) or (C, H, W) inputs, got shape {tuple(t.shape)}")
    return t, False


def _unbatch(t: Tensor, single: bool) -> Tensor:
    return t.reshape(tuple(t.shape[1:])) if single else t


# --------------------------------------------------------------------------- #
# numeric layers
# --------------------------------------------------------------------------- #
class Normalization(Module):
    """``(x - mean) / sqrt(variance)`` per feature, with statistics from :meth:`adapt` or given directly.

    ``axis`` lists the axes that keep their own statistics (default ``-1``: one mean per
    feature). ``None`` uses one mean and variance for everything. ``invert=True`` maps normalised
    values back.
    """

    def __init__(self, axis: Optional[Union[int, Sequence[int]]] = -1, mean: Any = None, variance: Any = None,
                 invert: bool = False, epsilon: float = 1e-7) -> None:
        super().__init__()
        self.axis = () if axis is None else ((int(axis),) if isinstance(axis, (int, np.integer)) else
                                             tuple(int(a) for a in axis))
        self.invert = bool(invert)
        self.epsilon = float(epsilon)
        self.register_buffer("mean", None)
        self.register_buffer("variance", None)
        self.register_buffer("count", None)
        if (mean is None) != (variance is None):
            raise ValueError("pass both mean and variance, or neither")
        if mean is not None:
            self.mean = _make(np.asarray(_array(mean), dtype=np.float32))
            self.variance = _make(np.asarray(_array(variance), dtype=np.float32))

    def _kept(self, ndim: int) -> tuple:
        return tuple(sorted(a % ndim for a in self.axis))

    def adapt(self, data: Any) -> "Normalization":
        """Compute mean and variance from an array or an iterable of batches (streamed, exact)."""
        n = 0
        mean = m2 = None
        for arr in _batches(data):
            a = arr.astype(np.float64)
            kept = self._kept(a.ndim)
            reduce = tuple(i for i in range(a.ndim) if i not in kept)
            bn = int(np.prod([a.shape[i] for i in reduce], dtype=np.int64)) if reduce else 1
            if bn == 0:
                continue
            bmean = a.mean(axis=reduce)
            bm2 = ((a - a.mean(axis=reduce, keepdims=True)) ** 2).sum(axis=reduce)
            if mean is None:
                n, mean, m2 = bn, bmean, bm2
            else:  # Chan et al. parallel update
                delta = bmean - mean
                total = n + bn
                mean = mean + delta * bn / total
                m2 = m2 + bm2 + delta ** 2 * n * bn / total
                n = total
        if mean is None:
            raise ValueError("adapt() got no data")
        self.mean = _make(np.asarray(mean, dtype=np.float32))
        self.variance = _make(np.asarray(m2 / n, dtype=np.float32))
        self.count = _make(np.asarray(n, dtype=np.int64))
        return self

    def forward(self, x: Any) -> Tensor:
        if self.mean is None:
            raise RuntimeError("Normalization has no statistics: call adapt(data) or pass mean= and variance=")
        t = x if isinstance(x, Tensor) else _make(np.asarray(x, dtype=np.float32))
        if t.dtype.kind != "f":
            t = t.astype(np.float32)
        shape = [1] * t.ndim
        if self.mean.ndim:
            for a, size in zip(self._kept(t.ndim), self.mean.shape):
                shape[a] = size
        mean = _make(self.mean.numpy().reshape(shape).astype(t.dtype))
        std = _make(np.maximum(np.sqrt(self.variance.numpy()), self.epsilon).reshape(shape).astype(t.dtype))
        if self.invert:
            return t * std + mean
        return (t - mean) / std

    def extra_repr(self) -> str:
        return f"axis={self.axis or None}, adapted={self.mean is not None}"


class Rescaling(Module):
    """``x * scale + offset`` (``Rescaling(1 / 255)`` maps pixels to [0, 1])."""

    def __init__(self, scale: float, offset: float = 0.0) -> None:
        super().__init__()
        self.scale, self.offset = float(scale), float(offset)

    def forward(self, x: Any) -> Tensor:
        t = x if isinstance(x, Tensor) else _make(np.asarray(x, dtype=np.float32))
        if t.dtype.kind != "f":
            t = t.astype(np.float32)
        return t * self.scale + self.offset if self.offset else t * self.scale

    def extra_repr(self) -> str:
        return f"scale={self.scale}, offset={self.offset}"


class Discretization(Module):
    """Bucket numbers by boundaries: ``[0, 1, 2]`` gives buckets ``x<0``, ``0<=x<1``, ``1<=x<2``, ``x>=2``.

    Pass ``bin_boundaries``, or ``num_bins`` and call :meth:`adapt` to place them at quantiles.
    ``output_mode="one_hot"`` returns float one-hot vectors instead of int64 bucket ids.
    """

    def __init__(self, bin_boundaries: Optional[Sequence[float]] = None, num_bins: Optional[int] = None,
                 output_mode: str = "int") -> None:
        super().__init__()
        if output_mode not in ("int", "one_hot"):
            raise ValueError("output_mode must be 'int' or 'one_hot'")
        if bin_boundaries is None and num_bins is None:
            raise ValueError("pass bin_boundaries or num_bins")
        self.output_mode = output_mode
        self.num_bins = int(num_bins) if num_bins is not None else len(bin_boundaries) + 1
        self.register_buffer("boundaries", None if bin_boundaries is None else
                             _make(np.asarray(sorted(bin_boundaries), dtype=np.float64)))

    def adapt(self, data: Any) -> "Discretization":
        values = np.concatenate([a.astype(np.float64).ravel() for a in _batches(data)])
        if not values.size:
            raise ValueError("adapt() got no data")
        qs = np.quantile(values, np.arange(1, self.num_bins) / self.num_bins)
        self.boundaries = _make(np.unique(qs))
        return self

    def forward(self, x: Any) -> Tensor:
        if self.boundaries is None:
            raise RuntimeError("Discretization has no boundaries: call adapt(data) or pass bin_boundaries=")
        ids = np.digitize(_array(x), self.boundaries.numpy()).astype(np.int64)
        if self.output_mode == "one_hot":
            return _make(_encode(ids, self.num_bins, "one_hot"))
        return _make(ids)


class CategoryEncoding(Module):
    """Integer ids to vectors: ``one_hot`` (adds a dimension), ``multi_hot`` or ``count`` (over the last one)."""

    def __init__(self, num_tokens: int, output_mode: str = "multi_hot") -> None:
        super().__init__()
        if output_mode not in ("one_hot", "multi_hot", "count"):
            raise ValueError("output_mode must be 'one_hot', 'multi_hot' or 'count'")
        self.num_tokens, self.output_mode = int(num_tokens), output_mode

    def forward(self, x: Any) -> Tensor:
        return _make(_encode(_array(x).astype(np.int64), self.num_tokens, self.output_mode))

    def extra_repr(self) -> str:
        return f"num_tokens={self.num_tokens}, output_mode={self.output_mode!r}"


class Hashing(Module):
    """Hash strings or integers into ``num_bins`` buckets (the hashing trick for huge vocabularies).

    The hash is stable across processes and machines. ``mask_value`` maps to bucket 0, and the
    other values then use buckets ``1 .. num_bins - 1``. ``salt`` changes the hash function.
    """

    def __init__(self, num_bins: int, mask_value: Any = None, salt: Optional[int] = None,
                 output_mode: str = "int") -> None:
        super().__init__()
        if num_bins < 1 or (mask_value is not None and num_bins < 2):
            raise ValueError("num_bins must be >= 1 (>= 2 with a mask_value)")
        if output_mode not in ("int", "one_hot", "multi_hot", "count"):
            raise ValueError("output_mode must be 'int', 'one_hot', 'multi_hot' or 'count'")
        self.num_bins, self.mask_value, self.salt, self.output_mode = int(num_bins), mask_value, int(salt or 0), \
            output_mode

    def forward(self, x: Any) -> Tensor:
        values = _array(x) if not isinstance(x, (list, tuple)) else np.asarray(x, dtype=object)
        h = _hash_values(values, self.salt)
        if self.mask_value is None:
            ids = (h % _U64(self.num_bins)).astype(np.int64)
        else:
            ids = (h % _U64(self.num_bins - 1)).astype(np.int64) + 1
            ids[values == self.mask_value] = 0
        if self.output_mode != "int":
            return _make(_encode(ids, self.num_bins, self.output_mode))
        return _make(ids)


# --------------------------------------------------------------------------- #
# lookups
# --------------------------------------------------------------------------- #
class _Lookup(Module):
    _kind = "string"

    def __init__(self, max_tokens: Optional[int], num_oov_indices: int, mask_token: Any, oov_token: Any,
                 vocabulary: Optional[Sequence[Any]], output_mode: str, invert: bool,
                 idf_weights: Optional[Sequence[float]]) -> None:
        super().__init__()
        if output_mode not in ("int", "one_hot", "multi_hot", "count", "tf_idf"):
            raise ValueError("output_mode must be 'int', 'one_hot', 'multi_hot', 'count' or 'tf_idf'")
        if invert and output_mode != "int":
            raise ValueError("invert=True needs output_mode='int'")
        if num_oov_indices < 0:
            raise ValueError("num_oov_indices must be >= 0")
        self.max_tokens = max_tokens
        self.num_oov_indices = int(num_oov_indices)
        self.mask_token = mask_token
        self.oov_token = oov_token
        self.output_mode = output_mode
        self.invert = bool(invert)
        self._vocab: list = []
        self._index: dict = {}
        self._idf: Optional[np.ndarray] = None
        if vocabulary is not None:
            self.set_vocabulary(vocabulary, idf_weights)

    @property
    def _offset(self) -> int:
        return (1 if self.mask_token is not None else 0) + self.num_oov_indices

    def set_vocabulary(self, vocabulary: Sequence[Any], idf_weights: Optional[Sequence[float]] = None) -> None:
        vocab = [self._norm(v) for v in vocabulary]
        specials = self._specials()
        vocab = [v for v in vocab if v not in specials]  # specials are implicit
        if len(set(vocab)) != len(vocab):
            raise ValueError("the vocabulary has duplicate entries")
        self._vocab = vocab
        self._index = {v: i + self._offset for i, v in enumerate(vocab)}
        if idf_weights is not None:
            w = np.asarray(idf_weights, dtype=np.float32)
            if len(w) == len(vocab):
                w = np.concatenate([np.full(self._offset, w.mean() if w.size else 0.0, np.float32), w])
            if len(w) != self.vocabulary_size():
                raise ValueError("idf_weights must have one weight per vocabulary entry")
            self._idf = w
        elif self.output_mode == "tf_idf":
            self._idf = None

    def _specials(self) -> set:
        """The OOV and mask tokens: always implicit, never vocabulary entries."""
        out = {self._norm(self.oov_token)}
        if self.mask_token is not None:
            out.add(self._norm(self.mask_token))
        return out

    def _norm(self, v: Any) -> Any:
        if self._kind == "string":
            return v.decode("utf-8") if isinstance(v, bytes) else str(v)
        return int(v)

    def adapt(self, data: Any) -> "_Lookup":
        """Build the vocabulary from data, most frequent first (ties in sorted order)."""
        counts: collections.Counter = collections.Counter()
        docs: collections.Counter = collections.Counter()
        n_docs = 0
        for arr in _batches(data):
            a = np.asarray(arr)
            rows = a.reshape(a.shape[0], -1) if a.ndim > 1 else a.reshape(-1, 1)
            for row in rows:
                tokens = [self._norm(v) for v in row]
                counts.update(tokens)
                docs.update(set(tokens))
                n_docs += 1
        specials = self._specials()
        ranked = [t for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if t not in specials]
        if self.max_tokens is not None:
            ranked = ranked[:max(0, int(self.max_tokens) - self._offset)]
        idf = None
        if self.output_mode == "tf_idf":
            idf = np.log1p(n_docs / (1.0 + np.asarray([docs[t] for t in ranked], dtype=np.float64)))
        self.set_vocabulary(ranked, idf)
        return self

    def get_vocabulary(self, include_special_tokens: bool = True) -> list:
        if not include_special_tokens:
            return list(self._vocab)
        head = ([self.mask_token] if self.mask_token is not None else []) + [self.oov_token] * self.num_oov_indices
        return head + list(self._vocab)

    def vocabulary_size(self) -> int:
        return self._offset + len(self._vocab)

    def _ids(self, values: np.ndarray) -> np.ndarray:
        flat = values.ravel()
        out = np.empty(flat.shape, dtype=np.int64)
        oov_start = 1 if self.mask_token is not None else 0
        mask = self._norm(self.mask_token) if self.mask_token is not None else None
        missing = []
        for i, v in enumerate(flat):
            key = self._norm(v)
            if mask is not None and key == mask:
                out[i] = 0
                continue
            idx = self._index.get(key)
            if idx is None:
                missing.append(i)
            else:
                out[i] = idx
        if missing:
            if self.num_oov_indices == 0:
                raise ValueError(f"value {flat[missing[0]]!r} is not in the vocabulary and num_oov_indices=0")
            if self.num_oov_indices == 1:
                out[missing] = oov_start
            else:
                h = _hash_values(np.asarray([flat[i] for i in missing], dtype=object if self._kind == "string"
                                            else np.int64), 0)
                out[missing] = oov_start + (h % _U64(self.num_oov_indices)).astype(np.int64)
        return out.reshape(values.shape)

    def forward(self, x: Any) -> Any:
        if self.invert:
            ids = _array(x).astype(np.int64)
            vocab = np.asarray(self.get_vocabulary(), dtype=object)
            if ids.size and (ids.min() < 0 or ids.max() >= len(vocab)):
                raise ValueError(f"ids must be in [0, {len(vocab)})")
            out = vocab[ids]
            return out if self._kind == "string" else _make(out.astype(np.int64))
        values = _array(x) if not isinstance(x, (list, tuple)) else np.asarray(x, dtype=object)
        ids = self._ids(values)
        if self.output_mode == "int":
            return _make(ids)
        if self.output_mode == "tf_idf" and self._idf is None:
            raise RuntimeError("tf_idf needs idf weights: call adapt() or set_vocabulary(vocab, idf_weights)")
        return _make(_encode(ids, self.vocabulary_size(), self.output_mode, self._idf))

    def get_config(self) -> dict:
        """JSON-serialisable settings and vocabulary; rebuild with ``from_config``."""
        cfg = {"max_tokens": self.max_tokens, "num_oov_indices": self.num_oov_indices, "mask_token": self.mask_token,
               "oov_token": self.oov_token, "vocabulary": list(self._vocab), "output_mode": self.output_mode,
               "invert": self.invert}
        if self._idf is not None:
            cfg["idf_weights"] = self._idf[self._offset:].tolist()
        return cfg

    @classmethod
    def from_config(cls, config: dict) -> "_Lookup":
        return cls(**config)

    def extra_repr(self) -> str:
        return f"vocabulary_size={self.vocabulary_size()}, output_mode={self.output_mode!r}"


class StringLookup(_Lookup):
    """Strings to integer ids (and back with ``invert=True``).

    Layout of the ids: ``mask_token`` (if set) is 0, then ``num_oov_indices`` out-of-vocabulary
    buckets, then the vocabulary. With several OOV buckets, unknown strings are hashed among
    them.
    """

    _kind = "string"

    def __init__(self, max_tokens: Optional[int] = None, num_oov_indices: int = 1, mask_token: Optional[str] = None,
                 oov_token: str = "[UNK]", vocabulary: Optional[Sequence[str]] = None, output_mode: str = "int",
                 invert: bool = False, idf_weights: Optional[Sequence[float]] = None) -> None:
        super().__init__(max_tokens, num_oov_indices, mask_token, oov_token, vocabulary, output_mode, invert,
                         idf_weights)


class IntegerLookup(_Lookup):
    """Arbitrary integer values (user ids, product codes) to contiguous ids, like :class:`StringLookup`."""

    _kind = "int"

    def __init__(self, max_tokens: Optional[int] = None, num_oov_indices: int = 1, mask_token: Optional[int] = None,
                 oov_token: int = -1, vocabulary: Optional[Sequence[int]] = None, output_mode: str = "int",
                 invert: bool = False, idf_weights: Optional[Sequence[float]] = None) -> None:
        super().__init__(max_tokens, num_oov_indices, mask_token, oov_token, vocabulary, output_mode, invert,
                         idf_weights)


# --------------------------------------------------------------------------- #
# text
# --------------------------------------------------------------------------- #
_PUNCTUATION = re.compile("[" + re.escape(string.punctuation) + "]")


class TextVectorization(Module):
    """Raw strings to token ids (``output_mode="int"``) or bag-of-words vectors.

    Steps: ``standardize`` (default lower-case and strip punctuation; a callable or ``None``), then
    ``split`` (``"whitespace"``, ``"character"``, a callable or ``None``), then ``ngrams`` (an int
    ``n`` for 1..n-grams, or a tuple of sizes). Finally the tokens are looked up in the
    vocabulary learnt by :meth:`adapt`.

    ``int`` output reserves 0 for padding and 1 for unknown tokens. Rows are padded or truncated
    to ``output_sequence_length``, or to the longest row. ``ragged=True`` returns a
    :class:`~axyvora.ragged.RaggedTensor` without padding. ``multi_hot``, ``count`` and
    ``tf_idf`` return ``(batch, vocabulary_size)`` float32 vectors, where index 0 is unknown
    tokens.
    """

    def __init__(self, max_tokens: Optional[int] = None,
                 standardize: Union[str, Callable[[str], str], None] = "lower_and_strip_punctuation",
                 split: Union[str, Callable[[str], list], None] = "whitespace",
                 ngrams: Union[int, Sequence[int], None] = None, output_mode: str = "int",
                 output_sequence_length: Optional[int] = None, pad_to_max_tokens: bool = False,
                 vocabulary: Optional[Sequence[str]] = None, idf_weights: Optional[Sequence[float]] = None,
                 ragged: bool = False) -> None:
        super().__init__()
        if output_mode not in ("int", "multi_hot", "count", "tf_idf"):
            raise ValueError("output_mode must be 'int', 'multi_hot', 'count' or 'tf_idf'")
        if ragged and output_mode != "int":
            raise ValueError("ragged=True needs output_mode='int'")
        if output_sequence_length is not None and output_mode != "int":
            raise ValueError("output_sequence_length only applies to output_mode='int'")
        self.max_tokens = max_tokens
        self.standardize = standardize
        self.split = split
        self.ngrams = ngrams
        self.output_mode = output_mode
        self.output_sequence_length = output_sequence_length
        self.pad_to_max_tokens = bool(pad_to_max_tokens)
        self.ragged = bool(ragged)
        self.lookup = StringLookup(max_tokens=max_tokens, num_oov_indices=1,
                                   mask_token="" if output_mode == "int" else None,
                                   output_mode="int", vocabulary=None)
        self._idf: Optional[np.ndarray] = None
        if vocabulary is not None:
            self.set_vocabulary(vocabulary, idf_weights)

    # -- text to tokens ---------------------------------------------------- #
    def _standardize(self, text: str) -> str:
        s = self.standardize
        if s is None:
            return text
        if callable(s):
            return s(text)
        if s == "lower_and_strip_punctuation":
            return _PUNCTUATION.sub("", text.lower())
        if s == "lower":
            return text.lower()
        if s == "strip_punctuation":
            return _PUNCTUATION.sub("", text)
        raise ValueError(f"unknown standardize {s!r}")

    def _split(self, text: str) -> list:
        s = self.split
        if s is None:
            return [text]
        if callable(s):
            return list(s(text))
        if s == "whitespace":
            return text.split()
        if s == "character":
            return [c for c in text if not c.isspace()]
        raise ValueError(f"unknown split {s!r}")

    def _grams(self, tokens: list) -> list:
        if not self.ngrams:
            return tokens
        sizes = range(1, int(self.ngrams) + 1) if isinstance(self.ngrams, (int, np.integer)) else self.ngrams
        out: list = []
        for n in sizes:
            out += [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
        return out

    def tokenize(self, text: Any) -> list:
        """The tokens of one string, after standardisation, splitting and n-grams."""
        t = text.decode("utf-8") if isinstance(text, bytes) else str(text)
        return self._grams(self._split(self._standardize(t)))

    # -- vocabulary -------------------------------------------------------- #
    def adapt(self, data: Any) -> "TextVectorization":
        """Learn the vocabulary (most frequent tokens first) and, for ``tf_idf``, the idf weights."""
        counts: collections.Counter = collections.Counter()
        docs: collections.Counter = collections.Counter()
        n_docs = 0
        for arr in _batches(data):
            for text in np.asarray(arr, dtype=object).ravel():
                tokens = self.tokenize(text)
                counts.update(tokens)
                docs.update(set(tokens))
                n_docs += 1
        reserved = 2 if self.output_mode == "int" else 1  # padding (int mode) and [UNK]
        ranked = [t for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if t not in ("", "[UNK]")]
        if self.max_tokens is not None:
            ranked = ranked[:max(0, int(self.max_tokens) - reserved)]
        idf = None
        if self.output_mode == "tf_idf":
            idf = np.log1p(n_docs / (1.0 + np.asarray([docs[t] for t in ranked], dtype=np.float64)))
        self.set_vocabulary(ranked, idf)
        return self

    def set_vocabulary(self, vocabulary: Sequence[str], idf_weights: Optional[Sequence[float]] = None) -> None:
        vocab = [v for v in vocabulary if v not in ("", "[UNK]")]
        self.lookup.set_vocabulary(vocab)
        if self.output_mode == "tf_idf":
            if idf_weights is None:
                raise ValueError("tf_idf needs idf_weights (one per vocabulary token)")
            w = np.asarray(idf_weights, dtype=np.float32)
            if len(w) != len(vocab):
                raise ValueError("idf_weights must have one weight per vocabulary token")
            self._idf = np.concatenate([[w.mean() if w.size else 0.0], w]).astype(np.float32)  # [UNK] gets the mean

    def get_vocabulary(self, include_special_tokens: bool = True) -> list:
        return self.lookup.get_vocabulary(include_special_tokens)

    def vocabulary_size(self) -> int:
        return self.lookup.vocabulary_size()

    # -- call -------------------------------------------------------------- #
    def forward(self, texts: Any) -> Any:
        if isinstance(texts, (str, bytes)):
            texts = [texts]
        items = list(np.asarray(texts, dtype=object).ravel()) if not isinstance(texts, list) else texts
        rows = []
        for t in items:
            tokens = self.tokenize(t)
            rows.append(self.lookup._ids(np.asarray(tokens, dtype=object)) if tokens else np.zeros(0, np.int64))
        if self.output_mode == "int":
            if self.ragged:
                from ..ragged import RaggedTensor

                lengths = [len(r) for r in rows]
                values = np.concatenate(rows) if rows else np.zeros(0, np.int64)
                return RaggedTensor.from_row_lengths(values.astype(np.int64), lengths)
            width = self.output_sequence_length or max((len(r) for r in rows), default=0)
            out = np.zeros((len(rows), width), dtype=np.int64)
            for i, r in enumerate(rows):
                out[i, :min(len(r), width)] = r[:width]
            return _make(out)
        depth = self.vocabulary_size()
        size = max(depth, int(self.max_tokens)) if self.pad_to_max_tokens and self.max_tokens else depth
        out = np.zeros((len(rows), size), dtype=np.float32)
        for i, r in enumerate(rows):
            if r.size:
                np.add.at(out[i], r, 1.0)
        if self.output_mode == "multi_hot":
            np.minimum(out, 1.0, out=out)
        elif self.output_mode == "tf_idf":
            if self._idf is None:
                raise RuntimeError("tf_idf needs idf weights: call adapt() or set_vocabulary(vocab, idf_weights)")
            out[:, :depth] *= self._idf[None, :]
        return _make(out)

    def get_config(self) -> dict:
        if callable(self.standardize) or callable(self.split):
            raise ValueError("get_config() cannot serialise callable standardize/split functions")
        cfg = {"max_tokens": self.max_tokens, "standardize": self.standardize, "split": self.split,
               "ngrams": list(self.ngrams) if isinstance(self.ngrams, (list, tuple)) else self.ngrams,
               "output_mode": self.output_mode, "output_sequence_length": self.output_sequence_length,
               "pad_to_max_tokens": self.pad_to_max_tokens, "ragged": self.ragged,
               "vocabulary": self.get_vocabulary(include_special_tokens=False)}
        if self._idf is not None:
            cfg["idf_weights"] = self._idf[1:].tolist()
        return cfg

    @classmethod
    def from_config(cls, config: dict) -> "TextVectorization":
        return cls(**config)

    def extra_repr(self) -> str:
        return f"vocabulary_size={self.vocabulary_size()}, output_mode={self.output_mode!r}"


# --------------------------------------------------------------------------- #
# images (N, C, H, W)
# --------------------------------------------------------------------------- #
class Resizing(Module):
    """Resize images to ``(height, width)`` with ``bilinear`` or ``nearest`` sampling."""

    def __init__(self, height: int, width: int, interpolation: str = "bilinear") -> None:
        super().__init__()
        if interpolation not in ("bilinear", "nearest"):
            raise ValueError("interpolation must be 'bilinear' or 'nearest'")
        self.size, self.interpolation = (int(height), int(width)), interpolation

    def forward(self, x: Any) -> Tensor:
        from . import functional as F

        t, single = _images(x)
        if t.dtype.kind != "f":
            t = t.astype(np.float32)
        return _unbatch(F.interpolate(t, size=self.size, mode=self.interpolation), single)


class CenterCrop(Module):
    """Crop the central ``(height, width)`` window."""

    def __init__(self, height: int, width: int) -> None:
        super().__init__()
        self.size = (int(height), int(width))

    def forward(self, x: Any) -> Tensor:
        t, single = _images(x)
        h, w = t.shape[2:]
        ch, cw = self.size
        if ch > h or cw > w:
            raise ValueError(f"cannot crop {(h, w)} images to {self.size}")
        top, left = (h - ch) // 2, (w - cw) // 2
        return _unbatch(t[:, :, top:top + ch, left:left + cw], single)


class _RandomImage(Module):
    def __init__(self, seed: Optional[int]) -> None:
        super().__init__()
        self._rng = _Rng(seed)

    def forward(self, x: Any) -> Tensor:
        t, single = _images(x)
        if not self.training:
            return _unbatch(t, single)
        return _unbatch(self._augment(t, self._rng.gen), single)

    def _augment(self, t: Tensor, rng: np.random.Generator) -> Tensor:  # pragma: no cover - abstract
        raise NotImplementedError


class RandomFlip(_RandomImage):
    """Flip each image with probability 1/2: ``"horizontal"``, ``"vertical"`` or ``"horizontal_and_vertical"``."""

    def __init__(self, mode: str = "horizontal_and_vertical", seed: Optional[int] = None) -> None:
        super().__init__(seed)
        if mode not in ("horizontal", "vertical", "horizontal_and_vertical"):
            raise ValueError("mode must be 'horizontal', 'vertical' or 'horizontal_and_vertical'")
        self.mode = mode

    def _augment(self, t: Tensor, rng: np.random.Generator) -> Tensor:
        n, _, h, w = t.shape
        rows = np.broadcast_to(np.arange(h)[None, :], (n, h)).copy()
        cols = np.broadcast_to(np.arange(w)[None, :], (n, w)).copy()
        if "vertical" in self.mode:
            flip = rng.random(n) < 0.5
            rows[flip] = rows[flip, ::-1]
        if "horizontal" in self.mode:
            flip = rng.random(n) < 0.5
            cols[flip] = cols[flip, ::-1]
        return _gather_rows_cols(t, rows, cols)


class RandomCrop(_RandomImage):
    """Crop a random ``(height, width)`` window from each image (centre crop in eval mode)."""

    def __init__(self, height: int, width: int, seed: Optional[int] = None) -> None:
        super().__init__(seed)
        self.size = (int(height), int(width))

    def forward(self, x: Any) -> Tensor:
        t, single = _images(x)
        h, w = t.shape[2:]
        ch, cw = self.size
        if ch > h or cw > w:
            raise ValueError(f"cannot crop {(h, w)} images to {self.size}")
        if not self.training:
            top, left = (h - ch) // 2, (w - cw) // 2
            return _unbatch(t[:, :, top:top + ch, left:left + cw], single)
        n = t.shape[0]
        rng = self._rng.gen
        tops = rng.integers(0, h - ch + 1, size=n)
        lefts = rng.integers(0, w - cw + 1, size=n)
        rows = tops[:, None] + np.arange(ch)[None, :]
        cols = lefts[:, None] + np.arange(cw)[None, :]
        return _unbatch(_gather_rows_cols(t, rows, cols), single)


def _gather_rows_cols(t: Tensor, rows: np.ndarray, cols: np.ndarray) -> Tensor:
    """``out[i, c, r, k] = t[i, c, rows[i, r], cols[i, k]]`` (differentiable)."""
    n = t.shape[0]
    bi = _make(np.arange(n)[:, None, None])
    ri = _make(rows.astype(np.int64)[:, :, None])
    ci = _make(cols.astype(np.int64)[:, None, :])
    moved = t.moveaxis(1, -1)  # (N, H, W, C) so the advanced indices come first
    return moved[bi, ri, ci].moveaxis(-1, 1)


def _range(factor: Any, name: str) -> tuple:
    if isinstance(factor, (tuple, list)):
        lo, hi = float(factor[0]), float(factor[1])
    else:
        lo, hi = -abs(float(factor)), abs(float(factor))
    if lo > hi:
        raise ValueError(f"{name}: lower bound {lo} is above upper bound {hi}")
    return lo, hi


def _sample(x: np.ndarray, inv: np.ndarray, fill_mode: str, fill_value: float, interpolation: str) -> np.ndarray:
    """Resample ``x`` (N, C, H, W): output pixel (r, c) reads input ``inv[i] @ (r, c, 1)``."""
    n, ch, h, w = x.shape
    rr, cc = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    grid = np.stack([rr.ravel(), cc.ravel(), np.ones(h * w)])  # (3, P)
    src = inv @ grid  # (N, 2, P)
    flat = x.reshape(n, ch, h * w)

    def read(r: np.ndarray, c: np.ndarray) -> np.ndarray:
        inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        if fill_mode == "nearest":
            r, c = np.clip(r, 0, h - 1), np.clip(c, 0, w - 1)
        elif fill_mode == "reflect":
            r, c = _reflect(r, h), _reflect(c, w)
        idx = (np.clip(r, 0, h - 1) * w + np.clip(c, 0, w - 1)).astype(np.int64)
        vals = np.take_along_axis(flat, np.broadcast_to(idx[:, None, :], (n, ch, idx.shape[1])), axis=2)
        if fill_mode == "constant":
            vals = np.where(inside[:, None, :], vals, fill_value)
        return vals

    if interpolation == "nearest":
        out = read(np.rint(src[:, 0]).astype(np.int64), np.rint(src[:, 1]).astype(np.int64))
    else:
        r0, c0 = np.floor(src[:, 0]).astype(np.int64), np.floor(src[:, 1]).astype(np.int64)
        fr, fc = (src[:, 0] - r0)[:, None, :], (src[:, 1] - c0)[:, None, :]
        out = (read(r0, c0) * (1 - fr) * (1 - fc) + read(r0, c0 + 1) * (1 - fr) * fc
               + read(r0 + 1, c0) * fr * (1 - fc) + read(r0 + 1, c0 + 1) * fr * fc)
    return out.reshape(x.shape).astype(x.dtype)


def _reflect(i: np.ndarray, n: int) -> np.ndarray:
    """Mirror out-of-range indices about the edges (``d c b a | a b c d | d c b a``)."""
    if n == 1:
        return np.zeros_like(i)
    period = 2 * n
    m = np.mod(i, period)
    return np.where(m < n, m, period - 1 - m)


class _AffineImage(_RandomImage):
    def __init__(self, fill_mode: str, fill_value: float, interpolation: str, seed: Optional[int]) -> None:
        super().__init__(seed)
        if fill_mode not in ("constant", "nearest", "reflect"):
            raise ValueError("fill_mode must be 'constant', 'nearest' or 'reflect'")
        if interpolation not in ("bilinear", "nearest"):
            raise ValueError("interpolation must be 'bilinear' or 'nearest'")
        self.fill_mode, self.fill_value, self.interpolation = fill_mode, float(fill_value), interpolation

    def _matrices(self, n: int, h: int, w: int, rng: np.random.Generator) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def _augment(self, t: Tensor, rng: np.random.Generator) -> Tensor:
        n, _, h, w = t.shape
        x = t.numpy()
        if x.dtype.kind != "f":
            x = x.astype(np.float32)
        return _make(_sample(x, self._matrices(n, h, w, rng), self.fill_mode, self.fill_value, self.interpolation))


class RandomTranslation(_AffineImage):
    """Shift each image by up to ``height_factor * H`` rows and ``width_factor * W`` columns.

    Not differentiable with respect to the image (it is resampled).
    """

    def __init__(self, height_factor: Any, width_factor: Any, fill_mode: str = "constant",
                 interpolation: str = "bilinear", seed: Optional[int] = None, fill_value: float = 0.0) -> None:
        super().__init__(fill_mode, fill_value, interpolation, seed)
        self.height_range, self.width_range = _range(height_factor, "height_factor"), _range(width_factor,
                                                                                            "width_factor")

    def _matrices(self, n: int, h: int, w: int, rng: np.random.Generator) -> np.ndarray:
        dy = rng.uniform(*self.height_range, size=n) * h
        dx = rng.uniform(*self.width_range, size=n) * w
        m = np.zeros((n, 2, 3))
        m[:, 0, 0] = m[:, 1, 1] = 1.0
        m[:, 0, 2], m[:, 1, 2] = -dy, -dx
        return m


class RandomRotation(_AffineImage):
    """Rotate each image by a random angle in ``factor * [-2 pi, 2 pi]`` (positive: counter-clockwise).

    Not differentiable with respect to the image (it is resampled).
    """

    def __init__(self, factor: Any, fill_mode: str = "constant", interpolation: str = "bilinear",
                 seed: Optional[int] = None, fill_value: float = 0.0) -> None:
        super().__init__(fill_mode, fill_value, interpolation, seed)
        self.range = _range(factor, "factor")

    def _matrices(self, n: int, h: int, w: int, rng: np.random.Generator) -> np.ndarray:
        return _rotation(rng.uniform(*self.range, size=n) * 2 * np.pi, h, w)


def _rotation(theta: np.ndarray, h: int, w: int) -> np.ndarray:
    cr, cc = (h - 1) / 2.0, (w - 1) / 2.0
    cos, sin = np.cos(theta), np.sin(theta)
    m = np.zeros((len(theta), 2, 3))
    m[:, 0, 0], m[:, 0, 1], m[:, 0, 2] = cos, sin, cr - cos * cr - sin * cc
    m[:, 1, 0], m[:, 1, 1], m[:, 1, 2] = -sin, cos, cc + sin * cr - cos * cc
    return m


class RandomZoom(_AffineImage):
    """Zoom each image by a random amount: ``height_factor=0.2`` samples zooms in ``[-20%, +20%]``.

    A positive amount zooms out. ``width_factor=None`` uses the height zoom for both axes, so the
    aspect ratio is kept. Not differentiable with respect to the image (it is resampled).
    """

    def __init__(self, height_factor: Any, width_factor: Any = None, fill_mode: str = "constant",
                 interpolation: str = "bilinear", seed: Optional[int] = None, fill_value: float = 0.0) -> None:
        super().__init__(fill_mode, fill_value, interpolation, seed)
        self.height_range = _range(height_factor, "height_factor")
        self.width_range = None if width_factor is None else _range(width_factor, "width_factor")

    def _matrices(self, n: int, h: int, w: int, rng: np.random.Generator) -> np.ndarray:
        zy = 1.0 + rng.uniform(*self.height_range, size=n)
        zx = zy if self.width_range is None else 1.0 + rng.uniform(*self.width_range, size=n)
        cr, cc = (h - 1) / 2.0, (w - 1) / 2.0
        m = np.zeros((n, 2, 3))
        m[:, 0, 0], m[:, 0, 2] = zy, cr - zy * cr
        m[:, 1, 1], m[:, 1, 2] = zx, cc - zx * cc
        return m


class RandomContrast(_RandomImage):
    """Scale each image's deviation from its per-channel mean by a factor in ``[1 - lower, 1 + upper]``."""

    def __init__(self, factor: Any, value_range: Optional[Sequence[float]] = None, seed: Optional[int] = None) -> None:
        super().__init__(seed)
        lo, hi = (float(factor[0]), float(factor[1])) if isinstance(factor, (tuple, list)) else (float(factor),) * 2
        if lo < 0 or hi < 0 or lo > 1:
            raise ValueError("contrast factors must be in [0, 1] (lower) and >= 0 (upper)")
        self.lower, self.upper = lo, hi
        self.value_range = tuple(value_range) if value_range is not None else None

    def _augment(self, t: Tensor, rng: np.random.Generator) -> Tensor:
        if t.dtype.kind != "f":
            t = t.astype(np.float32)
        n = t.shape[0]
        k = _make(rng.uniform(1 - self.lower, 1 + self.upper, size=(n, 1, 1, 1)).astype(t.dtype))
        mean = t.mean(axis=(2, 3), keepdims=True)
        out = (t - mean) * k + mean
        return out.clip(*self.value_range) if self.value_range else out


class RandomBrightness(_RandomImage):
    """Add a random offset in ``factor * (value_range[1] - value_range[0])`` to each image, then clip."""

    def __init__(self, factor: Any, value_range: Sequence[float] = (0.0, 255.0), seed: Optional[int] = None) -> None:
        super().__init__(seed)
        self.range = _range(factor, "factor")
        self.value_range = (float(value_range[0]), float(value_range[1]))

    def _augment(self, t: Tensor, rng: np.random.Generator) -> Tensor:
        if t.dtype.kind != "f":
            t = t.astype(np.float32)
        span = self.value_range[1] - self.value_range[0]
        delta = _make((rng.uniform(*self.range, size=(t.shape[0], 1, 1, 1)) * span).astype(t.dtype))
        return (t + delta).clip(*self.value_range)
