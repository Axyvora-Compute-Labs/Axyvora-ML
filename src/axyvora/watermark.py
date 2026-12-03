"""Watermarking (generated text and model weights) and model lineage records.

**Text watermark** (Kirchenbauer et al. 2023, "A Watermark for Large Language Models")::

    wm = watermark.TextWatermark(vocab_size, key="my-secret", gamma=0.25, delta=2.0)
    out = ax.llm.generate(model, prompt, max_new_tokens=200, do_sample=True, logits_processors=[wm])
    wm.detect(out[len(prompt):])          # {"z_score": 9.8, "p_value": 4e-23, "watermarked": True, ...}

At each step the previous token and the secret key seed a pseudo-random "green list" of
``gamma * vocab`` tokens whose logits get ``+delta``. Detection counts green tokens: without the
watermark the count is Binomial(T, gamma), so a one-proportion z-test gives a p-value. Detection
needs only the key and the tokens, not the model. Low-entropy text (forced continuations) carries
less watermark; paraphrasing weakens it.

**Weight watermark** (Uchida et al. 2017, "Embedding Watermarks into Deep Neural Networks")::

    wm = watermark.WeightWatermark(model.fc1.weight, bits=signature_bits, key=7, strength=0.01)
    loss = task_loss + wm.loss()          # during training (or fine-tuning)
    wm.extract(), wm.bit_error_rate()     # later: verify ownership from the weights alone

A secret random projection ``X`` of the (flattened, averaged over the output axis) weights is
trained so that ``sigmoid(X w) > 0.5`` encodes the bits.

**Lineage** — :class:`LineageRecord` fingerprints a model (SHA-256 over every parameter),
its datasets, code version (git commit), parent model, hyper-parameters and metrics, and can be
signed with an HMAC key so tampering is detectable; :func:`lineage_chain` checks that a list of
records forms a parent-child chain::

    rec = watermark.LineageRecord.create(model, datasets={"train": x_train}, params=cfg, metrics=m,
                                         parent=previous_record)
    rec.sign(secret); rec.save("model.lineage.json")
    watermark.LineageRecord.load("model.lineage.json").verify(secret, model)
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import hmac
import json
import math
import os
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from ._tensor import Tensor, _make

__all__ = ["TextWatermark", "WeightWatermark", "LineageRecord", "lineage_chain", "fingerprint_model",
           "fingerprint_array"]


# --------------------------------------------------------------------------- #
# text watermark
# --------------------------------------------------------------------------- #
class TextWatermark:
    def __init__(self, vocab_size: int, key: Any = "axyvora", gamma: float = 0.25, delta: float = 2.0,
                 z_threshold: float = 4.0) -> None:
        if not 0 < gamma < 1:
            raise ValueError("gamma must be in (0, 1)")
        self.vocab_size, self.gamma, self.delta, self.z_threshold = int(vocab_size), float(gamma), float(delta), \
            float(z_threshold)
        self._key = int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:8], "little")
        self.n_green = int(round(self.gamma * self.vocab_size))
        self._cache: dict[int, np.ndarray] = {}

    def green_list(self, prev_token: int) -> np.ndarray:
        """Boolean mask of the green tokens after ``prev_token``."""
        g = self._cache.get(int(prev_token))
        if g is None:
            rng = np.random.default_rng((self._key, int(prev_token)))
            g = np.zeros(self.vocab_size, dtype=bool)
            g[rng.permutation(self.vocab_size)[: self.n_green]] = True
            if len(self._cache) < 100_000:
                self._cache[int(prev_token)] = g
        return g

    def __call__(self, logits: np.ndarray, sequences: np.ndarray) -> np.ndarray:
        """Logits processor: add ``delta`` to the green tokens of every row."""
        out = np.array(logits, dtype=np.float64, copy=True)
        for r in range(out.shape[0]):
            out[r, : self.vocab_size] += self.delta * self.green_list(int(sequences[r, -1]))[: out.shape[1]]
        return out

    def detect(self, tokens: Sequence[int], prefix_token: Optional[int] = None) -> dict:
        """z-test for watermarked tokens. ``tokens``: generated ids (``prefix_token``: the one before them)."""
        toks = [int(t) for t in tokens]
        prev = ([int(prefix_token)] if prefix_token is not None else []) + toks
        pairs = list(zip(prev[:-1], prev[1:])) if prefix_token is None else list(zip(prev[:-1], toks))
        n = len(pairs)
        if n == 0:
            return {"tokens": 0, "green": 0, "z_score": 0.0, "p_value": 1.0, "watermarked": False}
        green = sum(bool(self.green_list(p)[t]) for p, t in pairs if 0 <= t < self.vocab_size)
        z = (green - self.gamma * n) / math.sqrt(n * self.gamma * (1 - self.gamma))
        p = 0.5 * math.erfc(z / math.sqrt(2))
        return {"tokens": n, "green": green, "green_fraction": green / n, "z_score": z, "p_value": p,
                "watermarked": z > self.z_threshold}


# --------------------------------------------------------------------------- #
# weight watermark
# --------------------------------------------------------------------------- #
class WeightWatermark:
    def __init__(self, weight: Tensor, bits: Sequence[int], key: int = 0, strength: float = 0.01) -> None:
        self.weight, self.strength = weight, float(strength)
        self.bits = np.asarray(bits, dtype=np.float32).reshape(-1)
        if not np.isin(self.bits, (0, 1)).all():
            raise ValueError("bits must be 0/1")
        w = weight.numpy()
        self.feature_dim = int(np.prod(w.shape[1:])) if w.ndim > 1 else w.shape[0]
        rng = np.random.default_rng(key)
        self.X = rng.standard_normal((len(self.bits), self.feature_dim)).astype(np.float32)

    def _features(self) -> Tensor:
        w = self.weight
        return w.reshape((w.shape[0], -1)).mean(axis=0) if w.ndim > 1 else w

    def loss(self) -> Tensor:
        """``strength * BCE(sigmoid(X w), bits)`` — add to the training loss."""
        from .nn import functional as F

        logits = _make(self.X) @ self._features()
        return F.binary_cross_entropy_with_logits(logits, _make(self.bits)) * self.strength

    def extract(self) -> np.ndarray:
        f = self.weight.numpy()
        f = f.reshape(f.shape[0], -1).mean(0) if f.ndim > 1 else f
        return (self.X @ f > 0).astype(np.int64)

    def bit_error_rate(self, bits: Optional[Sequence[int]] = None) -> float:
        ref = self.bits if bits is None else np.asarray(bits)
        return float((self.extract() != ref).mean())


# --------------------------------------------------------------------------- #
# lineage
# --------------------------------------------------------------------------- #
def fingerprint_array(a: Any) -> str:
    arr = np.ascontiguousarray(np.asarray(a.numpy() if isinstance(a, Tensor) else a))
    h = hashlib.sha256()
    h.update(f"{arr.dtype.str}{arr.shape}".encode())
    h.update(arr.tobytes() if arr.dtype.kind != "O" else json.dumps(arr.tolist(), default=str).encode())
    return h.hexdigest()


def fingerprint_model(model: Any) -> str:
    """SHA-256 over every entry of the state dict (names, dtypes, shapes, values), order-independent."""
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(fingerprint_array(v).encode())
    return h.hexdigest()


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5,
                             cwd=os.getcwd())
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass
class LineageRecord:
    model_hash: str
    created: str
    datasets: dict = field(default_factory=dict)  # name -> sha256
    params: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    code_version: Optional[str] = None
    parent_hash: Optional[str] = None  # model_hash of the parent model
    parent_record: Optional[str] = None  # digest of the parent record
    notes: str = ""
    signature: Optional[str] = None

    @classmethod
    def create(cls, model: Any, datasets: Optional[dict] = None, params: Optional[dict] = None,
               metrics: Optional[dict] = None, parent: Optional["LineageRecord"] = None,
               notes: str = "") -> "LineageRecord":
        def _jsonable(v: Any) -> Any:
            try:
                json.dumps(v)
                return v
            except TypeError:
                return v.tolist() if hasattr(v, "tolist") else str(v)

        return cls(model_hash=fingerprint_model(model),
                   created=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                   datasets={k: fingerprint_array(v) for k, v in (datasets or {}).items()},
                   params={k: _jsonable(v) for k, v in (params or {}).items()},
                   metrics={k: float(v) for k, v in (metrics or {}).items()},
                   code_version=_git_commit(), parent_hash=parent.model_hash if parent else None,
                   parent_record=parent.digest() if parent else None, notes=notes)

    def _payload(self) -> bytes:
        d = asdict(self)
        d.pop("signature")
        return json.dumps(d, sort_keys=True).encode()

    def digest(self) -> str:
        return hashlib.sha256(self._payload()).hexdigest()

    def sign(self, key: Any) -> "LineageRecord":
        self.signature = hmac.new(str(key).encode(), self._payload(), hashlib.sha256).hexdigest()
        return self

    def verify(self, key: Any, model: Any = None) -> bool:
        """True if the signature is valid (and ``model``, if given, has exactly the recorded weights)."""
        if self.signature is None:
            return False
        expected = hmac.new(str(key).encode(), self._payload(), hashlib.sha256).hexdigest()
        ok = hmac.compare_digest(expected, self.signature)
        return ok and (model is None or fingerprint_model(model) == self.model_hash)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, sort_keys=True)

    @classmethod
    def load(cls, path: str) -> "LineageRecord":
        with open(path, encoding="utf-8") as f:
            return cls(**json.load(f))


def lineage_chain(records: Sequence[LineageRecord], key: Any = None) -> bool:
    """True if every record's parent is the record before it (and every signature checks out, given ``key``)."""
    for prev, cur in zip(records, records[1:]):
        if cur.parent_hash != prev.model_hash or cur.parent_record != prev.digest():
            return False
    return key is None or all(r.verify(key) for r in records)
