"""Text tokenizers: character, word and byte-level BPE (GPT-2 style)."""

from __future__ import annotations

import collections
import json
import re
from typing import Any, Iterable, Optional, Sequence

import numpy as np

__all__ = ["CharTokenizer", "WordTokenizer", "BPETokenizer", "pad_sequences", "load_tokenizer"]


def _save_json(path: str, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


class CharTokenizer:
    """One id per character. ``unk`` characters map to ``<unk>`` (if present)."""

    def __init__(self, chars: Iterable[str], special_tokens: Sequence[str] = ("<pad>", "<unk>")) -> None:
        self.special_tokens = list(special_tokens)
        self.itos = self.special_tokens + [c for c in chars if c not in self.special_tokens]
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.unk_id = self.stoi.get("<unk>")

    @classmethod
    def from_text(cls, text: str, special_tokens: Sequence[str] = ("<pad>", "<unk>")) -> "CharTokenizer":
        return cls(sorted(set(text)), special_tokens)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        out = []
        for ch in text:
            idx = self.stoi.get(ch, self.unk_id)
            if idx is None:
                raise KeyError(f"character {ch!r} not in vocabulary and no <unk> token")
            out.append(idx)
        return out

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        n_special = len(self.special_tokens)
        return "".join(self.itos[int(i)] for i in ids if not (skip_special and int(i) < n_special))

    def save(self, path: str) -> None:
        _save_json(path, {"type": "char", "itos": self.itos, "special_tokens": self.special_tokens})


_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class WordTokenizer:
    """Regex word tokenizer with a frequency-limited vocabulary."""

    def __init__(self, vocab: Sequence[str], lower: bool = True) -> None:
        self.itos = list(vocab)
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.lower = lower
        self.pad_id = self.stoi.get("<pad>", 0)
        self.unk_id = self.stoi.get("<unk>", 1)

    @classmethod
    def from_texts(cls, texts: Iterable[str], max_vocab: Optional[int] = None, min_freq: int = 1, lower: bool = True,
                   special_tokens: Sequence[str] = ("<pad>", "<unk>", "<bos>", "<eos>")) -> "WordTokenizer":
        counts: collections.Counter = collections.Counter()
        for t in texts:
            counts.update(cls.tokenize_static(t, lower))
        words = [w for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if c >= min_freq]
        if max_vocab is not None:
            words = words[: max(0, max_vocab - len(special_tokens))]
        return cls(list(special_tokens) + words, lower)

    @staticmethod
    def tokenize_static(text: str, lower: bool = True) -> list[str]:
        return _WORD_RE.findall(text.lower() if lower else text)

    def tokenize(self, text: str) -> list[str]:
        return self.tokenize_static(text, self.lower)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str, add_special: bool = False) -> list[int]:
        ids = [self.stoi.get(w, self.unk_id) for w in self.tokenize(text)]
        if add_special and "<bos>" in self.stoi:
            ids = [self.stoi["<bos>"]] + ids + [self.stoi["<eos>"]]
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        words = [self.itos[int(i)] for i in ids]
        if skip_special:
            words = [w for w in words if not (w.startswith("<") and w.endswith(">"))]
        return " ".join(words)

    def save(self, path: str) -> None:
        _save_json(path, {"type": "word", "itos": self.itos, "lower": self.lower})


_BPE_PRETOKENIZE = re.compile(r"""'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+""", re.UNICODE)


class BPETokenizer:
    """Byte-level byte-pair encoding: lossless on any UTF-8 text, no unknown tokens.

    Train on your corpus with :meth:`train`, then :meth:`encode` / :meth:`decode`.
    """

    def __init__(self, merges: Sequence[Sequence[int]] = (), special_tokens: Sequence[str] = ()) -> None:
        self.merges = [tuple(m) for m in merges]
        self.ranks = {m: i for i, m in enumerate(self.merges)}
        self.vocab: list[bytes] = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.special_tokens = list(special_tokens)
        self.special_ids = {tok: len(self.vocab) + i for i, tok in enumerate(self.special_tokens)}
        self._special_re = (re.compile("(" + "|".join(re.escape(t) for t in self.special_tokens) + ")")
                            if self.special_tokens else None)
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_tokens)

    @classmethod
    def train(cls, text: str, vocab_size: int, special_tokens: Sequence[str] = (), min_frequency: int = 2,
              verbose: bool = False) -> "BPETokenizer":
        """Learn merges until ``vocab_size`` (incl. 256 bytes + specials) is reached."""
        n_merges = vocab_size - 256 - len(special_tokens)
        if n_merges < 0:
            raise ValueError("vocab_size must be at least 256 + number of special tokens")
        word_counts = collections.Counter(_BPE_PRETOKENIZE.findall(text))
        words = [list(w.encode("utf-8")) for w in word_counts]
        freqs = list(word_counts.values())
        pair_counts: collections.Counter = collections.Counter()
        where: dict[tuple[int, int], set[int]] = collections.defaultdict(set)
        for wi, (w, f) in enumerate(zip(words, freqs)):
            for p in zip(w, w[1:]):
                pair_counts[p] += f
                where[p].add(wi)
        merges: list[tuple[int, int]] = []
        for step in range(n_merges):
            if not pair_counts:
                break
            best, count = max(pair_counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            if count < min_frequency:
                break
            new_id = 256 + len(merges)
            merges.append(best)
            for wi in list(where.pop(best, ())):
                w, f = words[wi], freqs[wi]
                for p in zip(w, w[1:]):  # remove this word's old pairs
                    pair_counts[p] -= f
                    if pair_counts[p] <= 0:
                        del pair_counts[p]
                merged, i = [], 0
                while i < len(w):
                    if i < len(w) - 1 and (w[i], w[i + 1]) == best:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(w[i])
                        i += 1
                words[wi] = merged
                for p in zip(merged, merged[1:]):
                    pair_counts[p] += f
                    where[p].add(wi)
            pair_counts.pop(best, None)
            if verbose and step % 100 == 0:
                print(f"merge {step}: {best} -> {new_id} (count {count})")
        return cls(merges, special_tokens)

    def _encode_word(self, word: str) -> list[int]:
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        ids = list(word.encode("utf-8"))
        while len(ids) > 1:
            best_rank, best_pair = None, None
            for p in zip(ids, ids[1:]):
                r = self.ranks.get(p)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_pair = r, p
            if best_pair is None:
                break
            new_id = 256 + best_rank
            merged, i = [], 0
            while i < len(ids):
                if i < len(ids) - 1 and (ids[i], ids[i + 1]) == best_pair:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        if len(self._cache) < 100_000:
            self._cache[word] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        parts = self._special_re.split(text) if self._special_re is not None else [text]
        out: list[int] = []
        for part in parts:
            if not part:
                continue
            if part in self.special_ids:
                out.append(self.special_ids[part])
                continue
            for word in _BPE_PRETOKENIZE.findall(part):
                out.extend(self._encode_word(word))
        return out

    def decode(self, ids: Iterable[int], skip_special: bool = False) -> str:
        inv_special = {v: k for k, v in self.special_ids.items()}
        chunks: list[bytes] = []
        for i in ids:
            i = int(i)
            if i in inv_special:
                if not skip_special:
                    chunks.append(inv_special[i].encode("utf-8"))
            else:
                chunks.append(self.vocab[i])
        return b"".join(chunks).decode("utf-8", errors="replace")

    def token_to_id(self, token: str) -> int:
        return self.special_ids[token]

    def save(self, path: str) -> None:
        _save_json(path, {"type": "bpe", "merges": [list(m) for m in self.merges],
                          "special_tokens": self.special_tokens})


def load_tokenizer(path: str) -> Any:
    """Load a tokenizer saved with ``.save(path)``."""
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    kind = payload.get("type")
    if kind == "char":
        n = len(payload["special_tokens"])
        return CharTokenizer(payload["itos"][n:], payload["special_tokens"])
    if kind == "word":
        return WordTokenizer(payload["itos"], payload.get("lower", True))
    if kind == "bpe":
        return BPETokenizer(payload["merges"], payload.get("special_tokens", ()))
    raise ValueError(f"unknown tokenizer type {kind!r}")


def pad_sequences(sequences: Sequence[Sequence[int]], max_len: Optional[int] = None, value: int = 0,
                  padding: str = "post", truncating: str = "post", dtype: Any = np.int64) -> np.ndarray:
    """Pad / truncate variable-length id lists into a ``(N, max_len)`` array."""
    max_len = max((len(s) for s in sequences), default=0) if max_len is None else max_len
    out = np.full((len(sequences), max_len), value, dtype=dtype)
    for i, seq in enumerate(sequences):
        seq = list(seq)
        if len(seq) > max_len:
            seq = seq[:max_len] if truncating == "post" else seq[-max_len:]
        if padding == "post":
            out[i, : len(seq)] = seq
        else:
            out[i, max_len - len(seq):] = seq
    return out
