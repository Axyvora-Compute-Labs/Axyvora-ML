"""Hugging Face–compatible byte-level BPE tokenizer (GPT-2 family).

Reads ``tokenizer.json`` (the ``tokenizers`` format) or the classic
``vocab.json`` + ``merges.txt`` pair. Text is split with the GPT-2
pre-tokenisation regex, mapped to printable characters with the standard
byte↔unicode table and merged by rank. Added/special tokens (e.g.
``<|endoftext|>``) are matched before BPE.

The GPT-2 regex uses ``\\p{L}`` / ``\\p{N}``. If the third-party ``regex`` package is
installed it is used verbatim; otherwise an equivalent pattern for Python's
``re`` is used (``[^\\W\\d_]`` for letters, ``\\d`` for numbers), which differs only
for rare numeric characters outside the ``Nd`` category (e.g. Roman numerals).
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from typing import Optional, Sequence, Union

__all__ = ["ByteLevelBPETokenizer", "bytes_to_unicode"]

_GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
_GPT2_PATTERN_RE = r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""


@lru_cache(maxsize=1)
def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's reversible mapping from bytes to printable unicode characters."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def _compile(pattern: str):
    try:
        import regex  # type: ignore

        return regex.compile(pattern)
    except ImportError as e:
        if pattern == _GPT2_PATTERN:
            return re.compile(_GPT2_PATTERN_RE)
        raise ImportError("this tokenizer needs the `regex` package (pip install regex)") from e


class ByteLevelBPETokenizer:
    """Encode/decode text exactly like Hugging Face's GPT-2 byte-level BPE tokenizers."""

    def __init__(self, vocab: dict[str, int], merges: Sequence[Union[str, Sequence[str]]],
                 added_tokens: Optional[dict[str, int]] = None, pattern: str = _GPT2_PATTERN,
                 special_tokens: Sequence[str] = ()) -> None:
        self.encoder = dict(vocab)
        self.added_tokens = dict(added_tokens or {})
        self.decoder = {v: k for k, v in self.encoder.items()}
        self.decoder.update({v: k for k, v in self.added_tokens.items()})
        pairs = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in merges]
        self.ranks = {p: i for i, p in enumerate(pairs)}
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.special_tokens = set(special_tokens) | set(self.added_tokens)
        self._pat = _compile(pattern)
        self._added_re = (re.compile("(" + "|".join(re.escape(t) for t in sorted(self.added_tokens, key=len,
                                                                                   reverse=True)) + ")")
                          if self.added_tokens else None)
        self._cache: dict[str, list[str]] = {}

    @property
    def vocab_size(self) -> int:
        return max(list(self.decoder) + [-1]) + 1

    def token_to_id(self, token: str) -> Optional[int]:
        return self.added_tokens.get(token, self.encoder.get(token))

    # -- loading ---------------------------------------------------------- #
    @classmethod
    def from_pretrained(cls, path: Union[str, os.PathLike]) -> "ByteLevelBPETokenizer":
        """Load from a directory with ``tokenizer.json`` or ``vocab.json`` + ``merges.txt``."""
        path = os.fspath(path)
        tj = path if path.endswith(".json") and os.path.isfile(path) else os.path.join(path, "tokenizer.json")
        if os.path.exists(tj):
            with open(tj, encoding="utf-8") as f:
                data = json.load(f)
            model = data.get("model", {})
            if model.get("type") != "BPE":
                raise ValueError(f"unsupported tokenizer model {model.get('type')!r} (only byte-level BPE)")
            pre = data.get("pre_tokenizer") or {}
            pattern = _GPT2_PATTERN
            pres = pre.get("pretokenizers", [pre]) if pre else []
            if not any(p.get("type") == "ByteLevel" for p in pres):
                raise ValueError("only byte-level BPE tokenizers (GPT-2 style) are supported")
            for p in pres:
                if p.get("type") == "Split" and "Regex" in p.get("pattern", {}):
                    pattern = p["pattern"]["Regex"]
            added = {t["content"]: int(t["id"]) for t in data.get("added_tokens", [])}
            special = [t["content"] for t in data.get("added_tokens", []) if t.get("special")]
            return cls(model["vocab"], model["merges"], added, pattern, special)
        vocab_file, merges_file = os.path.join(path, "vocab.json"), os.path.join(path, "merges.txt")
        with open(vocab_file, encoding="utf-8") as f:
            vocab = json.load(f)
        with open(merges_file, encoding="utf-8") as f:
            merges = [ln for ln in f.read().split("\n") if ln and not ln.startswith("#version")]
        added = {}
        if "<|endoftext|>" in vocab:
            added["<|endoftext|>"] = vocab["<|endoftext|>"]
        return cls(vocab, merges, added)

    def save(self, path: Union[str, os.PathLike]) -> None:
        """Write ``tokenizer.json`` (loadable by Hugging Face ``tokenizers``)."""
        path = os.fspath(path)
        os.makedirs(path, exist_ok=True)
        merges = [f"{a} {b}" for (a, b), _ in sorted(self.ranks.items(), key=lambda kv: kv[1])]
        data = {
            "version": "1.0",
            "added_tokens": [{"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False,
                              "normalized": False, "special": t in self.special_tokens}
                             for t, i in sorted(self.added_tokens.items(), key=lambda kv: kv[1])],
            "normalizer": None,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True,
                              "use_regex": True},
            "post_processor": None,
            "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
            "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                      "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False,
                      "vocab": self.encoder, "merges": merges},
        }
        with open(os.path.join(path, "tokenizer.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    # -- BPE -------------------------------------------------------------- #
    def _bpe(self, word: str) -> list[str]:
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        parts = list(word)
        while len(parts) > 1:
            best, best_rank = None, None
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            pair = (parts[best], parts[best + 1])
            merged, i = [], 0
            while i < len(parts):
                if i < len(parts) - 1 and (parts[i], parts[i + 1]) == pair:
                    merged.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged
        if len(self._cache) < 100_000:
            self._cache[word] = parts
        return parts

    def _encode_plain(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in self._pat.findall(text):
            mapped = "".join(self.byte_encoder[b] for b in piece.encode("utf-8"))
            for tok in self._bpe(mapped):
                tid = self.encoder.get(tok)
                if tid is None:  # a byte not in the vocabulary: fall back to single bytes
                    for ch in tok:
                        if ch not in self.encoder:
                            raise KeyError(f"byte symbol {ch!r} is not in the vocabulary")
                        ids.append(self.encoder[ch])
                else:
                    ids.append(tid)
        return ids

    def encode(self, text: str) -> list[int]:
        if self._added_re is None:
            return self._encode_plain(text)
        ids: list[int] = []
        for chunk in self._added_re.split(text):
            if not chunk:
                continue
            if chunk in self.added_tokens:
                ids.append(self.added_tokens[chunk])
            else:
                ids.extend(self._encode_plain(chunk))
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        out: list[str] = []
        buf: list[str] = []

        def flush() -> None:
            if buf:
                out.append(bytearray(self.byte_decoder[c] for c in "".join(buf)).decode("utf-8", errors="replace"))
                buf.clear()

        for i in ids:
            tok = self.decoder.get(int(i))
            if tok is None:
                raise KeyError(f"unknown token id {i}")
            if tok in self.added_tokens:
                flush()
                if not (skip_special_tokens and tok in self.special_tokens):
                    out.append(tok)
            else:
                buf.append(tok)
        flush()
        return "".join(out)

    def __len__(self) -> int:
        return self.vocab_size
