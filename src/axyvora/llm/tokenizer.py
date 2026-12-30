"""Hugging Face–compatible byte-level BPE tokenizer (GPT-2 family).

Reads ``tokenizer.json`` (the ``tokenizers`` format) or the classic
``vocab.json`` + ``merges.txt`` pair. Text is split with the GPT-2
pre-tokenisation regex, mapped to printable characters with the standard
byte↔unicode table and merged by rank. Added/special tokens (e.g.
``<|endoftext|>``) are matched before BPE. ``tokenizer.json`` settings that change the ids are applied
(Unicode normalisation, the added prefix space, a custom split pattern) or refused if unsupported.
``encode`` returns the text's tokens only: a template that adds e.g. a begin-of-text token is kept in
the file but not applied, like ``add_special_tokens=False`` in Hugging Face.

The GPT-2 regex uses ``\\p{L}`` / ``\\p{N}``. If the third-party ``regex`` package is
installed it is used verbatim; otherwise an equivalent pattern for Python's
``re`` is used (``[^\\W\\d_]`` for letters, ``\\d`` for numbers), which differs only
for rare numeric characters outside the ``Nd`` category (e.g. Roman numerals).
"""

from __future__ import annotations

import heapq
import json
import os
import re
import unicodedata
from functools import lru_cache
from typing import Optional, Sequence, Union

from ..serialization import _atomic_write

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


_NORMALIZERS = {"NFC", "NFD", "NFKC", "NFKD", "Lowercase"}


def _normalizer_steps(spec: Optional[dict]) -> list[str]:
    """Names of the normalisation steps of a ``tokenizer.json``; ValueError for one that is not supported."""
    if not spec:
        return []
    kind = spec.get("type")
    if kind == "Sequence":
        return [s for n in spec.get("normalizers", []) for s in _normalizer_steps(n)]
    if kind not in _NORMALIZERS:
        raise ValueError(f"unsupported tokenizer normalizer {kind!r} (supported: {sorted(_NORMALIZERS)})")
    return [kind]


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
        self._pattern = pattern
        self._source: dict = {}  # the tokenizer.json this came from, without the model
        self._normalize: list[str] = []
        self._prefix_space = self._ignore_merges = False
        self._strict: set = set()  # added tokens whose matching rules (lstrip, ...) are not supported
        self._raw_added = set(self.added_tokens)  # matched in the raw text; the others after normalisation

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
            splits, levels = pres[:-1], pres[-1:]
            if not levels or levels[0].get("type") != "ByteLevel" or len(splits) > 1:
                raise ValueError("only byte-level BPE tokenizers (GPT-2 style, or one regex split followed by "
                                 "ByteLevel) are supported")
            if splits:
                p = splits[0]
                if p.get("type") != "Split" or "Regex" not in p.get("pattern", {}) or p.get("invert") \
                        or p.get("behavior", "Isolated") != "Isolated" or levels[0].get("use_regex", True):
                    raise ValueError(f"unsupported pre-tokenizer {pre}")
                pattern = p["pattern"]["Regex"]
            elif not levels[0].get("use_regex", True):
                raise ValueError("a ByteLevel pre-tokenizer without use_regex or a split pattern is not supported")
            for key in ("continuing_subword_prefix", "end_of_word_suffix"):
                if model.get(key):
                    raise ValueError(f"unsupported tokenizer option {key}={model[key]!r}")
            steps = _normalizer_steps(data.get("normalizer"))
            added = {t["content"]: int(t["id"]) for t in data.get("added_tokens", [])}
            special = [t["content"] for t in data.get("added_tokens", []) if t.get("special")]
            tok = cls(model["vocab"], model["merges"], added, pattern, special)
            tok.special_tokens = set(special)  # others (tool-call markers, ...) stay when special ones are skipped
            tok._source = {k: v for k, v in data.items() if k != "model"}
            tok._source["model"] = {k: v for k, v in model.items() if k not in ("vocab", "merges")}
            tok._normalize, tok._prefix_space = steps, bool(levels[0].get("add_prefix_space"))
            tok._ignore_merges = bool(model.get("ignore_merges"))
            tok._strict = {t["content"] for t in data.get("added_tokens", [])
                           if t.get("lstrip") or t.get("rstrip") or t.get("single_word")}
            tok._raw_added = {t["content"] for t in data.get("added_tokens", []) if not t.get("normalized")}
            return tok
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
        if self._pattern != _GPT2_PATTERN:
            data["pre_tokenizer"] = {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": self._pattern}, "behavior": "Isolated", "invert": False},
                {**data["pre_tokenizer"], "use_regex": False}]}
        if self._source:  # keep what the original file says about everything but the vocabulary
            flags = {t["content"]: t for t in self._source.get("added_tokens", [])}
            for t in data["added_tokens"]:
                t.update({k: v for k, v in flags.get(t["content"], {}).items() if k not in ("id", "content")})
            data.update({k: v for k, v in self._source.items() if k not in ("model", "added_tokens")})
            data["model"].update(self._source["model"])
        _atomic_write(os.path.join(path, "tokenizer.json"), json.dumps(data, ensure_ascii=False).encode("utf-8"))

    # -- BPE -------------------------------------------------------------- #
    def _bpe(self, word: str) -> list[str]:
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        if self._ignore_merges and word in self.encoder:
            return [word]
        if len(word) > 256:  # rescanning after every merge is quadratic (base64, minified code, ...)
            return self._bpe_long(word)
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

    def _bpe_long(self, word: str) -> list[str]:
        """:meth:`_bpe` in O(n log n): a heap of candidate merges over a linked list of parts."""
        parts: list = list(word)
        n = len(parts)
        prev, nxt = list(range(-1, n - 1)), list(range(1, n + 1))
        ranks = self.ranks
        heap = [(r, i, parts[i], parts[i + 1]) for i in range(n - 1)
                if (r := ranks.get((parts[i], parts[i + 1]))) is not None]
        heapq.heapify(heap)
        while heap:
            _, i, a, b = heapq.heappop(heap)
            j = nxt[i]
            if parts[i] != a or j >= n or parts[j] != b:  # one side was merged meanwhile
                continue
            parts[i], parts[j] = a + b, None
            nxt[i] = nxt[j]
            if nxt[i] < n:
                prev[nxt[i]] = i
            for left, right in ((prev[i], i), (i, nxt[i])):
                if left >= 0 and right < n:
                    r = ranks.get((parts[left], parts[right]))
                    if r is not None:
                        heapq.heappush(heap, (r, left, parts[left], parts[right]))
        return [p for p in parts if p is not None]

    def _encode_plain(self, text: str) -> list[int]:
        ids: list[int] = []
        if self._prefix_space and text and not text.startswith(" "):
            text = " " + text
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
            return self._encode_plain(self._normalized(text))
        ids: list[int] = []
        rest = ""
        for chunk in [*self._added_re.split(text), None]:
            if chunk is not None and not (chunk in self.added_tokens and
                                          (chunk in self._raw_added or not self._normalize)):
                rest += chunk
                continue
            if rest and self._normalize:  # normalisation may produce or change the remaining added tokens
                for part in self._added_re.split(self._normalized(rest)):
                    ids.extend([self.added_tokens[part]] if part in self.added_tokens and part not in self._raw_added
                               else self._encode_plain(part))
            else:
                ids.extend(self._encode_plain(rest))
            rest = ""
            if chunk is not None:
                if chunk in self._strict:
                    raise ValueError(f"the text contains {chunk!r}, an added token with lstrip, rstrip or single_word "
                                     "matching, which is not supported")
                ids.append(self.added_tokens[chunk])
        return ids

    def _normalized(self, text: str) -> str:
        for step in self._normalize:
            text = "".join(c.lower() for c in text) if step == "Lowercase" else unicodedata.normalize(step, text)
        return text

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
