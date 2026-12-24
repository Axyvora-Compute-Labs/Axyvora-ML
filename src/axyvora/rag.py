"""Retrieval-augmented generation: loading, chunking, sparse / dense / hybrid retrieval, prompting, evaluation.

::

    from axyvora import rag

    docs = rag.load_documents(["handbook.md", "faq.txt"])            # or [rag.Document(id, text, meta), ...]
    chunks = rag.chunk_documents(docs, chunk_size=800, overlap=100)
    retriever = rag.HybridRetriever(chunks, embedder=rag.HashingEmbedder())   # BM25 + dense, fused with RRF
    pipe = rag.RAGPipeline(retriever, generator=rag.llm_generator(model, tokenizer, max_new_tokens=128))
    answer = pipe("How do I reset my password?", k=4)
    answer.text, answer.sources                                        # generated answer, cited chunks

* **Chunking** — recursive splitting on paragraph, line, sentence and word boundaries with
  overlap; each chunk keeps its document id, character offsets and metadata.
* **Words** — :func:`tokenize` finds the words of any script. Chinese, Japanese, Korean and South-East
  Asian text is matched character by character. The stop words are English.
* **Sparse retrieval** — Okapi BM25 (``k1=1.5``, ``b=0.75``).
* **Dense retrieval** — any embedder (``fn(list[str]) -> (n, d) array``) over an
  :class:`axyvora.vectordb.VectorStore`. :class:`HashingEmbedder` is a dependency-free baseline
  (signed feature hashing of word uni/bi-grams with sub-linear TF): it captures lexical overlap,
  not meaning — plug in a neural sentence encoder for semantic search.
* **Hybrid** — reciprocal rank fusion (Cormack et al. 2009) of the sparse and dense rankings.
* **Generation** — a prompt template with numbered sources; :func:`llm_generator` wraps an
  :class:`axyvora.llm.CausalLM` + tokenizer; any ``fn(prompt) -> str`` works (e.g. an API client).
* **Evaluation** — recall@k, MRR and nDCG over labelled queries.
"""

from __future__ import annotations

import math
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .vectordb import VectorStore, _check_k

__all__ = ["Document", "Chunk", "load_documents", "chunk_text", "chunk_documents", "tokenize", "BM25",
           "HashingEmbedder", "DenseRetriever", "HybridRetriever", "RAGPipeline", "Answer", "llm_generator",
           "evaluate_retrieval", "DEFAULT_TEMPLATE"]

_TOKEN = re.compile(r"[^\W_]+(?:'[a-z]+)?")
# Thai to Khmer, kana, Han and Hangul: no spaces between the words, or endings attached to them.
_BY_CHARACTER = re.compile("[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff"
                           "\uac00-\ud7af\U00020000-\U0003ffff]")
_STOP = frozenset("a an and are as at be by for from has have in is it its of on or that the this to was were "
                  "will with".split())


def _spell(match: Any) -> str:
    """One character outside ASCII, the way :func:`tokenize` needs it."""
    c = match.group()
    if unicodedata.category(c)[0] == "M":  # vowel signs, Arabic short vowels: they would cut a word in pieces
        return ""
    return f" {c} " if _BY_CHARACTER.match(c) else c


def tokenize(text: str, stopwords: bool = True) -> list[str]:
    """The words of ``text`` in lower case; ``stopwords=True`` leaves the common English ones out."""
    if text.isascii():
        toks = [t.lower() for t in _TOKEN.findall(text)]
    else:
        # One spelling for composed and decomposed letters, ligatures and full-width forms.
        text = unicodedata.normalize("NFKC", text).replace("\u2019", "'")
        text = re.sub(r"[^\x00-\x7f]", _spell, text)
        toks = [t.casefold().replace("\u0307", "") for t in _TOKEN.findall(text)]  # the dot of a Turkish capital I
    return [t for t in toks if t not in _STOP] if stopwords else toks


@dataclass
class Document:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    start: int
    end: int
    metadata: dict = field(default_factory=dict)


def load_documents(paths: Sequence[str], encoding: str = "utf-8") -> list[Document]:
    """Read text / markdown files (one document each; metadata records the path).

    The id of a document is its file name, or its path when several files have the same name.
    """
    files = [os.fspath(p) for p in ([paths] if isinstance(paths, (str, os.PathLike)) else paths)]
    names = Counter(os.path.basename(p) for p in files)
    out = []
    for p in files:
        name = os.path.basename(p)
        with open(p, encoding=encoding) as f:
            try:
                text = f.read()
            except UnicodeDecodeError as e:
                e.reason += f" (in {p}; pass the encoding of the file)"
                raise
        out.append(Document(name if names[name] == 1 else p, text.removeprefix("\ufeff"), {"source": p}))
    return out


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100,
               separators: Sequence[str] = ("\n\n", "\n", ". ", " ")) -> list[tuple[int, int]]:
    """``(start, end)`` character spans of at most ``chunk_size`` characters, preferring natural boundaries."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    if overlap < 0:
        raise ValueError(f"overlap must not be negative, got {overlap}")
    spans, start, n = [], 0, len(text)
    step = (chunk_size - overlap) // 6  # the least that a chunk moves on
    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            window = text[start:end]
            for sep in separators:
                cut = window.rfind(sep)
                # A boundary inside the overlap would repeat almost the same chunk again and again.
                if cut > chunk_size // 3 and cut + len(sep) - overlap >= step:
                    end = start + cut + len(sep)
                    break
        spans.append((start, end))
        if end >= n:
            break
        start = max(end - overlap, start + 1)
        while start < n and text[start] in " \n":  # do not start a chunk on whitespace
            start += 1
    return [(s, e) for s, e in spans if text[s:e].strip()]


def chunk_documents(docs: Sequence[Document], chunk_size: int = 800, overlap: int = 100) -> list[Chunk]:
    chunks = []
    for d in docs:
        for k, (s, e) in enumerate(chunk_text(d.text, chunk_size, overlap)):
            chunks.append(Chunk(f"{d.id}#{k}", d.id, d.text[s:e].strip(), s, e, dict(d.metadata)))
    return chunks


class BM25:
    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.len = np.asarray([sum(c.values()) for c in self.docs], dtype=np.float64)
        self.avg = float(self.len.mean()) if len(self.len) else 0.0
        df = Counter(t for c in self.docs for t in c)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, c in enumerate(self.docs):
            for t, f in c.items():
                self.postings.setdefault(t, []).append((i, f))

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.docs))
        norm = self.k1 * (1 - self.b + self.b * self.len / max(self.avg, 1e-9))
        for t in set(tokenize(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, f in self.postings[t]:
                s[i] += idf * f * (self.k1 + 1) / (f + norm[i])
        return s

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        s = self.scores(query)
        top = np.argsort(-s, kind="stable")[:_check_k(k)]
        return [(int(i), float(s[i])) for i in top if s[i] > 0]


class HashingEmbedder:
    """Signed feature hashing of word n-grams with sub-linear TF, L2-normalised (lexical, not semantic)."""

    def __init__(self, dim: int = 1024, ngrams: tuple[int, int] = (1, 2)) -> None:
        self.dim, self.ngrams = dim, ngrams

    def _h(self, s: str) -> int:
        h = 2166136261
        for ch in s.encode():
            h = ((h ^ ch) * 16777619) & 0xFFFFFFFF  # FNV-1a: stable across processes
        return h

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), np.float32)
        for r, t in enumerate(texts):
            toks = tokenize(t)
            grams = Counter(" ".join(toks[i:i + n]) for n in range(self.ngrams[0], self.ngrams[1] + 1)
                            for i in range(len(toks) - n + 1))
            for g, c in grams.items():
                h = self._h(g)
                out[r, h % self.dim] += (1.0 if (h >> 31) & 1 else -1.0) * (1 + math.log(c))
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
        return out


class DenseRetriever:
    def __init__(self, chunks: Sequence[Chunk], embedder: Callable[[list], np.ndarray], index: str = "flat",
                 batch_size: int = 256, **index_kwargs: Any) -> None:
        self.chunks, self.embedder = list(chunks), embedder
        vecs = np.concatenate([self._embed([c.text for c in self.chunks[i:i + batch_size]])
                               for i in range(0, len(self.chunks), batch_size)]) if self.chunks else np.zeros((0, 1))
        self.store = VectorStore(vecs.shape[1], "cosine", index, **index_kwargs)
        if len(vecs):
            self.store.add(vecs, ids=list(range(len(self.chunks))),
                           metadata=[{"doc_id": c.doc_id, **c.metadata} for c in self.chunks])

    def _embed(self, texts: list) -> np.ndarray:
        v = np.asarray(self.embedder(texts))
        if v.ndim != 2 or len(v) != len(texts):
            raise ValueError(f"the embedder must return one row per text: got shape {v.shape} for {len(texts)} texts")
        return v

    def search(self, query: str, k: int = 5, where: Any = None) -> list[tuple[int, float]]:
        if not self.chunks:
            return []
        v = self._embed([query])[0]
        if not v.any():  # an empty query, or no word in it: every chunk would score 0
            return []
        hits = self.store.search(v, k, where)
        return [(int(i), s) for i, s, _ in hits]


class HybridRetriever:
    """BM25 + dense retrieval fused with reciprocal rank fusion: ``sum 1 / (rrf_k + rank)``."""

    def __init__(self, chunks: Sequence[Chunk], embedder: Optional[Callable] = None, rrf_k: int = 60,
                 weights: tuple[float, float] = (1.0, 1.0), index: str = "flat") -> None:
        self.chunks = list(chunks)
        self.bm25 = BM25([c.text for c in self.chunks])
        self.dense = DenseRetriever(self.chunks, embedder or HashingEmbedder(), index=index)
        self.rrf_k, self.weights = rrf_k, weights

    def search(self, query: str, k: int = 5, candidates: int = 50) -> list[tuple[int, float]]:
        candidates = max(candidates, _check_k(k))
        fused: dict[int, float] = {}
        for w, ranking in zip(self.weights, (self.bm25.search(query, candidates),
                                             self.dense.search(query, candidates))):
            for rank, (i, _) in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + w / (self.rrf_k + rank + 1)
        return sorted(fused.items(), key=lambda kv: -kv[1])[:k]


DEFAULT_TEMPLATE = ("Answer the question using only the sources below. Cite sources as [n]. If the sources do not "
                    "contain the answer, say so.\n\n{sources}\n\nQuestion: {question}\nAnswer:")


@dataclass
class Answer:
    text: str
    sources: list
    prompt: str


class RAGPipeline:
    def __init__(self, retriever: Any, generator: Callable[[str], str], template: str = DEFAULT_TEMPLATE,
                 max_context_chars: int = 6000) -> None:
        self.retriever, self.generator, self.template = retriever, generator, template
        self.max_context_chars = max_context_chars

    def build_prompt(self, question: str, k: int = 4) -> tuple[str, list[Chunk]]:
        hits = self.retriever.search(question, k)
        chunks, parts, used = [], [], 0
        for n, (i, _) in enumerate(hits, 1):
            c = self.retriever.chunks[i]
            block = f"[{n}] ({c.doc_id}) {c.text}"
            if used + len(block) > self.max_context_chars and chunks:
                break
            parts.append(block)
            chunks.append(c)
            used += len(block)
        return self.template.format(sources="\n\n".join(parts), question=question), chunks

    def __call__(self, question: str, k: int = 4) -> Answer:
        prompt, chunks = self.build_prompt(question, k)
        return Answer(self.generator(prompt), chunks, prompt)


def llm_generator(model: Any, tokenizer: Any, **generate_kwargs: Any) -> Callable[[str], str]:
    """``fn(prompt) -> completion`` using :func:`axyvora.llm.generate` (only the new tokens are returned, without
    the token that ended the text)."""
    from .llm.generation import _config, _eos_set, generate

    def gen(prompt: str) -> str:
        ids = tokenizer.encode(prompt)
        new = [int(t) for t in generate(model, np.asarray(ids), **generate_kwargs)[len(ids):]]
        options = dict(generate_kwargs)
        ends = _eos_set(_config(model, options.pop("config", None), options).eos_token_id)
        return tokenizer.decode(new[:-1] if new and new[-1] in ends else new)

    return gen


def evaluate_retrieval(retriever: Any, queries: Sequence[str], relevant: Sequence[set], k: int = 5,
                       key: Callable[[int], Any] = lambda i: i) -> dict:
    """recall@k, MRR@k and nDCG@k; ``relevant[q]`` is the set of relevant ``key(chunk_index)`` values."""
    if len(queries) != len(relevant):
        raise ValueError(f"queries and relevant differ in length: {len(queries)} and {len(relevant)}")
    rec, rr, ndcg = [], [], []
    for q, rel in zip(queries, relevant):
        got = [key(i) for i, _ in retriever.search(q, k)]
        seen: set = set()
        hits = []  # a relevant item counts once (several chunks may map to the same document)
        for g in got:
            hits.append(g in rel and g not in seen)
            seen.add(g)
        rec.append(len(set(g for g in got if g in rel)) / max(len(rel), 1))
        rr.append(next((1 / (r + 1) for r, h in enumerate(hits) if h), 0.0))
        dcg = sum(1 / math.log2(r + 2) for r, h in enumerate(hits) if h)
        ideal = sum(1 / math.log2(r + 2) for r in range(min(len(rel), k)))
        ndcg.append(dcg / ideal if ideal else 0.0)
    return {f"recall@{k}": float(np.mean(rec)), f"mrr@{k}": float(np.mean(rr)), f"ndcg@{k}": float(np.mean(ndcg))}
