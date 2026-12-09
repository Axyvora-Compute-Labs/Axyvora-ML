"""Retrieval-augmented generation over this project's documentation, plus vector search and watermarks.

1. index docs/*.md: chunking, BM25, hashed dense embeddings, hybrid fusion; evaluate with the section
   headings as queries (the right answer is the document the heading came from);
2. approximate nearest-neighbour search: IVF and HNSW recall@10 against exact search;
3. a RAG prompt with numbered, cited sources (any generator: here a stub; ``rag.llm_generator`` for a CausalLM);
4. a statistically detectable text watermark on generated tokens, and a signed lineage record.
Run: python examples/32_rag_vector_search.py

Expected output (Apple M2, ~21 s, mostly building HNSW in pure Python):
    retrieval recall@5: BM25 0.95, dense 0.87, hybrid 0.96 (110 queries, 279 chunks)
    recall@10: IVF(nprobe=4) 1.00, HNSW(ef=64) 1.00
    watermark z-score 13.1 (unmarked -2.4)
"""

import glob
import os

import numpy as np

import axyvora as ax
from axyvora import rag
from axyvora import vectordb as vdb
from axyvora import watermark as W
from axyvora.llm import CausalLM, LLMConfig, generate

# the documentation of this project: next to the examples folder of a checkout or of the source archive,
# or under the current directory (a notebook cell has no __file__)
here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
candidates = [os.path.join(here, "..", "docs"), os.path.join(here, "docs"), "docs"]
docs_dir = next((d for d in candidates if glob.glob(os.path.join(d, "*.md"))), None)
if docs_dir is None:
    raise SystemExit("this example indexes the project's documentation (docs/*.md): run it from a checkout or the "
                     "extracted source archive, or from a folder that contains docs/")
docs = rag.load_documents(sorted(glob.glob(os.path.join(docs_dir, "*.md"))))
chunks = rag.chunk_documents(docs, 600, 80)
queries, relevant = [], []
for d in docs:
    for line in d.text.splitlines():
        if line.startswith("## "):
            queries.append(line[3:].strip())
            relevant.append({d.id})


class BM25Retriever:
    def __init__(self):
        self.bm25 = rag.BM25([c.text for c in chunks])

    def search(self, q, k):
        return self.bm25.search(q, k)


key = lambda i: chunks[i].doc_id  # noqa: E731
scores = {name: rag.evaluate_retrieval(r, queries, relevant, k=5, key=key)["recall@5"]
          for name, r in (("BM25", BM25Retriever()), ("dense", rag.DenseRetriever(chunks, rag.HashingEmbedder())),
                          ("hybrid", rag.HybridRetriever(chunks)))}
print("retrieval recall@5: " + ", ".join(f"{k} {v:.2f}" for k, v in scores.items())
      + f" ({len(queries)} queries, {len(chunks)} chunks)")
assert scores["hybrid"] >= scores["dense"] and scores["hybrid"] > 0.85

# 2. ANN indexes ------------------------------------------------------------------ #
rng = np.random.default_rng(0)
centers = rng.standard_normal((50, 64))
xs = (centers[rng.integers(0, 50, 10000)] + 0.5 * rng.standard_normal((10000, 64))).astype(np.float32)
qs = (centers[rng.integers(0, 50, 100)] + 0.5 * rng.standard_normal((100, 64))).astype(np.float32)
flat = vdb.FlatIndex(64)
flat.add(xs)
truth = flat.search(qs, 10)[0]
ivf = vdb.IVFIndex(64, nlist=64, nprobe=4)
ivf.add(xs)
hnsw = vdb.HNSWIndex(64, M=12, ef_construction=64, ef_search=64)
hnsw.add(xs)
r_ivf, r_hnsw = vdb.recall_at_k(ivf.search(qs, 10)[0], truth, 10), vdb.recall_at_k(hnsw.search(qs, 10)[0], truth, 10)
print(f"recall@10: IVF(nprobe=4) {r_ivf:.2f}, HNSW(ef=64) {r_hnsw:.2f}")
assert r_ivf > 0.9 and r_hnsw > 0.9

# 3. RAG prompt ------------------------------------------------------------------------ #
pipe = rag.RAGPipeline(rag.HybridRetriever(chunks), generator=lambda prompt: "(an LLM answer citing [1])")
answer = pipe("How do I export a model to ONNX?", k=3)
print("sources:", [c.doc_id for c in answer.sources])
assert any(c.doc_id == "onnx.md" for c in answer.sources)

# 4. watermark + lineage ------------------------------------------------------------------ #
ax.manual_seed(0)
lm = CausalLM(LLMConfig(arch="llama", vocab_size=500, hidden_size=64, intermediate_size=128, num_layers=2, num_heads=4,
                        num_kv_heads=2, max_position_embeddings=512))
for p in lm.parameters():
    p.data *= 3
wm = W.TextWatermark(500, key="team-secret")
marked = generate(lm, np.array([1, 2, 3]), max_new_tokens=200, do_sample=True, seed=0, eos_token_id=None,
                  logits_processors=[wm])
plain = generate(lm, np.array([1, 2, 3]), max_new_tokens=200, do_sample=True, seed=0, eos_token_id=None)
z1, z0 = wm.detect(marked[3:], prefix_token=3)["z_score"], wm.detect(plain[3:], prefix_token=3)["z_score"]
print(f"watermark z-score {z1:.1f} (unmarked {z0:.1f})")
assert z1 > 4 > z0
record = W.LineageRecord.create(lm, params={"vocab": 500}, notes="example model").sign("registry-key")
assert record.verify("registry-key", lm)
