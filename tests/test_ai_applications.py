"""Milestone 6: vector database, RAG, multimodal (ViT / CLIP) and synthetic data."""

import glob
import os
import tracemalloc
import warnings

import numpy as np
import pytest

import axyvora as ax
from axyvora import multimodal as mm
from axyvora import rag
from axyvora import synthetic as syn
from axyvora import vectordb as vdb
from axyvora.data import datasets

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


# --------------------------------------------------------------------------- #
# vector database
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def clustered():
    rng = np.random.default_rng(0)
    centers = rng.standard_normal((20, 32))
    x = (centers[rng.integers(0, 20, 3000)] + 0.5 * rng.standard_normal((3000, 32))).astype(np.float32)
    q = (centers[rng.integers(0, 20, 50)] + 0.5 * rng.standard_normal((50, 32))).astype(np.float32)
    return x, q


@pytest.mark.parametrize("metric", ["cosine", "ip", "l2"])
def test_flat_index_is_exact(clustered, metric):
    x, q = clustered
    idx = vdb.FlatIndex(32, metric)
    idx.add(x[:1500])
    idx.add(x[1500:])
    got, scores = idx.search(q, 7, block=1000)
    if metric == "cosine":
        xn = x / np.linalg.norm(x, axis=1, keepdims=True)
        ref = (q / np.linalg.norm(q, axis=1, keepdims=True)) @ xn.T
    elif metric == "ip":
        ref = q @ x.T
    else:
        ref = -((q[:, None] - x[None]) ** 2).sum(-1)
    truth = np.argsort(-ref, axis=1)[:, :7]
    assert vdb.recall_at_k(got, truth, 7) == 1.0
    np.testing.assert_allclose(scores, np.take_along_axis(ref, got, 1), rtol=1e-4, atol=1e-3)


def test_ivf_and_hnsw_recall(clustered):
    x, q = clustered
    flat = vdb.FlatIndex(32)
    flat.add(x)
    truth, _ = flat.search(q, 10)
    ivf = vdb.IVFIndex(32, nlist=30, nprobe=6)
    ivf.add(x)
    assert vdb.recall_at_k(ivf.search(q, 10)[0], truth, 10) > 0.95
    hnsw = vdb.HNSWIndex(32, M=8, ef_construction=40, ef_search=64)
    hnsw.add(x[:1500])
    sub_truth = vdb.FlatIndex(32)
    sub_truth.add(x[:1500])
    assert vdb.recall_at_k(hnsw.search(q, 10)[0], sub_truth.search(q, 10)[0], 10) > 0.9


@pytest.mark.parametrize("kind", ["flat", "ivf", "hnsw"])
def test_vector_store_filters_delete_and_persist(tmp_path, kind):
    rng = np.random.default_rng(1)
    v = rng.standard_normal((300, 16)).astype(np.float32)
    kw = {"nlist": 8, "nprobe": 8} if kind == "ivf" else ({"M": 8} if kind == "hnsw" else {})
    store = vdb.VectorStore(16, index=kind, **kw)
    store.add(v, ids=[f"d{i}" for i in range(300)], metadata=[{"lang": "en" if i % 3 else "de", "n": i}
                                                              for i in range(300)])
    hits = store.search(v[0], 3)
    assert hits[0][0] == "d0" and hits[0][1] == pytest.approx(1.0, abs=1e-5)
    de = store.search(v[1], 5, where={"lang": "de"})
    assert de and all(m["lang"] == "de" for _, _, m in de)
    assert all(m["n"] > 250 for _, _, m in store.search(v[1], 5, where=lambda m: m["n"] > 250))
    assert all(m["lang"] in ("de", "en") for _, _, m in store.search(v[2], 4, where={"lang": ["de", "en"]}))
    assert store.delete(["d0", "missing"]) == 1 and len(store) == 299
    assert all(i != "d0" for i, _, _ in store.search(v[0], 5))
    with pytest.raises(ValueError, match="already"):
        store.add(v[:1], ids=["d5"])
    store.save(str(tmp_path / "s"))
    loaded = vdb.VectorStore.load(str(tmp_path / "s"))
    assert loaded.search(v[7], 3) == store.search(v[7], 3)
    batch = store.search(v[:2], 2)
    assert len(batch) == 2 and batch[1][0][0] == "d1"


# --------------------------------------------------------------------------- #
# RAG
# --------------------------------------------------------------------------- #
def test_chunking_respects_size_overlap_and_boundaries():
    text = ("Paragraph one is here. It has two sentences.\n\n" * 30).strip()
    spans = rag.chunk_text(text, chunk_size=200, overlap=40)
    assert all(e - s <= 200 for s, e in spans)
    assert spans[0][0] == 0 and spans[-1][1] == len(text)
    assert all(s2 < e1 for (s1, e1), (s2, e2) in zip(spans, spans[1:]))  # overlapping coverage
    assert all(text[e - 2:e] in (". ", "\n\n") or e == len(text) for s, e in spans)  # cut at boundaries
    with pytest.raises(ValueError):
        rag.chunk_text(text, 100, 100)


def test_bm25_scoring_matches_definition():
    texts = ["the cat sat on the mat", "dogs and cats", "a quantum computer"]
    bm = rag.BM25(texts)
    s = bm.scores("cat mat")
    n, avg = 3, 7 / 3  # token counts after stop-word removal: cat sat mat / dogs cats / quantum computer

    def term(tf, df, dl):
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        return idf * tf * 2.5 / (tf + 1.5 * (1 - 0.75 + 0.75 * dl / avg))

    assert s[0] == pytest.approx(term(1, 1, 3) * 2, rel=1e-12) and s[1] == 0 and s[2] == 0
    assert bm.search("quantum", 1)[0][0] == 2 and bm.search("nothing here", 3) == []


def test_hybrid_retrieval_on_project_docs_beats_dense_alone():
    docs = rag.load_documents(sorted(glob.glob(os.path.join(ROOT, "docs", "*.md"))))
    chunks = rag.chunk_documents(docs, 600, 80)
    qs, rel = [], []
    for d in docs:
        for line in d.text.splitlines():
            if line.startswith("## "):
                qs.append(line[3:].strip())
                rel.append({d.id})
    key = lambda i: chunks[i].doc_id  # noqa: E731
    hybrid = rag.HybridRetriever(chunks)
    dense = rag.DenseRetriever(chunks, rag.HashingEmbedder())
    h = rag.evaluate_retrieval(hybrid, qs, rel, k=5, key=key)
    d = rag.evaluate_retrieval(dense, qs, rel, k=5, key=key)
    assert h["recall@5"] > 0.85 and h["recall@5"] >= d["recall@5"]
    assert 0 <= h["ndcg@5"] <= 1 and 0 <= h["mrr@5"] <= 1


@pytest.mark.parametrize("query,expected", [
    ("как сбросить ПАРОЛЬ", "ru"), ("重置密码", "zh"), ("パスワード", "ja"), ("비밀번호", "ko"), ("كلمة المرور", "ar"),
    ("पासवर्ड", "hi"), ("รหัสผ่าน", "th"), ("ändern", "de"), ("a\u0308ndern", "de"), ("STRASSE", "de"), ("istanbul", "tr"),
    ("can't change file", "en")])
def test_retrieval_in_any_script(query, expected):
    texts = {"ru": "Чтобы сбросить пароль, откройте настройки.", "zh": "要重置密码，请打开设置页面。",
             "ja": "パスワードをリセットするには設定を開きます", "ko": "비밀번호를 재설정하려면 설정을 여세요",
             "ar": "لإعادة تعيين كَلِمَة المرور افتح الإعدادات", "hi": "पासवर्ड बदलने के लिए सेटिंग्स खोलें",
             "th": "หากต้องการรีเซ็ตรหัสผ่านให้เปิดการตั้งค่า", "de": "Das Kennwort ändern Sie am Schalter in der Lange Straße.",
             "tr": "İstanbul ofisi hafta içi açıktır", "en": "You can’t change the ﬁle format — sorry."}
    chunks = rag.chunk_documents([rag.Document(i, t) for i, t in texts.items()])
    for retriever in (rag.BM25([c.text for c in chunks]), rag.DenseRetriever(chunks, rag.HashingEmbedder()),
                      rag.HybridRetriever(chunks)):
        assert chunks[retriever.search(query, 1)[0][0]].doc_id == expected


def test_words_do_not_depend_on_the_text_around_them():
    text = "O'Reilly don't snake_case Don'T 3rd x2 U.S."
    words = ["o", "reilly", "don't", "snake", "case", "don", "t", "3rd", "x2", "u", "s"]
    assert rag.tokenize(text) == words
    assert rag.tokenize(text + " — ") == words  # one character outside ASCII
    assert rag.tokenize("The menu", stopwords=False) == ["the", "menu"]


@pytest.mark.parametrize("size,overlap", [(800, 100), (800, 400), (800, 700), (300, 150), (50, 49), (10, 0)])
def test_every_chunk_moves_on(size, overlap):
    """A paragraph that ended inside the overlap gave thousands of chunks, each one character further."""
    rng = np.random.default_rng(0)
    text = "\n\n".join(" ".join("word" for _ in range(n)) + "." for n in rng.integers(20, 120, 40))
    spans = rag.chunk_text(text, size, overlap)
    assert len(spans) < 2.5 * len(text) / (size - overlap)
    assert all(0 < e - s <= size for s, e in spans)
    covered = np.zeros(len(text), bool)
    for s, e in spans:
        covered[s:e] = True
    assert not "".join(c for c, seen in zip(text, covered) if not seen).strip()
    with pytest.raises(ValueError, match="must not be negative"):
        rag.chunk_text(text, size, -1)


def test_retrieval_without_an_answer_and_with_a_large_k():
    chunks = [rag.Chunk(str(i), str(i), f"common word{i}", 0, 1) for i in range(120)]
    hybrid = rag.HybridRetriever(chunks)
    dense = rag.DenseRetriever(chunks, rag.HashingEmbedder())
    for r in (hybrid, dense, hybrid.bm25):
        assert r.search("", 5) == r.search(" ?! ", 5) == r.search("common", 0) == []
        assert sorted(i for i, _ in r.search("common", 1000)) == list(range(120))
        with pytest.raises(ValueError, match="k must not be negative"):
            r.search("common", -1)
    assert len(hybrid.search("common", 100)) == 100  # more than the 50 candidates of each ranking
    empty = rag.HybridRetriever([])
    assert empty.search("common", 3) == []
    answer = rag.RAGPipeline(empty, lambda prompt: "I do not know.")("common")
    assert answer.sources == [] and answer.text == "I do not know."


def test_fused_ranking_keeps_the_order_of_equal_scores():
    """The same text in several files: exact ties in both rankings."""
    chunks = [rag.Chunk(str(i), str(i), "reset the password" if i % 2 else "other text", 0, 1) for i in range(200)]
    hybrid = rag.HybridRetriever(chunks, lambda ts: np.array([[1.0, 0] if "password" in t else [0, 1.0] for t in ts]))
    for k in (1, 3, 40, 100):
        assert [i for i, _ in hybrid.search("password", k)] == list(range(1, 200, 2))[:k]


def test_loading_documents(tmp_path):
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "readme.md").write_text(f"Title {d}", encoding="utf-8-sig")
    (tmp_path / "faq.txt").write_text("Fragen über alles", encoding="utf-8")
    docs = rag.load_documents(sorted(tmp_path.rglob("*.*")))
    paths = [os.path.join(str(tmp_path), *p) for p in (("a", "readme.md"), ("b", "readme.md"), ("faq.txt",))]
    assert [d.id for d in docs] == [paths[0], paths[1], "faq.txt"]  # two files with one name can be told apart
    assert [d.text for d in docs] == ["Title a", "Title b", "Fragen über alles"]
    assert [d.metadata["source"] for d in docs] == paths
    assert rag.load_documents(paths[2])[0].text == rag.load_documents(tmp_path / "faq.txt")[0].text == docs[2].text
    retriever = rag.DenseRetriever(rag.chunk_documents(docs), rag.HashingEmbedder())
    retriever.store.save(str(tmp_path / "store"))  # the metadata of path objects can be saved
    retriever.store = vdb.VectorStore.load(str(tmp_path / "store"))
    assert retriever.search("Title b", 1)[0][0] == 1
    assert retriever.search("Title", 3, where={"doc_id": paths[0]})[0][0] == 0
    (tmp_path / "old.txt").write_bytes("café".encode("latin-1"))
    with pytest.raises(UnicodeDecodeError, match="old.txt"):
        rag.load_documents([tmp_path / "old.txt"])
    assert rag.load_documents([tmp_path / "old.txt"], encoding="latin-1")[0].text == "café"


def test_an_embedder_or_labels_of_the_wrong_size():
    chunks = [rag.Chunk(str(i), str(i), f"word{i}", 0, 1) for i in range(3)]
    for wrong in (np.ones(4), np.ones((2, 4))):
        with pytest.raises(ValueError, match="one row per text"):
            rag.DenseRetriever(chunks, lambda texts, wrong=wrong: wrong)
    with pytest.raises(ValueError, match="differ in length: 2 and 1"):
        rag.evaluate_retrieval(rag.HybridRetriever(chunks), ["word1", "word2"], [{1}])


def test_rag_pipeline_prompt_and_citations():
    docs = [rag.Document("a", "The reset password page is at /account/reset. Codes expire after 15 minutes."),
            rag.Document("b", "Invoices are emailed on the first day of each month.")]
    chunks = rag.chunk_documents(docs, 200, 20)
    seen = {}

    def generator(prompt):
        seen["prompt"] = prompt
        return "Use /account/reset [1]."

    ans = rag.RAGPipeline(rag.HybridRetriever(chunks), generator)("How do I reset my password?", k=1)
    assert ans.sources[0].doc_id == "a" and "[1] (a)" in seen["prompt"] and ans.text.endswith("[1].")
    assert "Question: How do I reset my password?" in ans.prompt


def test_llm_generator_returns_only_new_text():
    from axyvora.llm import CausalLM, GenerationConfig, LLMConfig, generate

    class ByteTokenizer:
        vocab_size = 256

        def encode(self, text):
            return list(text.encode())

        def decode(self, ids):
            return bytes(ids).decode("utf-8", errors="replace")

    tok = ByteTokenizer()
    ax.manual_seed(0)
    m = CausalLM(LLMConfig(arch="llama", vocab_size=tok.vocab_size, hidden_size=32, intermediate_size=64,
                           num_layers=1, num_heads=2, num_kv_heads=1, max_position_embeddings=256))
    out = rag.llm_generator(m, tok, max_new_tokens=5, eos_token_id=None)("hello")
    assert isinstance(out, str) and not out.startswith("hello")

    # The token that ends the text is not part of the answer.
    sampling = {"max_new_tokens": 6, "do_sample": True, "seed": 1}
    new = generate(m, np.array(tok.encode("hello")), eos_token_id=None, **sampling)[5:].tolist()
    end = new[3]
    expected = tok.decode(new[:new.index(end)])
    assert rag.llm_generator(m, tok, eos_token_id=end, **sampling)("hello") == expected
    assert rag.llm_generator(m, tok, config=GenerationConfig(eos_token_id=[end], **sampling))("hello") == expected
    m.config.eos_token_id = end
    assert rag.llm_generator(m, tok, **sampling)("hello") == expected
    assert rag.llm_generator(m, tok, eos_token_id=None, **sampling)("hello") == tok.decode(new)


# --------------------------------------------------------------------------- #
# multimodal
# --------------------------------------------------------------------------- #
def test_clip_loss_matches_torch():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((6, 8)), rng.standard_normal((6, 8))
    ours = mm.clip_loss(ax.tensor(a), ax.tensor(b), 10.0).item()
    ta, tb = torch.nn.functional.normalize(torch.tensor(a), dim=-1), torch.nn.functional.normalize(torch.tensor(b),
                                                                                                    dim=-1)
    lg, lab = ta @ tb.T * 10, torch.arange(6)
    ref = (torch.nn.functional.cross_entropy(lg, lab) + torch.nn.functional.cross_entropy(lg.T, lab)) / 2
    assert ours == pytest.approx(ref.item(), rel=1e-9)


def test_vit_shapes_and_classifier():
    ax.manual_seed(0)
    vit = mm.VisionTransformer(16, 4, 3, dim=32, depth=1, heads=4, num_classes=5)
    x = ax.tensor(np.random.default_rng(0).standard_normal((2, 3, 16, 16)).astype(np.float32))
    assert vit(x).shape == (2, 5) and vit.patch.num_patches == 16
    txt = mm.TextEncoder(50, 32, 1, 4, 10)
    ids = np.array([[1, 2, 3, 0, 0], [4, 5, 0, 0, 0]])
    e1 = txt(ids).numpy()
    ids2 = ids.copy()
    ids2[0, 4] = 0  # padding stays padding
    np.testing.assert_allclose(txt(ids2).numpy(), e1)
    with pytest.raises(ValueError):
        mm.VisionTransformer(15, 4)


def test_clip_learns_zero_shot_digits():
    words = "zero one two three four five six seven eight nine".split()
    x, y = datasets.make_digits(1600, size=16, seed=0)
    x = x.reshape(-1, 1, 16, 16).astype(np.float32)
    ids = mm.char_tokenize([f"the digit {words[c]}" for c in y], 20)
    ax.manual_seed(0)
    clip = mm.CLIP(mm.VisionTransformer(16, 4, 1, dim=48, depth=1, heads=4), mm.TextEncoder(257, 48, 1, 4, 20), 32)
    opt = ax.optim.AdamW(clip.parameters(), lr=3e-3, weight_decay=0.01)
    for ep in range(8):
        perm = np.random.default_rng(ep).permutation(1400)
        for s in range(0, 1400, 32):
            i = perm[s:s + 32]
            loss = clip.loss(x[i], ids[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    probs = clip.zero_shot(x[1400:], mm.char_tokenize([f"the digit {w}" for w in words], 20))
    assert probs.shape == (200, 10) and np.allclose(probs.sum(1), 1, atol=1e-5)
    assert (probs.argmax(1) == y[1400:]).mean() > 0.3  # chance is 0.1


# --------------------------------------------------------------------------- #
# synthetic data
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def table():
    rng = np.random.default_rng(0)
    n = 3000
    age = rng.normal(40, 12, n).clip(18, 90).round().astype(int)
    income = np.exp(9 + 0.02 * age + 0.4 * rng.standard_normal(n))
    city = rng.choice(["NYC", "SF", "LA", "Austin"], n, p=[0.4, 0.2, 0.3, 0.1])
    label = (income > np.median(income)).astype(int)
    return {"age": age, "income": income, "city": city, "label": label}


def test_ndtri_matches_scipy():
    st = pytest.importorskip("scipy.stats")
    p = np.linspace(1e-6, 1 - 1e-6, 2001)
    np.testing.assert_allclose(syn._ndtri(p), st.norm.ppf(p), atol=1e-8)


def test_gaussian_copula_fidelity_types_and_privacy(table):
    tr = {k: v[:2000] for k, v in table.items()}
    te = {k: v[2000:] for k, v in table.items()}
    fake = syn.GaussianCopula(categorical=["label"]).fit(tr).sample(2000, seed=1)
    assert fake["age"].dtype.kind == "i" and set(fake["city"]) <= set(table["city"])
    assert fake["income"].min() >= tr["income"].min() and fake["income"].max() <= tr["income"].max()
    rep = syn.fidelity_report(tr, fake)
    assert rep["mean_ks"] < 0.05 and rep["mean_tvd"] < 0.05 and rep["correlation_gap"] < 0.08
    np.testing.assert_allclose(np.corrcoef(fake["age"], np.log(fake["income"]))[0, 1],
                               np.corrcoef(tr["age"], np.log(tr["income"]))[0, 1], atol=0.1)
    from axyvora.ml import DecisionTreeClassifier

    util = syn.tstr(tr, fake, te, "label", lambda: DecisionTreeClassifier(max_depth=5))
    assert util["tstr_accuracy"] > 0.85 and util["utility_ratio"] > 0.85  # monotone relation: copula captures it
    dcr = syn.distance_to_closest_record(tr, fake)
    assert dcr["exact_copies"] == 0 and dcr["ratio"] > 0.5
    assert syn.fidelity_report(tr, syn.GaussianCopula().fit(tr).sample(2000, seed=2))["mean_ks"] < 0.05


def _customers(n=2500, seed=0):
    rng = np.random.default_rng(seed)
    return {"age": rng.integers(18, 90, n), "income": rng.lognormal(10, 1, n), "city": rng.choice(["a", "b", "c"], n)}


def test_every_copied_record_is_counted():
    real = _customers()
    fake = {k: np.concatenate([v[:1500], w[:700]]) for (k, v), w in zip(real.items(), _customers(seed=1).values())}
    report = syn.distance_to_closest_record(real, fake, max_rows=500)
    assert report["exact_copies"] == 1500 and report["ratio"] < 1
    copies = syn.distance_to_closest_record(real, {k: v[:300] for k, v in real.items()}, max_rows=2500)
    assert copies["synthetic_to_real_median"] == 0 and copies["exact_copies"] == 300


def test_tables_with_missing_values_and_other_containers():
    rng = np.random.default_rng(2)
    table = _customers()
    table["income"] = np.where(rng.random(2500) < 0.1, np.nan, table["income"])
    table["city"] = np.array([None if u < 0.1 else str(c) for u, c in zip(rng.random(2500), table["city"])], object)
    table["paid"] = rng.random(2500) < 0.3
    table["constant"] = np.ones(2500)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fake = syn.GaussianCopula().fit(table).sample(2000, seed=0)
        report = syn.fidelity_report(table, fake)
        closest = syn.distance_to_closest_record(table, fake)
    assert set(fake["city"]) == {None, "a", "b", "c"} and fake["paid"].dtype == bool
    assert np.isnan(fake["income"]).mean() == pytest.approx(0.1, abs=0.03)
    assert report["mean_tvd"] < 0.03 and report["mean_ks"] < 0.04 and report["correlation_gap"] < 0.05
    assert np.isfinite(list(closest.values())).all()

    class Frame(dict):  # like a pandas DataFrame, where .values is an array
        values = None

    again = syn.GaussianCopula().fit(Frame(table)).sample(2000, seed=0)
    np.testing.assert_array_equal(again["age"], fake["age"])
    for bad, match in (({}, "at least one column"), ({"a": []}, "at least one column"),
                       ({"a": [1, 2, 3], "b": [1]}, "differ in length")):
        with pytest.raises(ValueError, match=match):
            syn.GaussianCopula().fit(bad)
    with pytest.raises(RuntimeError, match="fit"):
        syn.GaussianCopula().sample(3)


def test_smote_neighbours_without_all_distances_at_once():
    rng = np.random.default_rng(0)
    pts = 1e6 + rng.normal(size=(300, 5))
    d = ((pts[:, None] - pts[None]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    np.testing.assert_array_equal(syn._neighbours(pts, 4), np.argsort(d, axis=1)[:, :4])
    same = syn._neighbours(np.ones((9, 2)), 3)
    assert same.shape == (9, 3) and not (same == np.arange(9)[:, None]).any()
    X = rng.normal(size=(8000, 20))
    tracemalloc.start()
    Xr, yr = syn.smote(X, np.arange(8000) >= 5000)  # 3000 x 3000 x 20 differences are 1.4 GB
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 300e6 and np.bincount(yr).tolist() == [5000, 5000] and len(Xr) == 10000
    with pytest.raises(ValueError, match="NaN"):
        syn.smote([[1.0], [np.nan], [2.0]], [0, 1, 0])
    with pytest.raises(ValueError, match="k must be"):
        syn.smote([[1.0], [3.0], [2.0]], [0, 1, 0], k=0)


def test_smote_balances_with_interpolated_points():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 2))
    y = (np.arange(300) < 30).astype(int)
    Xr, yr = syn.smote(X, y, k=5)
    assert np.bincount(yr).tolist() == [270, 270]
    new = Xr[300:]
    mins, maxs = X[y == 1].min(0), X[y == 1].max(0)
    assert ((new >= mins - 1e-9) & (new <= maxs + 1e-9)).all()  # inside the minority class's bounding box
    assert syn.ks_statistic(np.arange(100), np.arange(100)) == 0
