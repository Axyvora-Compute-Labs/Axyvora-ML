"""The vector store under real use: filters, bad input, interrupted work, threads and damaged files."""

import copy
import os
import pickle
import threading
import time

import numpy as np
import pytest

from axyvora import vectordb as vdb

KINDS = {"flat": {}, "ivf": {"nlist": 12, "nprobe": 2}, "hnsw": {"M": 6, "ef_construction": 30, "ef_search": 20}}
every_index = pytest.mark.parametrize("kind", list(KINDS))


def _data(n, dim=8, seed=0):
    return np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)


def _store(kind, x, metric="cosine", **kwargs):
    store = vdb.VectorStore(x.shape[1], metric, kind, **KINDS[kind])
    store.add(x, **kwargs)
    return store


def _exact(x, q, k, metric):
    """Row numbers and scores of the k best rows, in float64."""
    x, q = np.asarray(x, np.float32).astype(np.float64), np.asarray(q, np.float32).astype(np.float64)
    if metric == "cosine":
        x, q = x / np.linalg.norm(x, axis=1, keepdims=True), q / np.linalg.norm(q)
    scores = -((x - q) ** 2).sum(1) if metric == "l2" else x @ q
    rows = np.argsort(-scores, kind="stable")[:k]
    return rows, scores[rows]


# --------------------------------------------------------------------------- #
# results
# --------------------------------------------------------------------------- #
@every_index
def test_a_filter_returns_k_hits_whenever_k_vectors_match(kind):
    x = _data(400)
    store = _store(kind, x, metadata=[{"g": i % 80, "half": i % 2} for i in range(400)])
    for k, where, matches in [(3, {"g": 7}, 5), (5, {"g": 7}, 5), (50, {"g": 7}, 5), (5, {"g": [7, 9]}, 10),
                              (5, lambda m: m["g"] == 11, 5), (5, {"g": -1}, 0), (20, {"half": 1}, 200)]:
        hits = store.search(x[1], k, where=where)
        assert len(hits) == min(k, matches) == len({i for i, _, _ in hits})
        check = where if callable(where) else lambda m: all(m[a] in (b if isinstance(b, list) else [b])
                                                            for a, b in where.items())
        assert all(check(m) for _, _, m in hits)
        assert [s for _, s, _ in hits] == sorted((s for _, s, _ in hits), reverse=True)
    store.delete(list(range(390)))  # few live vectors among many deleted ones
    assert sorted(i for i, _, _ in store.search(x[1], 10)) == list(range(390, 400))


@every_index
def test_more_hits_than_vectors_and_other_values_of_k(kind):
    x = _data(30)
    store = _store(kind, x)
    assert sorted(i for i, _, _ in store.search(x[0], 1000)) == list(range(30))
    assert store.search(x[0], 0) == []
    assert len(store.search(x[0], 10 ** 12)) == 30  # must not reserve room for 10^12 hits
    with pytest.raises(ValueError, match="k must not be negative"):
        store.search(x[0], -1)


def test_hnsw_uses_its_graph_after_a_delete_and_with_a_broad_filter(monkeypatch):
    x = _data(400)
    store = _store("hnsw", x, metadata=[{"half": i % 2} for i in range(400)])
    store.delete([0])
    monkeypatch.setattr(vdb.FlatIndex, "search", lambda *a, **k: pytest.fail("scanned all vectors"))
    for where in (None, {"half": 1}):
        alive = np.array([i for i in range(1, 400) if where is None or i % 2])
        found = [[i for i, _, _ in store.search(q, 5, where)] for q in x[:20]]
        truth = [alive[_exact(x[alive], q, 5, "cosine")[0]] for q in x[:20]]
        assert vdb.recall_at_k(found, truth, 5) > 0.95


@pytest.mark.parametrize("offset,spread", [(0, 1), (52.5, 0.01), (1000, 0.1)])
@every_index
def test_l2_far_from_the_origin(kind, offset, spread):
    """Coordinates, timestamps, raw pixels: |x|^2 is far larger than the distances."""
    x = (offset + spread * _data(500, 3).astype(np.float64)).astype(np.float32)
    index = {"flat": vdb.FlatIndex(3, "l2"), "ivf": vdb.IVFIndex(3, "l2", nlist=8, nprobe=8),
             "hnsw": vdb.HNSWIndex(3, "l2", M=8, ef_construction=40)}[kind]
    index.add(x)
    queries = x[:40]
    found, scores = index.search(queries, 5)
    exact = [_exact(x, q, 5, "l2") for q in queries]
    recall = vdb.recall_at_k(found, [rows for rows, _ in exact], 5)
    assert recall > 0.97 if kind == "hnsw" else recall == 1.0
    if kind != "hnsw":
        np.testing.assert_allclose(scores, [s for _, s in exact], rtol=1e-5, atol=1e-12)


def test_equal_scores_come_in_the_order_in_which_they_were_added():
    rng = np.random.default_rng(0)
    scores = rng.integers(0, 6, (30, 200)).astype(np.float32)  # many ties, also at the cut
    scores[5], scores[6, 7:], scores[7] = 3, -np.inf, -np.inf
    for k in (1, 2, 7, 199, 200, 300):
        found, best = vdb._topk(scores, k)
        expected = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        np.testing.assert_array_equal(best, np.take_along_axis(scores, expected, 1))
        hit = best > -np.inf  # the others are filtered out, their order means nothing
        np.testing.assert_array_equal(found[hit], expected[hit])
    x = np.repeat(_data(20), 30, axis=0)
    index = vdb.FlatIndex(8, "l2")
    index.add(x)
    for k in (1, 29, 31):
        expected = [np.concatenate([np.arange(i, i + 30), _exact(x, x[i], 60, "l2")[0][30:]])[:k]
                    for i in range(0, 600, 30)]
        np.testing.assert_array_equal(index.search(x[::30], k)[0], expected)


def test_ivf_finds_the_largest_inner_products():
    """Item factors of a recommender: the norms differ, so the closest partition is not the best one."""
    rng = np.random.default_rng(0)
    mix = rng.standard_normal((6, 32))
    items = rng.standard_normal((3000, 6)) @ mix * np.exp(0.4 * rng.standard_normal((3000, 1)))
    users = rng.standard_normal((100, 6)) @ mix
    index = vdb.IVFIndex(32, "ip", nlist=48, nprobe=8)
    index.add(items)
    truth = [_exact(items, u, 10, "ip")[0] for u in users]
    assert vdb.recall_at_k(index.search(users, 10)[0], truth, 10) > 0.75


def test_ivf_filled_one_by_one_gets_all_its_partitions():
    x = _data(300)
    index = vdb.IVFIndex(8, nlist=16, nprobe=16)
    for v in x:
        index.add(v)
    assert len(index.centroids) == 16 and len(index.assign) == 300
    truth = [_exact(x, q, 5, "cosine")[0] for q in x[:20]]
    assert vdb.recall_at_k(index.search(x[:20], 5)[0], truth, 5) == 1.0


def test_cosine_of_tiny_and_huge_vectors():
    for scale in (1e-38, 1e-20, 1.0, 1e20, 1e37):
        store = vdb.VectorStore(2)
        store.add([[3 * scale, 4 * scale], [0, 0]])
        (first, score, _), (_, zero, _) = store.search([4 * scale, 3 * scale], 2)
        assert first == 0 and score == pytest.approx(0.96, abs=1e-4) and zero == 0


def test_recall_when_there_are_fewer_vectors_than_k():
    assert vdb.recall_at_k(np.array([[1, 0, -1]]), np.array([[0, 1]]), 3) == 1.0
    assert vdb.recall_at_k([[1, 2]], [[1, 5]], 2) == 0.5


# --------------------------------------------------------------------------- #
# input that cannot be used
# --------------------------------------------------------------------------- #
@every_index
def test_an_empty_store(kind, tmp_path):
    store = vdb.VectorStore(4, index=kind, **KINDS[kind])
    assert store.add(np.zeros((0, 4))) == [] == store.add([])
    store.save(str(tmp_path / "s"))
    for s in (store, vdb.VectorStore.load(str(tmp_path / "s"))):
        assert len(s) == 0 and s.search(np.ones(4)) == [] and s.search(np.ones((2, 4)), where={"a": 1}) == [[], []]
        assert s.add(np.eye(4)) == [0, 1, 2, 3]
        assert s.search([0, 1, 0, 0], 1)[0][0] == 1


@every_index
def test_queries_that_cannot_be_answered_are_refused(kind):
    store = _store(kind, _data(20))
    for bad in (np.ones(5), np.ones((2, 5)), np.ones((1, 1, 8)), 1.0, []):
        with pytest.raises(ValueError, match="queries of dimension 8"):
            store.search(bad)
    with pytest.raises(ValueError, match="queries contain NaN"):
        store.search([np.nan] * 8)


@every_index
def test_a_failed_add_changes_nothing(kind, tmp_path, monkeypatch):
    x = _data(60)
    # Before the first add, too: a rejected batch must not decide how the index is partitioned.
    fresh = vdb.VectorStore(8, index=kind, **KINDS[kind])
    with pytest.raises(ValueError):
        fresh.add(np.ones((3, 5)))
    fresh.add(x[:40])
    store = _store(kind, x[:40])
    assert fresh.search(x[:9], 5) == store.search(x[:9], 5)
    before = store.search(x[:9], 5)
    nan = x[40:].copy()
    nan[3, 2] = np.nan
    new = [f"n{i}" for i in range(20)]
    for error, match, args in [
            (ValueError, r"NaN or infinite values \(rows \[3\]\)", (nan,)), (ValueError, "dimension 8", (x[40:, :5],)),
            (ValueError, "dimension 8", (3.0,)),
            (ValueError, "too large|NaN or inf", (x[40:].astype(np.float64) * 1e39,)),
            (ValueError, "differ in length: 3 and 20", (x[40:], new[:3])),
            (ValueError, "metadata and vectors differ in length: 1 and 20", (x[40:], new, [{}])),
            (ValueError, "more than once", (x[40:42], ["a", "a"])),
            (ValueError, r"already present: \[7\]", (x[40:42], ["a", 7])),
            (TypeError, "unhashable", (x[40:41], [["a"]])), (TypeError, None, (x[40:41], ["a"], [5]))]:
        with np.errstate(over="ignore"), pytest.raises(error, match=match):
            store.add(*args)
        assert len(store) == len(store.index) == len(store.ids) == len(store.metadata) == 40
    if kind != "flat":  # Ctrl-C in the middle of the slow part
        name = {"ivf": "_nearest", "hnsw": "_select"}[kind]
        owner, calls = vdb if kind == "ivf" else vdb.HNSWIndex, []

        def interrupted(*args, _original=getattr(owner, name)):
            calls.append(1)
            if len(calls) == (1 if kind == "ivf" else 30):
                raise KeyboardInterrupt
            return _original(*args)

        with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
            m.setattr(owner, name, interrupted)
            store.add(x[40:], new)
    after = store.search(x[:9], 5)
    assert [[(i, m) for i, _, m in row] for row in after] == [[(i, m) for i, _, m in row] for row in before]
    # BLAS may round the last digit differently for arrays in another place in memory
    np.testing.assert_allclose([[s for _, s, _ in row] for row in after], [[s for _, s, _ in row] for row in before],
                               rtol=1e-6, atol=1e-6)
    store.add(x[40:], new)
    store.save(str(tmp_path / "s"))
    for s in (store, vdb.VectorStore.load(str(tmp_path / "s"))):
        assert len(s) == 60 and s.search(x[45], 1)[0][0] == "n5" and s.search(x[7], 1)[0][0] == 7


def test_ids_given_by_the_user_and_automatic_ones():
    x = _data(9)
    store = vdb.VectorStore(8)
    assert store.add(x[:2], ids=np.array([1, 3])) == [1, 3]
    assert store.add(x[2:5]) == [2, 4, 5]  # numbers that are taken are left out
    assert store.add(x[5], ids="one id") == ["one id"]
    assert store.delete("one id") == 1 and store.delete(np.array([1, 77])) == 1
    assert store.add(x[6:7]) == [6] and store.add(x[7:8], ids=[1]) == [1]
    assert store.search(x[7], 1)[0][0] == 1 and len(store) == 6


# --------------------------------------------------------------------------- #
# deleted vectors
# --------------------------------------------------------------------------- #
@every_index
def test_deleted_vectors_are_dropped_from_memory(kind):
    x = _data(2300, 4)
    store = _store(kind, x[:1500], ids=[f"d{i}" for i in range(1500)])
    tuned = {"ivf": "nprobe", "hnsw": "ef_search"}.get(kind)
    if tuned:
        setattr(store.index, tuned, 300)
    store.delete([f"d{i}" for i in range(1000)])
    assert len(store.index) == 1500  # not worth it yet
    store.delete([f"d{i}" for i in range(1000, 1200)])
    assert len(store) == len(store.index) == len(store.ids) == len(store.metadata) == 300
    assert not tuned or getattr(store.index, tuned) == 300
    truth = [[f"d{1200 + r}" for r in _exact(x[1200:1500], q, 5, "cosine")[0]] for q in x[:20]]
    assert vdb.recall_at_k([[h[0] for h in row] for row in store.search(x[:20], 5)], truth, 5) > 0.97
    assert store.delete(["d5"]) == 0 and store.add(x[5:6], ids=["d5"]) == ["d5"]
    assert store.add(x[1500:1502]) == [1501, 1502]  # an automatic id is never used twice


def test_adding_one_by_one_does_not_copy_everything_each_time():
    store, buffers = vdb.VectorStore(8), set()
    for v in _data(2000):
        store.add(v)
        buffers.add(store.index.vectors.__array_interface__["data"][0])
    assert len(buffers) < 40


# --------------------------------------------------------------------------- #
# threads
# --------------------------------------------------------------------------- #
@every_index
def test_a_search_waits_for_an_add_that_is_under_way(kind):
    x = _data(60)
    store = _store(kind, x[:50])
    add, half_way = store.index.add, threading.Event()

    def slow_add(v):
        add(v)
        half_way.set()  # the index has the vectors, the store does not know their ids yet
        time.sleep(0.2)

    store.index.add = slow_add
    writer = threading.Thread(target=store.add, args=(x[50:],))
    writer.start()
    assert half_way.wait(10)
    assert store.search(x[55], 1)[0][0] == 55
    writer.join()


@every_index
def test_threads_that_add_delete_and_search(kind):
    x = _data(400)
    store = _store(kind, x[:100], ids=list(range(100)), metadata=[{"id": i} for i in range(100)])
    errors, done = [], threading.Event()

    def guarded(work):
        try:
            work()
        except BaseException as e:
            errors.append(e)
            done.set()

    def search():
        rng = np.random.default_rng(threading.get_ident() % 1000)
        while not done.is_set():
            hits = store.search(x[rng.integers(400)], 5, where=None if rng.random() < 0.7 else lambda m: m["id"] % 2)
            assert len(hits) == 5 == len({h[0] for h in hits}) and all(h[0] == h[2]["id"] for h in hits)

    def change(first):
        for i in range(first, 400, 2):
            store.add(x[i], ids=[i], metadata=[{"id": i}])
            assert store.delete([i - 100]) == 1

    readers = [threading.Thread(target=guarded, args=(search,)) for _ in range(3)]
    writers = [threading.Thread(target=guarded, args=(lambda first=first: change(first),)) for first in (100, 101)]
    for t in readers + writers:
        t.start()
    for t in writers:
        t.join(60)
    done.set()
    for t in readers:
        t.join(60)
    assert not errors and not any(t.is_alive() for t in readers + writers)
    assert sorted(i for i, a in zip(store.ids, store.alive) if a) == list(range(300, 400))
    assert [store.search(x[i], 1)[0][0] for i in range(300, 400, 9)] == list(range(300, 400, 9))


def test_a_filter_may_search_the_store_but_not_change_it():
    x = _data(20)
    store = _store("flat", x)
    assert len(store.search(x[0], 3, where=lambda m: bool(store.search(x[1], 1)))) == 3
    for change in (lambda m: store.delete([1]), lambda m: store.add(x[0])):
        with pytest.raises(RuntimeError, match="must not change the store"):
            store.search(x[0], 3, where=change)
    assert store.delete([1]) == 1 and len(store) == 19  # nothing is left locked


# --------------------------------------------------------------------------- #
# files
# --------------------------------------------------------------------------- #
@every_index
def test_round_trip_and_adding_afterwards(kind, tmp_path):
    x = _data(300)
    ids = [("page", 1), "héllo", np.int64(5), 2.5] + [f"d{i}" for i in range(4, 200)]
    meta = [{"n": np.int32(i), "v": np.arange(2), "tags": ["a", "ü"], "none": None} for i in range(200)]
    store = _store(kind, x[:200], "l2", ids=ids, metadata=meta)
    store.delete(["héllo"])
    path = str(tmp_path / "a folder" / "ü")
    store.save(path)
    loaded = vdb.VectorStore.load(path)
    assert loaded.ids[:4] == [("page", 1), "héllo", 5, 2.5] and len(loaded) == 199
    assert loaded.metadata[2] == {"n": 2, "v": [0, 1], "tags": ["a", "ü"], "none": None}
    copies = [loaded, copy.deepcopy(store), pickle.loads(pickle.dumps(store))]
    for part in (x[200:201], x[201:]):
        store.add(part)
    expected = [[h[:2] for h in row] for row in store.search(x, 5)]
    for s in copies:  # adding goes on as if the store had never been saved
        for part in (x[200:201], x[201:]):
            s.add(part)
        assert s.ids == store.ids
        assert [[h[:2] for h in row] for row in s.search(x, 5)] == expected
    assert sorted(os.listdir(path)) == ["index.npz", "store.json"]


@every_index
def test_a_save_that_fails_keeps_the_previous_store(kind, tmp_path, monkeypatch):
    x, path = _data(50), str(tmp_path / "s")
    _store(kind, x[:20], ids=[f"old{i}" for i in range(20)]).save(path)

    def is_old():
        s = vdb.VectorStore.load(path)
        return len(s) == 20 and s.search(x[3], 1)[0][0] == "old3" and len(os.listdir(path)) == 2

    bad = _store(kind, x, metadata=[{"when": {1, 2}} for _ in x])
    with pytest.raises(TypeError, match="JSON values"):
        bad.save(path)
    assert is_old()
    new = _store(kind, x, ids=[f"new{i}" for i in range(50)])

    def disk_full(f, **arrays):
        f.write(b"PK\x03\x04 half of the file")
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as m, pytest.raises(OSError, match="No space"):
        m.setattr(np, "savez", disk_full)
        new.save(path)
    assert is_old()

    # Killed after the first of the two files: one store or the other, never a mixture.
    write = vdb._atomic_write

    def killed(p, data):
        if p.endswith("store.json"):
            raise KeyboardInterrupt
        write(p, data)

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(vdb, "_atomic_write", killed)
        new.save(path)
    s = vdb.VectorStore.load(path)
    assert len(s) == 50 and s.search(x[30], 1)[0][0] == "new30"


@every_index
def test_a_damaged_store_is_reported(kind, tmp_path):
    path = str(tmp_path / "s")
    x = _data(60)
    _store(kind, x).save(path)
    file = os.path.join(path, "index.npz")
    with open(file, "rb") as f:
        good = f.read()
    rng = np.random.default_rng(0)
    reported = 0
    for t in range(150):
        bad = bytearray(good)
        if t % 2:
            bad[rng.integers(len(bad))] ^= 1 << rng.integers(8)
        else:
            del bad[rng.integers(len(bad)):]
        with open(file, "wb") as f:
            f.write(bad)
        try:
            loaded = vdb.VectorStore.load(path)
        except ValueError as e:
            assert "is not a vector store or is damaged" in str(e)
            reported += 1
        else:  # a byte that nothing depends on, e.g. a time stamp
            np.testing.assert_array_equal(loaded.index.vectors, _store("flat", x).index.vectors)
    assert reported > 130
    os.remove(file)
    with pytest.raises(FileNotFoundError):
        vdb.VectorStore.load(path)
