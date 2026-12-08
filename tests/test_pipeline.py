"""data.Pipeline: a tf.data-style input pipeline (map, shuffle, batch, prefetch, cache, ...)."""

import os
import threading
import time

import numpy as np
import pytest

import axyvora as ax
from axyvora.data import AUTOTUNE, Pipeline
from axyvora.data.pipeline import INFINITE, UNKNOWN


def _vals(p):
    return [int(np.asarray(e)) if np.ndim(e) == 0 else np.asarray(e).tolist() for e in p.as_numpy_iterator()]


def test_sources_and_cardinality():
    x = np.arange(10, dtype=np.float32).reshape(5, 2)
    y = np.arange(5)
    p = Pipeline.from_tensor_slices((x, y))
    assert len(p) == 5 and p.cardinality() == 5
    first = next(iter(p))  # NumPy sources give NumPy slices; batch() collates them into Tensors
    assert isinstance(first, tuple) and first[0].shape == (2,) and int(np.asarray(first[1])) == 0
    xb, yb = next(iter(p.batch(2)))
    assert isinstance(xb, ax.Tensor) and xb.shape == (2, 2)
    d = list(Pipeline.from_tensor_slices({"a": y, "b": y * 2}).as_numpy_iterator())
    assert d[3] == {"a": 3, "b": 6}
    assert _vals(Pipeline.range(2, 10, 3)) == [2, 5, 8]
    assert len(Pipeline.from_tensors(x)) == 1
    gen = Pipeline.from_generator(lambda: (i * i for i in range(4)))
    assert gen.cardinality() == UNKNOWN and _vals(gen) == [0, 1, 4, 9] and _vals(gen) == [0, 1, 4, 9]  # re-iterable
    with pytest.raises(TypeError, match="unknown"):
        len(gen)
    z = Pipeline.zip(Pipeline.range(3), Pipeline.range(10, 20))
    assert len(z) == 3 and [tuple(map(int, e)) for e in z.as_numpy_iterator()] == [(0, 10), (1, 11), (2, 12)]
    assert Pipeline.range(3).repeat().cardinality() == INFINITE


def test_transformations():
    p = Pipeline.range(10)
    assert _vals(p.map(lambda v: v * 2).filter(lambda v: v % 3 == 0)) == [0, 6, 12, 18]
    assert _vals(p.skip(2).take(3)) == [2, 3, 4]
    assert _vals(p.shard(3, 1)) == [1, 4, 7]
    assert _vals(p.take(2).repeat(3)) == [0, 1, 0, 1, 0, 1]
    assert _vals(p.take(2).concatenate(Pipeline.range(7, 9))) == [0, 1, 7, 8]
    assert [(int(i), int(v)) for i, v in p.take(2).enumerate(5).as_numpy_iterator()] == [(5, 0), (6, 1)]
    inter = Pipeline.range(3).interleave(lambda v: Pipeline.range(int(v) * 10, int(v) * 10 + 2), cycle_length=2)
    assert sorted(_vals(inter)) == [0, 1, 10, 11, 20, 21] and _vals(inter)[:2] == [0, 10]
    assert _vals(p.apply(lambda q: q.take(1))) == [0]
    assert len(p.batch(4)) == 3 and len(p.batch(4, drop_remainder=True)) == 2
    batches = list(p.batch(4).as_numpy_iterator())
    assert [b.tolist() for b in batches] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert _vals(p.batch(4).unbatch()) == list(range(10))


def test_shuffle_is_a_permutation_seeded_and_reshuffled():
    p = Pipeline.range(100).shuffle(32, seed=7)
    a, b = _vals(p), _vals(p)
    assert sorted(a) == list(range(100)) and a != list(range(100))
    assert a != b  # reshuffled each pass (seeded: the same sequence of passes every run)
    assert _vals(Pipeline.range(100).shuffle(32, seed=7)) == a
    fixed = Pipeline.range(100).shuffle(32, seed=7, reshuffle_each_iteration=False)
    assert _vals(fixed) == _vals(fixed)


def test_parallel_map_keeps_order_and_overlaps_io():
    def slow(v):
        time.sleep(0.02)
        return v * 10

    t0 = time.perf_counter()
    serial = _vals(Pipeline.range(16).map(slow))
    t_serial = time.perf_counter() - t0
    t0 = time.perf_counter()
    par = _vals(Pipeline.range(16).map(slow, num_parallel_calls=8))
    t_par = time.perf_counter() - t0
    assert par == serial == [v * 10 for v in range(16)]
    assert t_par < 0.6 * t_serial
    unordered = _vals(Pipeline.range(16).map(slow, num_parallel_calls=AUTOTUNE, deterministic=False))
    assert sorted(unordered) == serial


def test_errors_in_workers_and_prefetch_surface():
    def boom(v):
        if int(v) == 3:
            raise ValueError("bad element 3")
        return v

    with pytest.raises(ValueError, match="bad element 3"):
        _vals(Pipeline.range(6).map(boom, num_parallel_calls=4))
    with pytest.raises(ValueError, match="bad element 3"):
        _vals(Pipeline.range(6).map(boom).prefetch(2))
    assert _vals(Pipeline.range(5).prefetch()) == list(range(5))
    before = threading.active_count()
    it = iter(Pipeline.range(1000).prefetch(4))
    next(it)
    del it
    time.sleep(0.2)
    assert threading.active_count() <= before + 1  # an abandoned prefetch does not pile up threads


def test_padded_and_ragged_batches():
    seqs = [np.arange(n, dtype=np.int64) + 1 for n in (3, 1, 4, 2)]
    p = Pipeline.from_generator(lambda: iter(seqs))
    padded = list(p.padded_batch(2).as_numpy_iterator())
    assert padded[0].tolist() == [[1, 2, 3], [1, 0, 0]] and padded[1].shape == (2, 4)
    fixed = list(p.padded_batch(2, padded_shapes=(5,), padding_values=-1).as_numpy_iterator())
    assert fixed[0].tolist() == [[1, 2, 3, -1, -1], [1, -1, -1, -1, -1]]
    ragged = list(p.ragged_batch(4))
    assert ax.ragged.is_ragged(ragged[0]) and ragged[0].to_list() == [s.tolist() for s in seqs]


def test_memory_and_file_cache(tmp_path):
    calls = []

    def counted(v):
        calls.append(int(v))
        return v * 2

    p = Pipeline.range(6).map(counted).cache()
    assert _vals(p) == _vals(p) == [0, 2, 4, 6, 8, 10]
    assert len(calls) == 6  # the second pass replays
    calls.clear()
    path = str(tmp_path / "feat")
    q = Pipeline.from_tensor_slices({"x": np.arange(600, dtype=np.float32).reshape(300, 2),
                                     "y": np.arange(300)}).map(lambda e: (calls.append(1), e)[1]).cache(path)
    first = list(q.as_numpy_iterator())
    assert os.path.isdir(path + ".cache") and len(calls) == 300
    calls.clear()
    again = list(Pipeline.from_tensor_slices({"x": np.zeros((300, 2), np.float32), "y": np.zeros(300)})
                 .map(lambda e: (calls.append(1), e)[1]).cache(path).as_numpy_iterator())
    assert calls == []  # a later pipeline (or process) reads the files instead
    np.testing.assert_array_equal(np.stack([e["x"] for e in again]), np.stack([e["x"] for e in first]))
    assert not any(f.endswith(".pkl") or f.endswith(".pickle") for f in os.listdir(path + ".cache"))


def test_a_partial_pass_does_not_leave_a_broken_cache(tmp_path):
    path = str(tmp_path / "partial")
    p = Pipeline.range(10).cache(path)
    it = iter(p)
    next(it)
    del it
    assert _vals(p) == list(range(10))  # incomplete pass: nothing cached, the full pass works
    assert _vals(Pipeline.range(3).cache(path)) == list(range(10))  # now cached on disk


def test_training_loop_over_a_pipeline():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(256, 3)).astype(np.float32)
    y = (x @ np.array([1.0, -2.0, 0.5], np.float32))[:, None]
    lin = ax.nn.Linear(3, 1)
    opt = ax.optim.SGD(lin.parameters(), lr=0.1)
    data = Pipeline.from_tensor_slices((x, y)).shuffle(256, seed=0).batch(32).prefetch(2)
    for _ in range(20):
        for xb, yb in data:
            opt.zero_grad()
            ((lin(xb) - yb) ** 2).mean().backward()
            opt.step()
    np.testing.assert_allclose(lin.weight.numpy().ravel(), [1.0, -2.0, 0.5], atol=1e-2)
