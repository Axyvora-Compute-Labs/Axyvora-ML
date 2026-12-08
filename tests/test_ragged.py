"""ax.ragged: variable-length rows without padding, with differentiable row reductions."""

import numpy as np
import pytest

import axyvora as ax
from axyvora.autograd import gradcheck

RAGGED = ax.ragged


def _rt(rows, dtype=np.float64):
    return RAGGED.constant(rows, dtype=dtype)


def test_constructors_agree():
    rt = _rt([[1, 2], [3], [], [4, 5, 6]])
    assert rt.nrows() == 4 and rt.shape == (4, None) and rt.ndim == 2
    assert rt.row_lengths().tolist() == [2, 1, 0, 3] and rt.row_splits.tolist() == [0, 2, 3, 3, 6]
    assert rt.value_rowids().tolist() == [0, 0, 1, 3, 3, 3] and rt.bounding_shape() == (4, 3)
    assert rt.to_list() == [[1, 2], [3], [], [4, 5, 6]]
    values = np.arange(1, 7, dtype=np.float64)
    for other in (RAGGED.RaggedTensor.from_row_splits(values, [0, 2, 3, 3, 6]),
                  RAGGED.RaggedTensor.from_row_lengths(values, [2, 1, 0, 3]),
                  RAGGED.RaggedTensor.from_value_rowids(values, [0, 0, 1, 3, 3, 3], nrows=4),
                  RAGGED.from_rows([np.array([1.0, 2]), np.array([3.0]), np.zeros(0), np.array([4.0, 5, 6])])):
        assert other.to_list() == rt.to_list()
    padded = np.array([[1, 2, 0], [3, 0, 0], [0, 0, 0], [4, 5, 6]], dtype=np.float64)
    assert RAGGED.RaggedTensor.from_tensor(padded, lengths=[2, 1, 0, 3]).to_list() == rt.to_list()
    assert RAGGED.RaggedTensor.from_tensor(padded, padding=0).to_list() == rt.to_list()  # trailing pads dropped
    trailing = RAGGED.RaggedTensor.from_value_rowids(values[:3], [0, 0, 1], nrows=4)
    assert trailing.row_lengths().tolist() == [2, 1, 0, 0]


def test_validation():
    with pytest.raises(ValueError, match="never decrease"):
        RAGGED.RaggedTensor.from_row_splits(np.arange(3.0), [0, 2, 1, 3])
    with pytest.raises(ValueError, match="ends at"):
        RAGGED.RaggedTensor.from_row_splits(np.arange(3.0), [0, 2])
    with pytest.raises(TypeError):
        RAGGED.RaggedTensor.from_row_splits(np.arange(3.0), [0.0, 3.0])


def test_indexing_masks_and_inner_dimensions():
    rt = _rt([[1, 2], [3], [], [4, 5, 6]])
    np.testing.assert_array_equal(rt[3].numpy(), [4, 5, 6])
    np.testing.assert_array_equal(rt[-1].numpy(), [4, 5, 6])
    assert rt[1:3].to_list() == [[3], []]
    assert rt[::2].to_list() == [[1, 2], []]
    assert rt[[3, 0]].to_list() == [[4, 5, 6], [1, 2]]
    assert rt[np.array([True, False, False, True])].to_list() == [[1, 2], [4, 5, 6]]
    assert [r.numpy().tolist() for r in rt] == [[1, 2], [3], [], [4, 5, 6]]
    with pytest.raises(IndexError):
        rt[4]
    data = np.arange(12.0).reshape(3, 4)
    masked = RAGGED.boolean_mask(data, data % 3 == 0)
    assert masked.to_list() == [[0.0, 3.0], [6.0], [9.0]]
    emb = RAGGED.RaggedTensor.from_row_lengths(np.arange(10.0).reshape(5, 2), [3, 2])  # inner shape (2,)
    assert emb.shape == (2, None, 2) and emb.inner_shape == (2,)
    np.testing.assert_allclose(emb.sum(axis=1).numpy(), [[6, 9], [14, 16]])


def test_to_tensor_and_row_mask():
    rt = _rt([[1, 2], [3], [], [4, 5, 6]])
    np.testing.assert_array_equal(rt.to_tensor().numpy(), [[1, 2, 0], [3, 0, 0], [0, 0, 0], [4, 5, 6]])
    np.testing.assert_array_equal(rt.to_tensor(default_value=-1, shape=(None, 2)).numpy(),
                                  [[1, 2], [3, -1], [-1, -1], [4, 5]])  # truncated
    np.testing.assert_array_equal(rt.row_mask().numpy(), rt.to_tensor().numpy() != 0)


def test_row_reductions_and_empty_rows():
    rt = _rt([[1, 2], [3], [], [4, 5, 6]])
    np.testing.assert_allclose(RAGGED.reduce_sum(rt, 1).numpy(), [3, 3, 0, 15])
    np.testing.assert_allclose(rt.max(1).numpy(), [2, 3, -np.inf, 6])
    np.testing.assert_allclose(rt.min(1).numpy(), [1, 3, np.inf, 4])
    with np.errstate(all="raise"):  # the empty row's mean is NaN without a warning
        mean = RAGGED.reduce_mean(rt, 1).numpy()
    np.testing.assert_allclose(mean, [1.5, 3, np.nan, 5])
    np.testing.assert_allclose(rt.sum(0).numpy(), [8, 7, 6])  # across rows, position by position
    np.testing.assert_allclose(rt.mean(0).numpy(), [8 / 3, 3.5, 6])
    assert float(rt.sum().numpy()) == 21.0
    ints = RAGGED.constant([[1, 5], []], dtype=np.int64)
    assert ints.max(1).numpy().tolist() == [5, np.iinfo(np.int64).min]


def test_gradients_of_reductions_softmax_and_to_tensor():
    rng = np.random.default_rng(0)
    splits = [0, 3, 3, 5, 9]  # with an empty row
    full = [0, 3, 5, 9]  # max/min of an empty row is -inf/inf: checked without one
    values = rng.normal(size=9)
    values[1] = values[2]  # a tie inside the first row: the gradient is split between the two

    def ragged(v, s):
        return RAGGED.RaggedTensor.from_row_splits(v, s)

    for fn in (lambda v: RAGGED.reduce_sum(ragged(v, splits), 1),
               lambda v: RAGGED.reduce_mean(ragged(v, full), 1),
               lambda v: RAGGED.reduce_max(ragged(v, full), 1),
               lambda v: RAGGED.reduce_min(ragged(v, full), 1),
               lambda v: ragged(v, splits).to_tensor(default_value=0.5),
               lambda v: RAGGED.softmax(ragged(v, splits)).values * ax.tensor(np.arange(9.0))):
        x = ax.tensor(values.copy(), requires_grad=True)
        assert gradcheck(fn, (x,), raise_exception=True)


def test_softmax_matches_dense_per_row():
    rows = [[1.0, 2.0, 3.0], [0.5], [-1.0, 4.0]]
    out = RAGGED.softmax(_rt(rows))
    for got, row in zip(out.to_list(), rows):
        e = np.exp(np.array(row) - max(row))
        np.testing.assert_allclose(got, e / e.sum())
    with pytest.raises(ValueError, match="axis=1"):
        RAGGED.softmax(_rt(rows), axis=0)


def test_arithmetic_map_values_and_concat():
    a = _rt([[1, 2], [3], [4, 5, 6]])
    assert (a * 2 + 1).to_list() == [[3, 5], [7], [9, 11, 13]]
    assert (10 - a).to_list() == [[9, 8], [7], [6, 5, 4]]
    assert (a + a).to_list() == [[2, 4], [6], [8, 10, 12]]
    per_row = ax.tensor(np.array([[100.0], [200.0], [300.0]]))  # (rows, 1): one value per row
    assert (a + per_row).to_list() == [[101, 102], [203], [304, 305, 306]]
    assert (np.float64(2) * a).to_list() == [[2, 4], [6], [8, 10, 12]]
    with pytest.raises(ValueError, match="identical row_splits"):
        a + _rt([[1], [2], [3]])
    assert RAGGED.map_values(lambda v: v * v, a).to_list() == [[1, 4], [9], [16, 25, 36]]
    b = _rt([[7], [], [8, 9]])
    assert RAGGED.concat([a, b], axis=0).to_list() == [[1, 2], [3], [4, 5, 6], [7], [], [8, 9]]
    assert RAGGED.concat([a, b], axis=1).to_list() == [[1, 2, 7], [3], [4, 5, 6, 8, 9]]
    assert RAGGED.is_ragged(a) and not RAGGED.is_ragged(a.values)


def test_ragged_embedding_bag_trains():
    """Mean of token embeddings per variable-length sentence, no padding: gradients reach the table."""
    import axyvora.nn as nn

    ax.manual_seed(0)
    emb = nn.Embedding(10, 4)
    ids = RAGGED.constant([[1, 2, 3], [4], [5, 6]], dtype=np.int64)
    pooled = RAGGED.reduce_mean(RAGGED.map_values(emb, ids), 1)
    assert pooled.shape == (3, 4)
    pooled.sum().backward()
    g = emb.weight.grad.numpy()
    np.testing.assert_allclose(g[[1, 2, 3]], 1 / 3)
    np.testing.assert_allclose(g[4], 1.0)
    np.testing.assert_allclose(g[[0, 7, 8, 9]], 0.0)
