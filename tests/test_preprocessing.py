"""nn.preprocessing: Keras-style preprocessing layers (numeric, lookup, text, image)."""

import math

import numpy as np
import pytest

import axyvora as ax
import axyvora.nn as nn
from axyvora.data import Pipeline

P = nn.preprocessing
R = np.random.default_rng(0)


def test_normalization_adapt_streams_exactly_and_inverts():
    data = R.normal(loc=[1.0, -3.0, 10.0], scale=[0.5, 2.0, 4.0], size=(1000, 3)).astype(np.float32)
    norm = P.Normalization().adapt(data)
    streamed = P.Normalization().adapt(iter([data[:300], data[300:301], data[301:]]))  # batches of any size
    np.testing.assert_allclose(streamed.mean.numpy(), data.mean(0), rtol=1e-5)
    np.testing.assert_allclose(streamed.variance.numpy(), data.var(0), rtol=1e-4)
    out = norm(ax.tensor(data)).numpy()
    np.testing.assert_allclose(out.mean(0), 0, atol=1e-5)
    np.testing.assert_allclose(out.std(0), 1, atol=1e-4)
    inv = P.Normalization(mean=norm.mean, variance=norm.variance, invert=True)
    np.testing.assert_allclose(inv(ax.tensor(out)).numpy(), data, rtol=1e-4, atol=1e-4)
    whole = P.Normalization(axis=None).adapt(data)
    assert whole.mean.numpy().size == 1
    images = R.normal(size=(8, 3, 4, 4)).astype(np.float32)
    per_channel = P.Normalization(axis=1).adapt(images)  # one statistic per channel
    np.testing.assert_allclose(per_channel.mean.numpy().ravel(), images.mean(axis=(0, 2, 3)), rtol=1e-5)
    state = norm.state_dict()  # saved with the model
    assert {"mean", "variance", "count"} <= set(state)


def test_rescaling_discretization_category_encoding():
    np.testing.assert_allclose(P.Rescaling(1 / 255, offset=-1)(ax.tensor(np.array([0.0, 255.0]))).numpy(), [-1, 0])
    d = P.Discretization(bin_boundaries=[0.0, 1.0, 2.0])
    assert d(np.array([-1.0, 0.0, 0.5, 1.5, 3.0])).numpy().tolist() == [0, 1, 1, 2, 3]
    oh = P.Discretization(bin_boundaries=[0.0], output_mode="one_hot")(np.array([-1.0, 1.0])).numpy()
    assert oh.tolist() == [[1, 0], [0, 1]]
    q = P.Discretization(num_bins=4).adapt(np.arange(100, dtype=np.float64))
    counts = np.bincount(q(np.arange(100, dtype=np.float64)).numpy(), minlength=4)
    assert counts.tolist() == [25, 25, 25, 25]  # quantile bins are balanced
    enc = P.CategoryEncoding(4, output_mode="count")(np.array([[0, 1, 1], [3, 3, 3]])).numpy()
    assert enc.tolist() == [[1, 2, 0, 0], [0, 0, 0, 3]]
    assert P.CategoryEncoding(3, output_mode="one_hot")(np.array([2, 0])).numpy().tolist() == [[0, 0, 1], [1, 0, 0]]


def test_hashing_is_stable_and_respects_the_mask():
    h = P.Hashing(num_bins=16, salt=3)
    a = h(["cat", "dog", "cat"]).numpy()
    assert a[0] == a[2] and 0 <= a.min() and a.max() < 16
    assert (P.Hashing(num_bins=16, salt=3)(["cat"]).numpy() == a[0]).all()  # same in a new layer (and process)
    assert not np.array_equal(P.Hashing(num_bins=1 << 20, salt=4)(["cat", "dog"]).numpy(),
                              P.Hashing(num_bins=1 << 20, salt=3)(["cat", "dog"]).numpy())
    masked = P.Hashing(num_bins=8, mask_value="")(["", "x", ""]).numpy()
    assert masked[0] == masked[2] == 0 and masked[1] >= 1
    ints = P.Hashing(num_bins=1000)(np.arange(5000)).numpy()
    assert len(np.unique(ints)) > 950  # spreads integers over the buckets


def test_string_and_integer_lookup():
    lk = P.StringLookup().adapt([["b", "a", "b"], ["c", "b"]])
    assert lk.get_vocabulary() == ["[UNK]", "b", "a", "c"]  # by frequency, ties in sorted order
    assert lk(["a", "z", "b"]).numpy().tolist() == [2, 0, 1]
    inv = P.StringLookup(vocabulary=lk.get_vocabulary(include_special_tokens=False), invert=True)
    back = inv(np.array([2, 0, 3]))
    assert list(np.asarray(back)) == ["a", "[UNK]", "c"]
    masked = P.StringLookup(vocabulary=["x", "y"], mask_token="", num_oov_indices=2)
    ids = masked(["", "x", "y", "never-seen"]).numpy().tolist()
    assert ids[:3] == [0, 3, 4] and ids[3] in (1, 2)
    restored = P.StringLookup.from_config(lk.get_config())
    assert restored(["a", "c"]).numpy().tolist() == [2, 3]
    il = P.IntegerLookup().adapt(np.array([10, 10, 42, 7]))
    assert il.get_vocabulary() == [-1, 10, 7, 42]  # the OOV token, then by frequency (ties in sorted order)
    assert il(np.array([10, 42, 7, 99])).numpy().tolist() == [1, 3, 2, 0]
    multi = P.StringLookup(vocabulary=["a", "b"], output_mode="multi_hot")([["a", "a"], ["b", "q"]]).numpy()
    assert multi.tolist() == [[0, 1, 0], [1, 0, 1]]


def test_text_vectorization_int_ragged_ngrams_and_tfidf():
    texts = ["The cat sat.", "The dog sat!", "the CAT, the dog"]
    vec = P.TextVectorization().adapt(texts)
    vocab = vec.get_vocabulary()
    assert vocab[:2] == ["", "[UNK]"] and vocab[2] == "the"
    ids = vec(["the cat", "a dog sat down"]).numpy()
    assert ids.shape == (2, 4)  # padded to the longest row
    assert ids[0, 2:].tolist() == [0, 0] and ids[1, 0] == 1 and ids[1, 3] == 1  # unknown words -> 1
    fixed = P.TextVectorization(vocabulary=vocab[2:], output_sequence_length=3)(["the cat sat on the mat"]).numpy()
    assert fixed.shape == (1, 3)
    rag = P.TextVectorization(vocabulary=vocab[2:], ragged=True)(["the cat", "dog"])
    assert ax.ragged.is_ragged(rag) and rag.row_lengths().tolist() == [2, 1]
    bigrams = P.TextVectorization(ngrams=2).adapt(texts)
    assert "the cat" in bigrams.get_vocabulary() and "cat" in bigrams.get_vocabulary()
    tfidf = P.TextVectorization(output_mode="tf_idf").adapt(texts)
    v = tfidf(["cat cat"]).numpy()[0]
    cat = tfidf.get_vocabulary().index("cat")
    assert math.isclose(v[cat], 2 * math.log1p(3 / (1 + 2)), rel_tol=1e-5)  # TF's formula: tf * log(1 + N/(1+df))
    restored = P.TextVectorization.from_config(vec.get_config())
    np.testing.assert_array_equal(restored(["the cat"]).numpy(), vec(["the cat"]).numpy())
    with pytest.raises(ValueError):
        P.TextVectorization(output_mode="tf_idf", ragged=True)


def test_text_vectorization_in_a_pipeline():
    vec = P.TextVectorization(output_sequence_length=5).adapt(["good movie", "bad movie", "good plot"])
    data = Pipeline.from_tensor_slices({"text": np.array(["good movie", "bad plot"], dtype=object),
                                        "label": np.array([1, 0])})
    batch = next(iter(data.batch(2).map(lambda e: (vec(list(e["text"])), e["label"]))))
    assert batch[0].shape == (2, 5) and batch[0].dtype == np.int64


def test_image_layers():
    img = np.arange(2 * 3 * 4 * 6, dtype=np.float32).reshape(2, 3, 4, 6)
    assert P.Resizing(8, 12)(ax.tensor(img)).shape == (2, 3, 8, 12)
    np.testing.assert_allclose(P.Resizing(4, 6)(ax.tensor(img)).numpy(), img, rtol=1e-6)  # identity size
    np.testing.assert_array_equal(P.CenterCrop(2, 2)(ax.tensor(img)).numpy(), img[:, :, 1:3, 2:4])
    crop = P.RandomCrop(3, 5, seed=0)
    assert crop(ax.tensor(img)).shape == (2, 3, 3, 5)
    crop.eval()
    np.testing.assert_array_equal(crop(ax.tensor(img)).numpy(), P.CenterCrop(3, 5)(ax.tensor(img)).numpy())
    flip = P.RandomFlip("horizontal", seed=1)
    out = flip(ax.tensor(img)).numpy()
    for i in range(2):
        assert np.array_equal(out[i], img[i]) or np.array_equal(out[i], img[i, :, :, ::-1])
    flip.eval()
    np.testing.assert_array_equal(flip(ax.tensor(img)).numpy(), img)  # augmentation only in training
    square = np.arange(25, dtype=np.float32).reshape(1, 1, 5, 5)
    rot = P.RandomRotation((0.25, 0.25), fill_mode="constant", interpolation="nearest", seed=0)
    np.testing.assert_allclose(rot(ax.tensor(square)).numpy()[0, 0], np.rot90(square[0, 0]), atol=1e-4)
    shift = P.RandomTranslation((0.2, 0.2), (0.0, 0.0), fill_mode="constant", interpolation="nearest", seed=0)
    np.testing.assert_allclose(shift(ax.tensor(square)).numpy()[0, 0, 1:], square[0, 0, :4])
    zoom = P.RandomZoom((0.0, 0.0), seed=0)
    np.testing.assert_allclose(zoom(ax.tensor(square)).numpy(), square, atol=1e-5)
    c = P.RandomContrast((0.5, 0.5), seed=0)(ax.tensor(img)).numpy()
    np.testing.assert_allclose(c.mean(axis=(2, 3)), img.mean(axis=(2, 3)), rtol=1e-5)
    b = P.RandomBrightness((0.1, 0.1), value_range=(0, 255), seed=0)(ax.tensor(img)).numpy()
    np.testing.assert_allclose(b, np.clip(img + 25.5, 0, 255), rtol=1e-5)
    single = P.RandomFlip("vertical", seed=0)(ax.tensor(img[0]))  # (C, H, W) works too
    assert single.shape == (3, 4, 6)


def test_preprocessing_inside_a_model_trains_and_exports():
    x = R.normal(loc=50.0, scale=10.0, size=(256, 4)).astype(np.float32)
    y = (x[:, :1] > 50).astype(np.float32)
    model = nn.Sequential(P.Normalization().adapt(x), nn.Linear(4, 1), nn.Sigmoid())
    opt = ax.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(100):
        opt.zero_grad()
        nn.functional.binary_cross_entropy(model(ax.tensor(x)), ax.tensor(y)).backward()
        opt.step()
    acc = ((model(ax.tensor(x)).numpy() > 0.5) == y).mean()
    assert acc > 0.95
    model.eval()
    out = ax.export(model, x[:2], dynamic_batch=True).session().run(x[:5])
    out = out[0] if isinstance(out, (list, tuple)) else out
    np.testing.assert_allclose(out, model(ax.tensor(x[:5])).numpy(), rtol=1e-5, atol=1e-6)
