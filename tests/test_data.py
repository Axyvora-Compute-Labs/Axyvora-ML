"""Data pipeline, tokenizers, metrics and serialization."""

import os

import numpy as np
import pytest

import axyvora as ax
from axyvora import metrics
from axyvora.data import (
    BPETokenizer,
    CharTokenizer,
    DataLoader,
    TensorDataset,
    WordTokenizer,
    datasets,
    load_tokenizer,
    pad_sequences,
    random_split,
    transforms,
)


def test_tensor_dataset_loader_batches_and_shuffle():
    x = np.arange(20, dtype=np.float64).reshape(10, 2)
    y = np.arange(10)
    ds = TensorDataset(x, y)
    dl = DataLoader(ds, batch_size=4, shuffle=False)
    batches = list(dl)
    assert len(dl) == 3 and [b[0].shape for b in batches] == [(4, 2), (4, 2), (2, 2)]
    assert batches[0][0].dtype == np.float32 and batches[0][1].dtype == np.int64
    ax.manual_seed(0)
    a = np.concatenate([b[1].numpy() for b in DataLoader(ds, batch_size=3, shuffle=True)])
    assert sorted(a.tolist()) == list(range(10)) and a.tolist() != list(range(10))
    assert len(list(DataLoader(ds, batch_size=4, drop_last=True))) == 2


def test_threaded_loader_preserves_order():
    ds = TensorDataset(np.arange(100), np.arange(100) * 2)
    seq = [b[0].numpy() for b in DataLoader(ds, batch_size=7)]
    par = [b[0].numpy() for b in DataLoader(ds, batch_size=7, num_workers=3)]
    assert all(np.array_equal(a, b) for a, b in zip(seq, par)) and len(seq) == len(par)


def test_custom_dataset_and_collate_dicts():
    class DS(ax.data.Dataset):
        def __len__(self):
            return 5

        def __getitem__(self, i):
            return {"x": np.ones(3) * i, "y": i, "name": f"s{i}"}

    b = next(iter(DataLoader(DS(), batch_size=5)))
    assert b["x"].shape == (5, 3) and b["y"].tolist() == [0, 1, 2, 3, 4] and b["name"][1] == "s1"


def test_random_split_and_iterable():
    parts = random_split(TensorDataset(np.arange(10)), [0.7, 0.3], seed=1)
    assert [len(p) for p in parts] == [7, 3]

    class Stream(ax.data.IterableDataset):
        def __iter__(self):
            yield from (np.array([i]) for i in range(5))

    assert [b.shape for b in DataLoader(Stream(), batch_size=2)] == [(2, 1), (2, 1), (1, 1)]


def test_synthetic_datasets():
    for fn in (datasets.make_moons, datasets.make_circles, datasets.make_spirals):
        x, y = fn(120, seed=0)
        assert x.shape[0] == y.shape[0] == 120 and x.dtype == np.float32
    x, y = datasets.make_blobs(90, centers=3, seed=0)
    assert set(y.tolist()) == {0, 1, 2}
    x, y, coef = datasets.make_regression(50, 4, noise=0.0, seed=0, return_coef=True)
    np.testing.assert_allclose(x @ coef, y, rtol=1e-4, atol=1e-4)
    img, lab = datasets.make_digits(50, seed=0)
    assert img.shape == (50, 1, 16, 16) and 0.0 <= img.min() and img.max() <= 1.0
    s, t = datasets.make_sine_waves(8, 32, horizon=3, seed=0)
    assert s.shape == (8, 32, 1) and t.shape == (8, 3)
    src, tgt, vocab = datasets.make_addition_task(10, seed=0)
    assert src.shape[0] == tgt.shape[0] == 10 and vocab["<eos>"] == 2


def test_transforms():
    x = np.random.default_rng(0).random((4, 3, 8, 8)).astype(np.float32)
    out = transforms.Compose([transforms.RandomCrop(6, padding=1), transforms.RandomHorizontalFlip(),
                              transforms.Normalize([0.5] * 3, [0.25] * 3)])(x)
    assert out.shape == (4, 3, 6, 6)
    single = transforms.RandomErasing(p=1.0)(x[0])
    assert single.shape == (3, 8, 8) and (single == 0).any()


def test_char_word_bpe_tokenizers(tmp_path):
    text = "hello world! hello axyvora. the world says hello."
    ct = CharTokenizer.from_text(text)
    assert ct.decode(ct.encode("hello")) == "hello"
    wt = WordTokenizer.from_texts([text], max_vocab=20)
    assert wt.decode(wt.encode("hello world")) == "hello world"
    assert wt.encode("unknownword")[0] == wt.unk_id
    corpus = (text + " ") * 50 + "ünïcödé 日本語 🙂"
    bpe = BPETokenizer.train(corpus, vocab_size=300, special_tokens=["<|endoftext|>"])
    sample = "hello world 🙂 ünïcödé<|endoftext|>new"
    ids = bpe.encode(sample)
    assert bpe.decode(ids) == sample
    assert len(ids) < len(sample.encode("utf-8"))
    assert bpe.token_to_id("<|endoftext|>") in ids
    for tok in (ct, wt, bpe):
        p = tmp_path / "tok.json"
        tok.save(str(p))
        assert load_tokenizer(str(p)).encode("hello") == tok.encode("hello")
    padded = pad_sequences([[1, 2, 3], [4]], max_len=2, padding="pre", truncating="pre")
    assert padded.tolist() == [[2, 3], [0, 4]]


def test_metrics():
    y = np.array([0, 1, 2, 2, 1, 0])
    p = np.array([0, 2, 2, 2, 1, 0])
    assert metrics.accuracy(y, p) == pytest.approx(5 / 6)
    cm = metrics.confusion_matrix(y, p)
    assert cm.tolist() == [[2, 0, 0], [0, 1, 1], [0, 0, 2]]
    prec, rec, f1 = metrics.precision_recall_fscore(y, p, average="macro")
    assert prec == pytest.approx((1 + 1 + 2 / 3) / 3) and rec == pytest.approx((1 + 0.5 + 1) / 3)
    assert metrics.roc_auc_score([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)
    assert metrics.r2_score([1, 2, 3], [1, 2, 3]) == 1.0
    assert metrics.mean_absolute_error([1, 2], [2, 4]) == 1.5
    logits = ax.tensor([[2.0, 0.1], [0.2, 3.0]])
    assert metrics.accuracy(ax.tensor([0, 1]), logits) == 1.0
    assert "macro avg" in metrics.classification_report(y, p)
    x, lab = datasets.make_blobs(60, centers=[[0, 0], [10, 10]], cluster_std=0.5, seed=0)
    assert metrics.silhouette_score(x, lab) > 0.8
    acc = metrics.Accuracy()
    acc.update(logits, [0, 0])
    assert acc.compute() == 0.5


def test_save_load_roundtrip(tmp_path):
    model = ax.nn.Sequential(ax.nn.Linear(3, 4), ax.nn.BatchNorm1d(4))
    opt = ax.optim.Adam(model.parameters(), lr=0.01)
    model(ax.randn(5, 3)).sum().backward()
    opt.step()
    obj = {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": 3, "tags": ("a", None, 1.5),
           "arr": np.arange(4), "inf": float("inf"), "dt": np.float32}
    path = str(tmp_path / "ckpt.axw")
    ax.save(obj, path)
    back = ax.load(path)
    assert back["epoch"] == 3 and back["tags"] == ("a", None, 1.5) and back["inf"] == float("inf")
    assert back["dt"] == np.dtype(np.float32)
    model2 = ax.nn.Sequential(ax.nn.Linear(3, 4), ax.nn.BatchNorm1d(4))
    model2.load_state_dict(back["model"])
    np.testing.assert_array_equal(model2[0].weight.numpy(), model[0].weight.numpy())
    opt2 = ax.optim.Adam(model2.parameters(), lr=0.5)
    opt2.load_state_dict(back["opt"])
    assert opt2.param_groups[0]["betas"] == (0.9, 0.999)
    with pytest.raises(TypeError):
        ax.save({"bad": object()}, str(tmp_path / "x"))


def test_checkpoint_helpers(tmp_path):
    model = ax.nn.Linear(2, 2)
    opt = ax.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    sched = ax.optim.lr_scheduler.StepLR(opt, 1)
    sched.step()
    path = str(tmp_path / "c.axw")
    ax.serialization.save_checkpoint(path, model, opt, sched, epoch=7)
    m2 = ax.nn.Linear(2, 2)
    o2 = ax.optim.SGD(m2.parameters(), lr=0.1, momentum=0.9)
    s2 = ax.optim.lr_scheduler.StepLR(o2, 1)
    extra = ax.serialization.load_checkpoint(path, m2, o2, s2)
    assert extra == {"epoch": 7} and s2.last_epoch == sched.last_epoch


def test_safetensors_roundtrip_and_bf16(tmp_path):
    tensors = {"w": ax.randn(3, 4), "b": ax.arange(5), "m": ax.tensor([True, False]),
               "h": ax.ones(2, dtype=ax.float16)}
    path = str(tmp_path / "model.safetensors")
    ax.save_safetensors(tensors, path, metadata={"format": "pt"})
    back, meta = ax.load_safetensors(path, return_metadata=True)
    assert meta == {"format": "pt"}
    for k, v in tensors.items():
        assert back[k].dtype == v.dtype
        np.testing.assert_array_equal(back[k].numpy(), v.numpy())
    with open(path, "rb") as f:
        hlen = int.from_bytes(f.read(8), "little")
        assert (8 + hlen) % 8 == 0
    ax.save_safetensors({"w": tensors["w"]}, path, bf16=True)
    w16 = ax.load_safetensors(path)["w"].numpy()
    np.testing.assert_allclose(w16, tensors["w"].numpy(), rtol=1e-2, atol=1e-2)
    assert os.path.getsize(path) < 8 + 200 + 3 * 4 * 4


@pytest.mark.skipif(os.environ.get("AXYVORA_TEST_DOWNLOADS") != "1",
                    reason="network test (set AXYVORA_TEST_DOWNLOADS=1)")
def test_mnist_download(tmp_path):
    ds = datasets.MNIST(str(tmp_path), train=False)
    assert len(ds) == 10000
    x, y = ds[0]
    assert x.shape == (1, 28, 28) and 0 <= y <= 9
    xb, yb = next(iter(DataLoader(ds, batch_size=32)))
    assert xb.shape == (32, 1, 28, 28)
