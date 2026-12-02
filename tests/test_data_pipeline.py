"""Data pipelines: process workers, streaming / sharded datasets, CIFAR-10 / IMDB loaders, transforms."""

import hashlib
import io
import json
import os
import tarfile

import numpy as np
import pytest

import axyvora as ax
from axyvora.data import (
    DataLoader,
    Dataset,
    IterableDataset,
    ShardedDataset,
    StreamingDataset,
    WorkerError,
    get_worker_info,
    transforms,
    write_shards,
)
from axyvora.data import datasets as D

R = np.random.default_rng(0)


# ---- picklable test datasets (module level, so spawned workers can import them) ---- #
class SquareDataset(Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return np.array([i, i * i], dtype=np.float32), i % 3


class WorkerIdDataset(Dataset):
    def __len__(self):
        return 40

    def __getitem__(self, i):
        info = get_worker_info()
        # deliberately the legacy global RNG: workers must seed it differently
        return np.array([info.id if info else -1, np.random.randint(0, 10 ** 9)], dtype=np.int64)  # noqa: NPY002


class FailingDataset(SquareDataset):
    def __getitem__(self, i):
        if i == 13:
            raise ValueError("bad sample 13")
        return super().__getitem__(i)


class CrashingDataset(SquareDataset):
    def __getitem__(self, i):
        if i == 7:
            os._exit(3)
        return super().__getitem__(i)


class ShardedRange(IterableDataset):
    """Each worker yields its stride of range(n)."""

    def __init__(self, n):
        self.n = n

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        for i in range(wid, self.n, nw):
            yield np.array([i], dtype=np.int64)


def double(batch):
    x, y = batch
    return x * 2, y


# --------------------------------------------------------------------------- #
# process workers
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("shuffle", [False, True])
def test_process_workers_match_single_process_order(shuffle):
    ds = SquareDataset(103)
    ref = [(x.numpy(), y.numpy()) for x, y in DataLoader(ds, batch_size=8, shuffle=shuffle, seed=5)]
    got = [(x.numpy(), y.numpy()) for x, y in DataLoader(ds, batch_size=8, shuffle=shuffle, seed=5, num_workers=3,
                                                         worker_type="process", transform=None)]
    assert len(got) == len(ref) == 13
    for (a, b), (c, d) in zip(ref, got):
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)


def test_process_workers_apply_transform_and_seed_workers_differently():
    out = list(DataLoader(SquareDataset(10), batch_size=5, num_workers=2, worker_type="process", transform=double))
    np.testing.assert_array_equal(out[0][0].numpy()[:, 0], [0, 2, 4, 6, 8])
    rows = np.concatenate([b.numpy() for b in DataLoader(WorkerIdDataset(), batch_size=4, num_workers=2,
                                                         worker_type="process", seed=1)])
    assert set(rows[:, 0]) == {0, 1}
    by_worker = {w: set(rows[rows[:, 0] == w, 1]) for w in (0, 1)}
    assert not (by_worker[0] & by_worker[1])  # legacy np.random is seeded per worker


def test_worker_exception_is_reraised_with_traceback():
    with pytest.raises(WorkerError, match="bad sample 13") as e:
        list(DataLoader(FailingDataset(30), batch_size=4, num_workers=2, worker_type="process"))
    assert "Traceback" in str(e.value) and "ValueError" in str(e.value)


def test_worker_crash_is_detected():
    with pytest.raises(WorkerError, match="exited unexpectedly"):
        list(DataLoader(CrashingDataset(30), batch_size=4, num_workers=2, worker_type="process"))


def test_early_break_shuts_workers_down():
    import multiprocessing as mp

    before = len(mp.active_children())
    for i, _ in enumerate(DataLoader(SquareDataset(200), batch_size=4, num_workers=3, worker_type="process")):
        if i == 2:
            break
    import time

    deadline = time.time() + 10
    while len(mp.active_children()) > before and time.time() < deadline:
        time.sleep(0.05)
    assert len(mp.active_children()) <= before


def test_iterable_dataset_with_process_workers():
    batches = list(DataLoader(ShardedRange(23), batch_size=4, num_workers=2, worker_type="process"))
    values = sorted(int(v) for b in batches for v in b.numpy().ravel())
    assert values == list(range(23))
    again = list(DataLoader(ShardedRange(23), batch_size=4, num_workers=2, worker_type="process"))
    for a, b in zip(batches, again):  # round-robin order is deterministic
        np.testing.assert_array_equal(a.numpy(), b.numpy())


def test_invalid_worker_type():
    with pytest.raises(ValueError):
        DataLoader(SquareDataset(3), worker_type="gpu")


def test_iterable_transform_applies_without_workers():
    out = list(DataLoader(ShardedRange(4), batch_size=2, transform=lambda b: b * 10))
    np.testing.assert_array_equal(out[0].numpy().ravel(), [0, 10])


# --------------------------------------------------------------------------- #
# shards and streaming
# --------------------------------------------------------------------------- #
def test_write_and_read_npz_shards_across_ranks_and_workers(tmp_path):
    x = np.arange(100, dtype=np.float32).reshape(50, 2)
    y = np.arange(50, dtype=np.int64)
    paths = write_shards((x, y), str(tmp_path), samples_per_shard=6)
    assert len(paths) == 9
    seen = []
    for rank in range(2):
        ds = ShardedDataset(str(tmp_path / "*.npz"), rank=rank, world_size=2)
        loader = DataLoader(ds, batch_size=5, num_workers=2, worker_type="process")
        for xb, yb in loader:
            np.testing.assert_array_equal(xb.numpy()[:, 0], yb.numpy() * 2)
            seen += yb.numpy().tolist()
    assert sorted(seen) == list(range(50))  # each sample exactly once over ranks x workers


def test_shard_and_buffer_shuffling_is_seeded_per_epoch(tmp_path):
    write_shards(np.arange(60), str(tmp_path), samples_per_shard=10)
    ds = ShardedDataset(str(tmp_path / "*.npz"), shuffle_shards=True, shuffle_buffer=16, seed=3)
    e0 = [int(v) for v in ds]
    assert sorted(e0) == list(range(60)) and e0 != list(range(60))
    assert [int(v) for v in ds] == e0
    ds.set_epoch(1)
    assert [int(v) for v in ds] != e0
    uneven = ShardedDataset(str(tmp_path / "*.npz"), rank=1, world_size=4, drop_uneven=True)
    assert len(uneven.my_shards()) == 1
    with pytest.raises(ValueError, match="cannot be split"):
        ShardedDataset(str(tmp_path / "*.npz"), rank=0, world_size=7).my_shards()


def test_jsonl_csv_txt_shards_and_env_rank(tmp_path, monkeypatch):
    write_shards([{"text": f"t{i}", "label": i % 2} for i in range(7)], str(tmp_path / "j"), 3)
    assert [r["text"] for r in ShardedDataset(str(tmp_path / "j" / "*.jsonl"))] == [f"t{i}" for i in range(7)]
    (tmp_path / "a.csv").write_text("x,y\n1,2\n3,4\n")
    assert list(ShardedDataset([str(tmp_path / "a.csv")])) == [{"x": "1", "y": "2"}, {"x": "3", "y": "4"}]
    (tmp_path / "a.txt").write_text("hello\nworld\n")
    assert list(ShardedDataset([str(tmp_path / "a.txt")], transform=str.upper)) == ["HELLO", "WORLD"]
    monkeypatch.setenv("AXYVORA_RANK", "1")
    monkeypatch.setenv("AXYVORA_WORLD_SIZE", "3")
    assert [r["text"] for r in ShardedDataset(str(tmp_path / "j" / "*.jsonl"))] == ["t3", "t4", "t5"]
    with pytest.raises(FileNotFoundError):
        ShardedDataset(str(tmp_path / "missing" / "*.npz"))


def test_streaming_dataset_splits_items_and_restarts():
    def source():
        return iter(range(20))

    ds0, ds1 = StreamingDataset(source, rank=0, world_size=2), StreamingDataset(source, rank=1, world_size=2)
    assert sorted(list(ds0) + list(ds1)) == list(range(20)) and list(ds0) == list(range(0, 20, 2))
    shuffled = StreamingDataset(source, shuffle_buffer=5, seed=1, transform=lambda v: v * 10)
    out = list(shuffled)
    assert sorted(out) == [v * 10 for v in range(20)] and out != sorted(out)
    with pytest.raises(TypeError):
        StreamingDataset(range(3))


# --------------------------------------------------------------------------- #
# transforms
# --------------------------------------------------------------------------- #
def test_color_jitter_and_text_transforms():
    ax.manual_seed(0)
    imgs = R.random((8, 3, 4, 4)).astype(np.float32)
    out = transforms.ColorJitter(0.4, 0.4, 0.4)(imgs)
    assert out.shape == imgs.shape and out.dtype == np.float32 and 0 <= out.min() and out.max() <= 1
    assert not np.allclose(out, imgs)
    np.testing.assert_allclose(transforms.ColorJitter()(imgs[0]), imgs[0], atol=1e-6)  # identity when all 0
    with pytest.raises(ValueError):
        transforms.ColorJitter(saturation=0.2)(R.random((1, 1, 4, 4)))
    with pytest.raises(ValueError):
        transforms.ColorJitter(brightness=1.5)

    class Tok:
        def encode(self, s):
            return [ord(c) for c in s]

    ids = transforms.Tokenize(Tok())("hey")
    np.testing.assert_array_equal(transforms.PadOrTruncate(5)(ids), [104, 101, 121, 0, 0])
    np.testing.assert_array_equal(transforms.PadOrTruncate(2, side="left")(ids), [104, 101])
    np.testing.assert_array_equal(transforms.PadOrTruncate(4, pad_id=9, side="left")(ids), [9, 104, 101, 121])


# --------------------------------------------------------------------------- #
# CIFAR-10 / IMDB (offline: synthetic archives with the real layout)
# --------------------------------------------------------------------------- #
def _md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def _add(tf, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))


def test_cifar10_loader_from_binary_archive(tmp_path, monkeypatch):
    src = tmp_path / "src.tar.gz"
    records = {}
    with tarfile.open(src, "w:gz") as tf:
        for name in D.CIFAR10._train + D.CIFAR10._test:
            n = 4
            labels = R.integers(0, 10, n, dtype=np.uint8)
            pixels = R.integers(0, 256, (n, 3072), dtype=np.uint8)
            records[name] = (labels, pixels)
            _add(tf, name, np.concatenate([labels[:, None], pixels], axis=1).tobytes())
        _add(tf, "../evil.txt", b"never extracted")
    monkeypatch.setattr(D.CIFAR10, "urls", [src.as_uri()])
    monkeypatch.setattr(D.CIFAR10, "md5", _md5(src))
    train = D.CIFAR10(root=str(tmp_path / "data"), train=True)
    test = D.CIFAR10(root=str(tmp_path / "data"), train=False)
    assert len(train) == 20 and len(test) == 4
    x, y = train[5]
    lab, pix = records["cifar-10-batches-bin/data_batch_2.bin"]
    assert y == lab[1] and x.shape == (3, 32, 32) and x.dtype == np.float32
    np.testing.assert_allclose(x, pix[1].reshape(3, 32, 32) / 255.0)
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "data" / "evil.txt").exists()
    xb, yb = next(iter(DataLoader(train, batch_size=8)))
    assert xb.shape == (8, 3, 32, 32)
    os.remove(tmp_path / "data" / "CIFAR10" / "train.npz")
    monkeypatch.setattr(D.CIFAR10, "md5", "0" * 32)  # corrupted / tampered archive
    with pytest.raises(RuntimeError, match="checksum|download"):
        D.CIFAR10(root=str(tmp_path / "data"), train=True)


def test_imdb_loader_from_archive(tmp_path, monkeypatch):
    src = tmp_path / "imdb.tar.gz"
    with tarfile.open(src, "w:gz") as tf:
        for split in ("train", "test"):
            for lab in ("pos", "neg"):
                for i in range(3):
                    _add(tf, f"aclImdb/{split}/{lab}/{i}_{7 if lab == 'pos' else 2}.txt",
                         f"{split} {lab} review {i} – great".encode())
        _add(tf, "aclImdb/train/unsup/0_0.txt", b"unlabelled, ignored")
        _add(tf, "aclImdb/README", b"readme")
    monkeypatch.setattr(D.IMDB, "urls", [src.as_uri()])
    monkeypatch.setattr(D.IMDB, "md5", _md5(src))
    train = D.IMDB(root=str(tmp_path), train=True)
    assert len(train) == 6 and train.labels.sum() == 3
    text, label = train[0]
    assert isinstance(text, str) and label in (0, 1) and "–" in text

    class Tok:
        def encode(self, s):
            return [len(w) for w in s.split()]

    tok_ds = D.IMDB(root=str(tmp_path), train=False, tokenizer=Tok(), max_length=3)
    ids, _ = tok_ds[0]
    assert ids.dtype == np.int64 and len(ids) == 3
    assert json.loads(open(tmp_path / "IMDB" / "test.jsonl").readline())["label"] in (0, 1)


NETWORK = os.environ.get("AXYVORA_TEST_DOWNLOADS") == "1"


@pytest.mark.skipif(not NETWORK, reason="network test (set AXYVORA_TEST_DOWNLOADS=1)")
def test_real_cifar10_and_imdb_downloads(tmp_path):  # pragma: no cover - network
    root = os.environ.get("AXYVORA_DATA", str(tmp_path))
    train = D.CIFAR10(root=root, train=True)
    assert len(train) == 50000 and np.bincount(train.labels).tolist() == [5000] * 10
    assert len(D.CIFAR10(root=root, train=False)) == 10000
    imdb = D.IMDB(root=root, train=True)
    assert len(imdb) == 25000 and imdb.labels.sum() == 12500


def test_persistent_workers_reuse_processes_and_discard_stale_results():
    ds = SquareDataset(60)
    ref = [y.numpy() for _, y in DataLoader(ds, batch_size=7)]
    loader = DataLoader(ds, batch_size=7, num_workers=2, worker_type="process", persistent_workers=True)
    first = [y.numpy() for _, y in loader]
    procs = list(loader._pool.procs)
    for i, _ in enumerate(loader):  # abandon an epoch with batches still in flight
        if i == 1:
            break
    again = [y.numpy() for _, y in loader]
    assert loader._pool.procs == procs and all(p.is_alive() for p in procs)  # same processes
    for r, a, b in zip(ref, first, again):
        np.testing.assert_array_equal(r, a)
        np.testing.assert_array_equal(r, b)
    loader.close()
    assert loader._pool is None
    for p in procs:
        p.join(5)
        assert not p.is_alive()


def test_trainer_fits_on_a_streaming_dataset(tmp_path):
    # regression: Trainer called len() on loaders over iterable datasets, which raises TypeError
    import axyvora.nn as nn
    from axyvora.train import Trainer

    x = R.standard_normal((64, 3)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.int64)
    write_shards((x, y), str(tmp_path), samples_per_shard=16)
    loader = DataLoader(ShardedDataset(str(tmp_path / "*.npz")), batch_size=16)
    model = nn.Sequential(nn.Linear(3, 8), nn.ReLU(), nn.Linear(8, 2))
    hist = Trainer(model, ax.optim.Adam(model.parameters(), lr=1e-2), nn.CrossEntropyLoss(), verbose=0).fit(
        loader, epochs=3)
    assert len(hist.history["loss"]) == 3
