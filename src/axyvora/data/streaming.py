"""Streaming and sharded datasets.

Large datasets are stored as many *shards* (files) and read sequentially, so
memory use is bounded by one shard plus a shuffle buffer:

* :func:`write_shards` splits arrays (or records) into ``.npz`` / ``.jsonl`` shards;
* :class:`ShardedDataset` streams samples from shard files — ``.npz`` / ``.npy``
  (rows of arrays), ``.jsonl`` (dicts), ``.csv`` (dicts of strings), ``.txt``
  (lines) or a custom ``reader``. Shards are split across distributed ranks and
  across ``DataLoader`` worker processes, so every sample is read exactly once
  per epoch; shard order and a bounded shuffle buffer are reseeded per epoch
  (:meth:`ShardedDataset.set_epoch`);
* :class:`StreamingDataset` wraps any re-iterable source (a generator factory,
  a database cursor factory, an HTTP line stream...) with the same worker
  splitting, shuffle buffer and transforms.
"""

from __future__ import annotations

import csv
import glob
import json
import os
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence, Union

import numpy as np

from .dataset import IterableDataset
from .workers import get_worker_info

__all__ = ["ShardedDataset", "StreamingDataset", "write_shards", "shuffle_buffer", "distributed_rank"]


def distributed_rank() -> tuple[int, int]:
    """(rank, world_size) from ``AXYVORA_RANK`` / ``AXYVORA_WORLD_SIZE`` (or ``RANK`` / ``WORLD_SIZE``).

    Defaults to (0, 1) when unset."""
    rank = os.environ.get("AXYVORA_RANK", os.environ.get("RANK", "0"))
    world = os.environ.get("AXYVORA_WORLD_SIZE", os.environ.get("WORLD_SIZE", "1"))
    return int(rank), int(world)


def shuffle_buffer(items: Iterable[Any], size: int, rng: np.random.Generator) -> Iterator[Any]:
    """Approximate shuffling of a stream with a buffer of ``size`` items (``size <= 1``: no shuffling)."""
    if size <= 1:
        yield from items
        return
    buf: list = []
    for item in items:
        if len(buf) < size:
            buf.append(item)
            continue
        j = int(rng.integers(size))
        yield buf[j]
        buf[j] = item
    rng.shuffle(buf)
    yield from buf


# --------------------------------------------------------------------------- #
# shard readers / writers
# --------------------------------------------------------------------------- #
def _read_npz(path: str) -> Iterator[Any]:
    with np.load(path, allow_pickle=False) as z:
        keys = sorted(z.files)
        arrays = [z[k] for k in keys]
    n = len(arrays[0])
    if any(len(a) != n for a in arrays):
        raise ValueError(f"{path}: arrays have different lengths")
    single = keys == ["arr_0"]
    for i in range(n):
        yield arrays[0][i] if single else tuple(a[i] for a in arrays)


def _read_npy(path: str) -> Iterator[Any]:
    yield from np.load(path, allow_pickle=False)


def _read_jsonl(path: str) -> Iterator[Any]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _read_csv(path: str) -> Iterator[Any]:
    with open(path, newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def _read_txt(path: str) -> Iterator[Any]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield line.rstrip("\n")


READERS: dict[str, Callable[[str], Iterator[Any]]] = {
    ".npz": _read_npz, ".npy": _read_npy, ".jsonl": _read_jsonl, ".csv": _read_csv, ".txt": _read_txt,
}


def write_shards(data: Union[Sequence[np.ndarray], Sequence[dict], np.ndarray], directory: str,
                 samples_per_shard: int, prefix: str = "shard") -> list[str]:
    """Write ``data`` as shards; returns the file paths.

    ``data`` is an array, a tuple/list of equally long arrays (-> ``.npz`` with keys
    ``a0, a1, ...``, read back as tuples) or a list of JSON-serialisable dicts (-> ``.jsonl``).
    """
    if samples_per_shard < 1:
        raise ValueError("samples_per_shard must be >= 1")
    os.makedirs(directory, exist_ok=True)
    paths = []
    if isinstance(data, np.ndarray) or (isinstance(data, (list, tuple)) and data and isinstance(data[0], np.ndarray)):
        arrays = [data] if isinstance(data, np.ndarray) else list(data)
        n = len(arrays[0])
        if any(len(a) != n for a in arrays):
            raise ValueError("all arrays must have the same length")
        for k, start in enumerate(range(0, n, samples_per_shard)):
            path = os.path.join(directory, f"{prefix}-{k:05d}.npz")
            chunk = [a[start:start + samples_per_shard] for a in arrays]
            if isinstance(data, np.ndarray):
                np.savez(path, chunk[0])
            else:
                np.savez(path, **{f"a{i}": c for i, c in enumerate(chunk)})
            paths.append(path)
        return paths
    records = list(data)
    for k, start in enumerate(range(0, len(records), samples_per_shard)):
        path = os.path.join(directory, f"{prefix}-{k:05d}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for rec in records[start:start + samples_per_shard]:
                f.write(json.dumps(rec) + "\n")
        paths.append(path)
    return paths


# --------------------------------------------------------------------------- #
# datasets
# --------------------------------------------------------------------------- #
def _split(n_items: int, rank: int, world: int) -> tuple[int, int]:
    """Global (part index, number of parts) for this rank and data-loader worker."""
    info = get_worker_info()
    wid, nw = (info.id, info.num_workers) if info is not None else (0, 1)
    return rank * nw + wid, world * nw


class ShardedDataset(IterableDataset):
    """Stream samples from shard files (see module docstring).

    Args:
        shards: list of paths or a glob pattern (sorted).
        reader: ``path -> iterator of samples``; chosen from the extension by default.
        shuffle_shards: shuffle the shard order every epoch.
        shuffle_buffer: buffer size for sample-level shuffling (0 = off).
        seed: base seed (combined with the epoch).
        rank, world_size: distributed partition (default: environment, see :func:`distributed_rank`).
        transform: applied to every sample.
        drop_uneven: with several ranks/workers, give every part the same number of shards
            (drops the remainder) so distributed training steps stay in lockstep.
    """

    def __init__(self, shards: Union[str, Sequence[str]], reader: Optional[Callable[[str], Iterator[Any]]] = None,
                 shuffle_shards: bool = False, shuffle_buffer: int = 0, seed: int = 0, rank: Optional[int] = None,
                 world_size: Optional[int] = None, transform: Optional[Callable] = None,
                 drop_uneven: bool = False) -> None:
        self.shards = sorted(glob.glob(shards)) if isinstance(shards, str) else list(shards)
        if not self.shards:
            raise FileNotFoundError(f"no shards found for {shards!r}")
        self.reader, self.transform = reader, transform
        self.shuffle_shards, self.buffer, self.seed = shuffle_shards, int(shuffle_buffer), int(seed)
        env_rank, env_world = distributed_rank()
        self.rank = env_rank if rank is None else int(rank)
        self.world_size = env_world if world_size is None else int(world_size)
        if not 0 <= self.rank < self.world_size:
            raise ValueError(f"rank {self.rank} is outside world_size {self.world_size}")
        self.drop_uneven = drop_uneven
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Change the shuffling seed (call once per epoch, on every rank)."""
        self.epoch = int(epoch)

    def _read(self, path: str) -> Iterator[Any]:
        if self.reader is not None:
            return self.reader(path)
        ext = os.path.splitext(path)[1].lower()
        if ext not in READERS:
            raise ValueError(f"no reader for {ext!r} shards; pass reader=")
        return READERS[ext](path)

    def my_shards(self) -> list[str]:
        """The shards this rank / worker reads in the current epoch."""
        order = list(self.shards)
        if self.shuffle_shards:
            rng = np.random.default_rng((self.seed, self.epoch))  # same permutation on every rank
            order = [order[i] for i in rng.permutation(len(order))]
        part, parts = _split(len(order), self.rank, self.world_size)
        if parts > len(order):
            raise ValueError(f"{len(order)} shards cannot be split over {parts} ranks x workers; write more shards")
        if self.drop_uneven:
            order = order[:len(order) - len(order) % parts]
        return order[part::parts]

    def __iter__(self) -> Iterator[Any]:
        part, _ = _split(len(self.shards), self.rank, self.world_size)
        rng = np.random.default_rng((self.seed, self.epoch, part))

        def samples() -> Iterator[Any]:
            for path in self.my_shards():
                yield from self._read(path)

        for sample in shuffle_buffer(samples(), self.buffer, rng):
            yield self.transform(sample) if self.transform is not None else sample


class StreamingDataset(IterableDataset):
    """A re-iterable stream with worker/rank splitting, shuffle buffer and transform.

    ``source`` is a callable returning a fresh iterator each epoch (e.g. a function
    that opens a file or a network stream). Items are split round-robin across
    ranks and workers (item ``i`` goes to part ``i % parts``), so each item is
    processed once per epoch; every part still reads the whole source.
    """

    def __init__(self, source: Callable[[], Iterable[Any]], transform: Optional[Callable] = None,
                 shuffle_buffer: int = 0, seed: int = 0, rank: Optional[int] = None,
                 world_size: Optional[int] = None) -> None:
        if not callable(source):
            raise TypeError("source must be a callable returning an iterable (so every epoch can restart it)")
        self.source, self.transform, self.buffer, self.seed = source, transform, int(shuffle_buffer), int(seed)
        env_rank, env_world = distributed_rank()
        self.rank = env_rank if rank is None else int(rank)
        self.world_size = env_world if world_size is None else int(world_size)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[Any]:
        part, parts = _split(0, self.rank, self.world_size)
        rng = np.random.default_rng((self.seed, self.epoch, part))
        mine = (item for i, item in enumerate(self.source()) if i % parts == part)
        for item in shuffle_buffer(mine, self.buffer, rng):
            yield self.transform(item) if self.transform is not None else item
