"""Datasets, samplers and the ``DataLoader``."""

from __future__ import annotations

import collections.abc as cabc
import math
import queue
from typing import Any, Callable, Generic, Iterable, Iterator, Optional, Sequence, TypeVar, Union

import numpy as np

from .. import dtypes as _dt
from .._state import RNG
from .._tensor import Tensor, _make

__all__ = [
    "Dataset", "IterableDataset", "TensorDataset", "Subset", "ConcatDataset", "random_split",
    "Sampler", "SequentialSampler", "RandomSampler", "SubsetRandomSampler", "WeightedRandomSampler",
    "BatchSampler", "DataLoader", "default_collate",
]

T = TypeVar("T")


class Dataset(Generic[T]):
    """Map-style dataset: implement ``__getitem__`` and ``__len__``.

    Optionally implement ``__getitems__(indices)`` to return a whole batch at
    once; :class:`DataLoader` uses it to avoid per-sample Python overhead.
    """

    def __getitem__(self, index: int) -> T:  # pragma: no cover - abstract
        raise NotImplementedError

    def __len__(self) -> int:  # pragma: no cover - abstract
        raise NotImplementedError

    def __add__(self, other: "Dataset") -> "ConcatDataset":
        return ConcatDataset([self, other])


class IterableDataset(Generic[T]):
    """Stream-style dataset: implement ``__iter__``."""

    def __iter__(self) -> Iterator[T]:  # pragma: no cover - abstract
        raise NotImplementedError


def _to_array(x: Any) -> np.ndarray:
    if isinstance(x, Tensor):
        return x.numpy()
    arr = np.asarray(x)
    return arr


class TensorDataset(Dataset):
    """Dataset wrapping arrays/tensors that share their first dimension.

    Batches are gathered with one vectorised indexing operation per array.
    """

    def __init__(self, *arrays: Any) -> None:
        if not arrays:
            raise ValueError("TensorDataset needs at least one array")
        self.arrays = [_to_array(a) for a in arrays]
        n = len(self.arrays[0])
        if any(len(a) != n for a in self.arrays):
            raise ValueError("all arrays must have the same length")

    def __getitem__(self, index: int) -> tuple:
        return tuple(a[index] for a in self.arrays)

    def __getitems__(self, indices: Sequence[int]) -> tuple:
        idx = np.asarray(indices)
        return tuple(a[idx] for a in self.arrays)

    def __len__(self) -> int:
        return len(self.arrays[0])


class Subset(Dataset):
    def __init__(self, dataset: Dataset, indices: Sequence[int]) -> None:
        self.dataset, self.indices = dataset, list(indices)

    def __getitem__(self, i: int) -> Any:
        return self.dataset[self.indices[i]]

    def __getitems__(self, idx: Sequence[int]) -> Any:
        mapped = [self.indices[i] for i in idx]
        if hasattr(self.dataset, "__getitems__"):
            return self.dataset.__getitems__(mapped)
        return [self.dataset[i] for i in mapped]

    def __len__(self) -> int:
        return len(self.indices)


class ConcatDataset(Dataset):
    def __init__(self, datasets: Iterable[Dataset]) -> None:
        self.datasets = list(datasets)
        self.cumulative = np.cumsum([len(d) for d in self.datasets]).tolist()

    def __len__(self) -> int:
        return self.cumulative[-1] if self.cumulative else 0

    def __getitem__(self, idx: int) -> Any:
        if idx < 0:
            idx += len(self)
        d = int(np.searchsorted(self.cumulative, idx, side="right"))
        start = 0 if d == 0 else self.cumulative[d - 1]
        return self.datasets[d][idx - start]


def random_split(dataset: Dataset, lengths: Sequence[Union[int, float]], seed: Optional[int] = None) -> list[Subset]:
    """Split into non-overlapping subsets; ``lengths`` may be counts or fractions."""
    n = len(dataset)
    if all(isinstance(x, float) for x in lengths) and math.isclose(sum(lengths), 1.0):
        counts = [int(math.floor(n * f)) for f in lengths]
        for i in range(n - sum(counts)):
            counts[i % len(counts)] += 1
    else:
        counts = [int(x) for x in lengths]
    if sum(counts) != n:
        raise ValueError("sum of input lengths does not equal the length of the input dataset")
    rng = np.random.default_rng(seed) if seed is not None else RNG.generator
    perm = rng.permutation(n)
    out, start = [], 0
    for c in counts:
        out.append(Subset(dataset, perm[start:start + c].tolist()))
        start += c
    return out


# --------------------------------------------------------------------------- #
# samplers
# --------------------------------------------------------------------------- #
class Sampler:
    def __iter__(self) -> Iterator[int]:  # pragma: no cover - abstract
        raise NotImplementedError


class SequentialSampler(Sampler):
    def __init__(self, data_source: Any) -> None:
        self.n = len(data_source)

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.n))

    def __len__(self) -> int:
        return self.n


class RandomSampler(Sampler):
    def __init__(self, data_source: Any, replacement: bool = False, num_samples: Optional[int] = None,
                 seed: Optional[int] = None) -> None:
        self.n = len(data_source)
        self.replacement = replacement
        self.num_samples = num_samples or self.n
        self._rng = np.random.default_rng(seed) if seed is not None else None

    def __iter__(self) -> Iterator[int]:
        rng = self._rng or RNG.generator
        if self.replacement:
            return iter(rng.integers(0, self.n, size=self.num_samples).tolist())
        return iter(rng.permutation(self.n)[: self.num_samples].tolist())

    def __len__(self) -> int:
        return self.num_samples


class SubsetRandomSampler(Sampler):
    def __init__(self, indices: Sequence[int]) -> None:
        self.indices = list(indices)

    def __iter__(self) -> Iterator[int]:
        perm = RNG.generator.permutation(len(self.indices))
        return (self.indices[i] for i in perm)

    def __len__(self) -> int:
        return len(self.indices)


class WeightedRandomSampler(Sampler):
    """Sample indices with probability proportional to ``weights`` (class balancing)."""

    def __init__(self, weights: Sequence[float], num_samples: int, replacement: bool = True) -> None:
        w = np.asarray(weights, dtype=np.float64)
        self.p = w / w.sum()
        self.num_samples, self.replacement = num_samples, replacement

    def __iter__(self) -> Iterator[int]:
        return iter(RNG.generator.choice(len(self.p), self.num_samples, replace=self.replacement, p=self.p).tolist())

    def __len__(self) -> int:
        return self.num_samples


class BatchSampler(Sampler):
    def __init__(self, sampler: Iterable[int], batch_size: int, drop_last: bool) -> None:
        self.sampler, self.batch_size, self.drop_last = sampler, batch_size, drop_last

    def __iter__(self) -> Iterator[list[int]]:
        batch: list[int] = []
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch and not self.drop_last:
            yield batch

    def __len__(self) -> int:
        n = len(self.sampler)  # type: ignore[arg-type]
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)


# --------------------------------------------------------------------------- #
# collation
# --------------------------------------------------------------------------- #
def _as_batch_tensor(arr: np.ndarray) -> Tensor:
    if arr.dtype == np.float64:
        arr = arr.astype(_dt.get_default_dtype())
    return _make(np.ascontiguousarray(arr))


def default_collate(batch: Any) -> Any:
    """Stack a list of samples into batched tensors (recursing into tuples/dicts).

    ``float64`` NumPy data is converted to the default float dtype (``float32``).
    """
    elem = batch[0]
    if isinstance(elem, Tensor):
        return _as_batch_tensor(np.stack([b.numpy() for b in batch]))
    if isinstance(elem, np.ndarray):
        return _as_batch_tensor(np.stack(batch))
    if isinstance(elem, (bool, np.bool_)):
        return _make(np.asarray(batch, dtype=np.bool_))
    if isinstance(elem, (int, np.integer)):
        return _make(np.asarray(batch, dtype=np.int64))
    if isinstance(elem, (float, np.floating)):
        return _make(np.asarray(batch, dtype=_dt.get_default_dtype()))
    if isinstance(elem, (str, bytes)):
        return list(batch)
    if isinstance(elem, cabc.Mapping):
        return {k: default_collate([b[k] for b in batch]) for k in elem}
    if isinstance(elem, tuple) and hasattr(elem, "_fields"):
        return type(elem)(*(default_collate(list(s)) for s in zip(*batch)))
    if isinstance(elem, cabc.Sequence):
        return [default_collate(list(s)) for s in zip(*batch)] if not isinstance(elem, tuple) else \
            tuple(default_collate(list(s)) for s in zip(*batch))
    return batch


def _collate_columns(cols: Any) -> Any:
    """Collate the output of ``__getitems__`` (already-batched arrays)."""
    if isinstance(cols, tuple):
        return tuple(_collate_columns(c) for c in cols)
    if isinstance(cols, list) and cols and not isinstance(cols[0], np.ndarray):
        return default_collate(cols)
    if isinstance(cols, dict):
        return {k: _collate_columns(v) for k, v in cols.items()}
    if isinstance(cols, np.ndarray):
        return _as_batch_tensor(cols)
    if isinstance(cols, Tensor):
        return cols
    return default_collate(cols)


class _Fetcher:
    """Picklable batch loader shipped to worker processes."""

    def __init__(self, dataset: Any, collate_fn: Optional[Callable], transform: Optional[Callable]) -> None:
        self.dataset, self.collate_fn, self.transform = dataset, collate_fn, transform

    def __call__(self, indices: list[int]) -> Any:
        ds = self.dataset
        if self.collate_fn is None and hasattr(ds, "__getitems__"):
            batch = _collate_columns(ds.__getitems__(indices))
        else:
            batch = (self.collate_fn or default_collate)([ds[i] for i in indices])
        return self.transform(batch) if self.transform is not None else batch


class _IterBatcher:
    """Picklable "iterate + batch" function for iterable datasets in worker processes."""

    def __init__(self, dataset: Any, batch_size: Optional[int], collate_fn: Optional[Callable],
                 drop_last: bool, transform: Optional[Callable]) -> None:
        self.dataset, self.batch_size, self.collate_fn = dataset, batch_size, collate_fn
        self.drop_last, self.transform = drop_last, transform

    def __call__(self) -> Iterator[Any]:
        collate = self.collate_fn or default_collate
        buf = []
        for sample in self.dataset:
            if not self.batch_size:
                yield sample
                continue
            buf.append(sample)
            if len(buf) == self.batch_size:
                yield self._out(collate(buf))
                buf = []
        if buf and self.batch_size and not self.drop_last:
            yield self._out(collate(buf))

    def _out(self, batch: Any) -> Any:
        return self.transform(batch) if self.transform is not None else batch


class DataLoader:
    """Iterate over a dataset in (shuffled) mini-batches.

    Args:
        dataset: map-style or iterable dataset.
        batch_size: samples per batch (``None`` disables batching).
        shuffle: reshuffle every epoch (uses the global seed, or ``seed``).
        num_workers: number of background workers prefetching batches.
        collate_fn: custom batch assembly function.
        drop_last: drop the final incomplete batch.
        prefetch_factor: batches kept in flight per worker.
        worker_type: ``"thread"`` (default; best when loading is NumPy-bound) or
            ``"process"`` (separate processes; best for Python-heavy decoding and
            augmentation — the dataset, collate and transform must be picklable).
        worker_init_fn: called with the worker id at the start of each worker process.
        multiprocessing_context: ``"spawn"``, ``"fork"`` or ``"forkserver"``. If None: the method
            set with ``multiprocessing.set_start_method``, else the platform default with ``fork``
            replaced by ``forkserver`` (forking a process that runs threads can deadlock).
        timeout: seconds to wait for a batch from process workers before raising.
        persistent_workers: keep process workers alive between epochs (starting a process
            costs ~0.5 s, which dominates short epochs); call :meth:`close` (or rely on
            garbage collection) to stop them. Map-style datasets only: the workers of an
            iterable dataset start anew every epoch.

    Process workers get distinct seeds (``seed`` or the global RNG, plus the worker id)
    and :func:`axyvora.data.get_worker_info`; iterable datasets use it to read
    disjoint shards. Batches come back in the same order as with ``num_workers=0``
    (map-style), or round-robin across workers (iterable). Errors raised in a worker
    are re-raised as :class:`~axyvora.data.workers.WorkerError` with its traceback.
    """

    def __init__(self, dataset: Any, batch_size: Optional[int] = 1, shuffle: bool = False,
                 sampler: Optional[Sampler] = None, batch_sampler: Optional[Sampler] = None, num_workers: int = 0,
                 collate_fn: Optional[Callable] = None, drop_last: bool = False, prefetch_factor: int = 2,
                 seed: Optional[int] = None, transform: Optional[Callable] = None, worker_type: str = "thread",
                 worker_init_fn: Optional[Callable] = None, multiprocessing_context: Optional[str] = None,
                 timeout: Optional[float] = None, persistent_workers: bool = False) -> None:
        if worker_type not in ("thread", "process"):
            raise ValueError("worker_type must be 'thread' or 'process'")
        self.worker_type, self.worker_init_fn = worker_type, worker_init_fn
        self.multiprocessing_context, self.timeout, self.seed = multiprocessing_context, timeout, seed
        self.persistent_workers = persistent_workers
        self._pool: Any = None
        self.dataset = dataset
        self.batch_size, self.drop_last = batch_size, drop_last
        self.num_workers, self.prefetch_factor = num_workers, prefetch_factor
        self.collate_fn = collate_fn
        self.transform = transform
        self._iterable = isinstance(dataset, IterableDataset) or (
            not hasattr(dataset, "__getitem__") and hasattr(dataset, "__iter__"))
        if self._iterable:
            if shuffle or sampler is not None:
                raise ValueError("shuffle/sampler are not supported for iterable datasets")
            self.batch_sampler = None
            return
        if batch_sampler is not None:
            self.batch_sampler = batch_sampler
        else:
            if sampler is None:
                sampler = RandomSampler(dataset, seed=seed) if shuffle else SequentialSampler(dataset)
            self.batch_sampler = BatchSampler(sampler, batch_size, drop_last) if batch_size else None
            self.sampler = sampler

    def __len__(self) -> int:
        if self._iterable:
            raise TypeError("length of a DataLoader over an IterableDataset is unknown")
        if self.batch_sampler is None:
            return len(self.dataset)
        return len(self.batch_sampler)

    def _fetch(self, indices: list[int]) -> Any:
        return _Fetcher(self.dataset, self.collate_fn, self.transform)(indices)

    def _worker_seed(self) -> int:
        base = self.seed if self.seed is not None else int(RNG.generator.integers(0, 2 ** 31 - 1))
        self._epoch = getattr(self, "_epoch", -1) + 1
        return int(base) * 1000 + self._epoch * 97

    def _iter_iterable(self) -> Iterator[Any]:
        yield from _IterBatcher(self.dataset, self.batch_size, self.collate_fn, self.drop_last, self.transform)()

    def __iter__(self) -> Iterator[Any]:
        if self._iterable:
            if self.num_workers > 0 and self.worker_type == "process":
                from .workers import process_iterable

                make = _IterBatcher(self.dataset, self.batch_size, self.collate_fn, self.drop_last, self.transform)
                yield from process_iterable(make, self.dataset, self.num_workers, self._worker_seed(),
                                            self.worker_init_fn, self.multiprocessing_context, self.timeout)
                return
            yield from self._iter_iterable()
            return
        if self.batch_sampler is None:
            for i in self.sampler:
                yield self.dataset[i]
            return
        batches = iter(self.batch_sampler)
        if self.num_workers <= 0:
            for idx in batches:
                yield self._fetch(idx)
            return
        if self.worker_type == "process" and self.persistent_workers:
            from .workers import WorkerPool

            if self._pool is None:
                self._pool = WorkerPool(_Fetcher(self.dataset, self.collate_fn, self.transform), self.num_workers,
                                        self._worker_seed(), self.worker_init_fn, self.multiprocessing_context)
            yield from self._pool.run(batches, self.prefetch_factor, self.timeout)
            return
        if self.worker_type == "process":
            from .workers import process_batches

            yield from process_batches(_Fetcher(self.dataset, self.collate_fn, self.transform), batches,
                                       self.num_workers, self.prefetch_factor, self._worker_seed(),
                                       self.worker_init_fn, self.multiprocessing_context, self.timeout)
            return
        yield from self._threaded(batches)

    def close(self) -> None:
        """Stop persistent worker processes (no-op otherwise)."""
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass

    def _threaded(self, batches: Iterator[list[int]]) -> Iterator[Any]:
        """Background threads fetch batches in order; NumPy releases the GIL in most kernels."""
        from concurrent.futures import ThreadPoolExecutor

        depth = max(1, self.num_workers * self.prefetch_factor)
        with ThreadPoolExecutor(max_workers=self.num_workers, thread_name_prefix="axyvora-loader") as pool:
            pending: "queue.Queue" = queue.Queue()
            for idx in batches:
                pending.put(pool.submit(self._fetch, idx))
                if pending.qsize() >= depth:
                    yield pending.get().result()
            while not pending.empty():
                yield pending.get().result()

