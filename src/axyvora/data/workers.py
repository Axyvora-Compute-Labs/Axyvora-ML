"""Process-based data-loading workers.

Each worker is a separate Python process (so Python-level decoding and
augmentation run in parallel, unlike threads, which share the GIL). The main
process sends batches of indices; workers load, transform and collate them and
send the result back. Results are re-ordered so iteration order is identical
to single-process loading.

Inside a worker, :func:`get_worker_info` describes the worker (id, number of
workers, seed, its copy of the dataset); iterable datasets use it to read
disjoint shards.
"""

from __future__ import annotations

import queue
import traceback
from typing import Any, Callable, Iterator, Optional

import numpy as np

from .._multiprocessing import get_context, start

__all__ = ["WorkerInfo", "get_worker_info", "WorkerError", "WorkerPool", "process_batches", "process_iterable"]

_INFO: Optional["WorkerInfo"] = None
_POLL = 0.1


class WorkerInfo:
    __slots__ = ("id", "num_workers", "seed", "dataset")

    def __init__(self, id: int, num_workers: int, seed: int, dataset: Any) -> None:  # noqa: A002
        self.id, self.num_workers, self.seed, self.dataset = id, num_workers, seed, dataset

    def __repr__(self) -> str:
        return f"WorkerInfo(id={self.id}, num_workers={self.num_workers}, seed={self.seed})"


def get_worker_info() -> Optional[WorkerInfo]:
    """Information about the current data-loading worker process (``None`` in the main process)."""
    return _INFO


class WorkerError(RuntimeError):
    """An exception raised inside a worker, re-raised in the main process with the worker's traceback."""


def _setup(worker_id: int, num_workers: int, seed: int, dataset: Any, init_fn: Optional[Callable]) -> None:
    global _INFO
    from .. import random as _random

    _INFO = WorkerInfo(worker_id, num_workers, seed, dataset)
    # datasets that use NumPy's legacy global RNG must not draw identical numbers in every worker
    np.random.seed(seed % (2 ** 32))  # noqa: NPY002
    _random.manual_seed(seed)
    if init_fn is not None:
        init_fn(worker_id)


def _map_worker(worker_id: int, num_workers: int, seed: int, fetch: Callable, init_fn: Optional[Callable],
                index_q: Any, result_q: Any) -> None:
    try:
        _setup(worker_id, num_workers, seed, getattr(fetch, "dataset", None), init_fn)
    except Exception:  # noqa: BLE001 - report init failures like batch failures
        result_q.put(((-1, -1), None, f"worker {worker_id} init failed:\n{traceback.format_exc()}"))
        return
    while True:
        task = index_q.get()
        if task is None:
            break
        batch_id, indices = task
        try:
            result_q.put((batch_id, fetch(indices), None))
        except Exception:  # noqa: BLE001
            result_q.put((batch_id, None, f"worker {worker_id}, batch {batch_id}:\n{traceback.format_exc()}"))


def _iter_worker(worker_id: int, num_workers: int, seed: int, make_iter: Callable, dataset: Any,
                 init_fn: Optional[Callable], result_q: Any, stop: Any) -> None:
    try:
        _setup(worker_id, num_workers, seed, dataset, init_fn)
        for item in make_iter():
            if stop.is_set():
                return
            result_q.put((worker_id, item, None))
    except Exception:  # noqa: BLE001
        result_q.put((worker_id, None, f"worker {worker_id}:\n{traceback.format_exc()}"))
        return
    result_q.put((worker_id, StopIteration, None))


def _context(name: Optional[str]) -> Any:
    return get_context(name)  # forkserver where the platform default is fork


def _check_alive(procs: list, timeout_left: Optional[float]) -> None:
    dead = [i for i, p in enumerate(procs) if not p.is_alive() and p.exitcode not in (0, None)]
    if dead:
        raise WorkerError(f"data-loading worker(s) {dead} exited unexpectedly "
                          f"(exit codes {[procs[i].exitcode for i in dead]})")
    if timeout_left is not None and timeout_left <= 0:
        raise WorkerError("timed out waiting for a batch from the data-loading workers")


def _shutdown(procs: list, queues: list) -> None:
    for q in queues:
        try:
            q.put_nowait(None)
        except Exception:  # noqa: BLE001
            pass
    for p in procs:
        p.join(timeout=2)
        if p.is_alive():
            p.terminate()
            p.join(timeout=2)


class WorkerPool:
    """Worker processes for map-style datasets, reusable across epochs (``persistent_workers``)."""

    def __init__(self, fetch: Callable[[list], Any], num_workers: int, seed: int, init_fn: Optional[Callable],
                 context: Optional[str]) -> None:
        ctx = _context(context)
        self.num_workers = num_workers
        self.index_qs = [ctx.Queue() for _ in range(num_workers)]
        self.result_q = ctx.Queue()
        self.procs = [ctx.Process(target=_map_worker, args=(w, num_workers, seed + w, fetch, init_fn,
                                                            self.index_qs[w], self.result_q),
                                  daemon=True, name=f"axyvora-loader-{w}") for w in range(num_workers)]
        for p in self.procs:
            start(p)
        self._epoch = 0
        self._closed = False

    def run(self, batches: Iterator[list], prefetch: int, timeout: Optional[float]) -> Iterator[Any]:
        """Yield the fetched ``batches`` in order. Results of an abandoned earlier epoch are discarded."""
        import time

        if self._closed:
            raise RuntimeError("worker pool is closed")
        self._epoch += 1
        epoch = self._epoch
        sent = next_out = 0
        done: dict[int, Any] = {}
        exhausted = False
        depth = max(1, self.num_workers * prefetch)
        while True:
            while not exhausted and sent - next_out < depth:
                try:
                    idx = next(batches)
                except StopIteration:
                    exhausted = True
                    break
                self.index_qs[sent % self.num_workers].put(((epoch, sent), list(idx)))
                sent += 1
            if exhausted and next_out == sent:
                return
            deadline = None if timeout is None else time.monotonic() + timeout
            while next_out not in done:
                try:
                    tag, data, err = self.result_q.get(timeout=_POLL)
                except queue.Empty:
                    _check_alive(self.procs, None if deadline is None else deadline - time.monotonic())
                    continue
                if err is not None:
                    raise WorkerError(err)
                if tag[0] == epoch:
                    done[tag[1]] = data
            yield done.pop(next_out)
            next_out += 1

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            _shutdown(self.procs, self.index_qs)


def process_batches(fetch: Callable[[list], Any], batches: Iterator[list], num_workers: int, prefetch: int,
                    seed: int, init_fn: Optional[Callable], context: Optional[str],
                    timeout: Optional[float]) -> Iterator[Any]:
    """Fetch ``batches`` of indices in fresh worker processes; yield results in order."""
    pool = WorkerPool(fetch, num_workers, seed, init_fn, context)
    try:
        yield from pool.run(batches, prefetch, timeout)
    finally:
        pool.close()


def process_iterable(make_iter: Callable[[], Iterator[Any]], dataset: Any, num_workers: int, seed: int,
                     init_fn: Optional[Callable], context: Optional[str], timeout: Optional[float]) -> Iterator[Any]:
    """Run ``make_iter`` in every worker (datasets shard themselves via :func:`get_worker_info`); yield items."""
    import time

    ctx = _context(context)
    result_q = ctx.Queue(maxsize=max(4, 4 * num_workers))
    stop = ctx.Event()
    procs = [ctx.Process(target=_iter_worker, args=(w, num_workers, seed + w, make_iter, dataset, init_fn,
                                                    result_q, stop), daemon=True, name=f"axyvora-loader-{w}")
             for w in range(num_workers)]
    for p in procs:
        start(p)
    try:
        # round-robin over workers (deterministic order for a fixed number of workers)
        buffers: list[list] = [[] for _ in range(num_workers)]
        finished = [False] * num_workers
        turn = 0
        while not all(f and not b for f, b in zip(finished, buffers)):
            if finished[turn] and not buffers[turn]:
                turn = (turn + 1) % num_workers
                continue
            deadline = None if timeout is None else time.monotonic() + timeout
            while not buffers[turn] and not finished[turn]:
                try:
                    worker_id, item, err = result_q.get(timeout=_POLL)
                except queue.Empty:
                    _check_alive(procs, None if deadline is None else deadline - time.monotonic())
                    continue
                if err is not None:
                    raise WorkerError(err)
                if item is StopIteration:
                    finished[worker_id] = True
                else:
                    buffers[worker_id].append(item)
            if buffers[turn]:
                yield buffers[turn].pop(0)
            turn = (turn + 1) % num_workers
    finally:
        stop.set()
        while True:  # drain so blocked workers can exit
            try:
                result_q.get_nowait()
            except Exception:  # noqa: BLE001
                break
        _shutdown(procs, [])
