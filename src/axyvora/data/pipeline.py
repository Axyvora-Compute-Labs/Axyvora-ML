"""Chainable input pipelines in the style of ``tf.data``.

::

    from axyvora.data import Pipeline, AUTOTUNE

    train = (Pipeline.from_tensor_slices((images, labels))
             .shuffle(10_000, seed=0)
             .map(augment, num_parallel_calls=AUTOTUNE)    # worker threads, order kept
             .batch(128, drop_remainder=True)
             .prefetch(2))                                  # next batches built in the background
    for x, y in train:                                      # every pass is a new epoch
        ...

A :class:`Pipeline` describes the steps. Iterating it runs them lazily, one element at a time, so a
pipeline over a stream never holds more than its buffers. Tuples are unpacked into the arguments
of ``map``/``filter`` functions (``lambda x, y: ...``). Batches are collated with
:func:`~axyvora.data.default_collate`. ``padded_batch`` pads variable-length items, and
``ragged_batch`` makes :class:`~axyvora.ragged.RaggedTensor` batches instead.

Parallel ``map`` and ``prefetch`` use threads, which help when the work releases the GIL (NumPy
kernels, file and network I/O, image decoding). Pure-Python transforms that need CPU
parallelism should use :class:`~axyvora.data.DataLoader` with process workers instead.
"""

from __future__ import annotations

import collections
import concurrent.futures as _cf
import json
import os
import queue
import threading
from typing import Any, Callable, Iterable, Iterator, Optional

import numpy as np

from .. import dtypes as _dt
from .._state import RNG
from .._tensor import Tensor, _make
from ..tree import TreeDef, tree_flatten, tree_unflatten
from .dataset import IterableDataset, default_collate
from .streaming import shuffle_buffer

__all__ = ["Pipeline", "AUTOTUNE", "INFINITE", "UNKNOWN"]

#: ``num_parallel_calls`` / ``buffer_size`` value meaning "pick for this machine"
AUTOTUNE = -1
#: :meth:`Pipeline.cardinality` of an endless pipeline
INFINITE = -1
#: :meth:`Pipeline.cardinality` when the length depends on the data (after ``filter``)
UNKNOWN = -2


def _workers(n: Optional[int]) -> int:
    if n is None:
        return 1
    if n == AUTOTUNE:
        return max(1, min(32, (os.cpu_count() or 2)))
    if n < 1:
        raise ValueError("num_parallel_calls must be >= 1 or AUTOTUNE")
    return int(n)


def _call(fn: Callable[..., Any], element: Any) -> Any:
    return fn(*element) if type(element) is tuple else fn(element)


def _slice(component: Any, i: int) -> Any:
    return component[i]


def _len0(x: Any) -> int:
    return len(x) if not hasattr(x, "shape") else int(x.shape[0])


class Pipeline:
    """A lazily evaluated sequence of elements, built from a source and chained transformations."""

    def __init__(self, make_iter: Callable[[], Iterator[Any]], cardinality: int = UNKNOWN, name: str = "source"):
        self._make_iter = make_iter
        self._cardinality = int(cardinality)
        self._name = name
        #: (arrays, treedef) of a from_tensor_slices source, so batch() can slice whole batches at once
        self._slices: Optional[tuple] = None

    # ------------------------------------------------------------------ #
    # sources
    # ------------------------------------------------------------------ #
    @staticmethod
    def from_tensor_slices(tensors: Any) -> "Pipeline":
        """One element per row of ``tensors`` (an array, a Tensor, or a tuple/list/dict of them)."""
        leaves, treedef = tree_flatten(tensors)
        if not leaves:
            raise ValueError("from_tensor_slices needs at least one array")
        arrays = [leaf.numpy() if isinstance(leaf, Tensor) else (leaf if isinstance(leaf, np.ndarray)
                  else np.asarray(leaf)) for leaf in leaves]
        n = _len0(arrays[0])
        if any(_len0(a) != n for a in arrays):
            raise ValueError(f"all components need the same first dimension, got {[_len0(a) for a in arrays]}")
        single = treedef.kind == "*"

        def gen() -> Iterator[Any]:
            for i in range(n):
                if single:
                    yield arrays[0][i]
                else:
                    yield tree_unflatten(treedef, [a[i] for a in arrays])

        p = Pipeline(gen, n, "from_tensor_slices")
        p._slices = (arrays, treedef)
        return p

    @staticmethod
    def from_tensors(tensors: Any) -> "Pipeline":
        """A pipeline with a single element: ``tensors`` itself."""
        return Pipeline(lambda: iter([tensors]), 1, "from_tensors")

    @staticmethod
    def from_generator(generator: Callable[[], Iterable[Any]], cardinality: int = UNKNOWN) -> "Pipeline":
        """Elements from ``generator()``, called again for every pass over the pipeline."""
        if not callable(generator):
            raise TypeError("from_generator needs a callable that returns an iterable (it is called once per pass)")
        return Pipeline(lambda: iter(generator()), cardinality, "from_generator")

    @staticmethod
    def from_dataset(dataset: Any) -> "Pipeline":
        """Wrap a map-style :class:`~axyvora.data.Dataset` (or any ``__getitem__``/``__len__`` object)
        or an iterable dataset such as :class:`~axyvora.data.StreamingDataset`."""
        if isinstance(dataset, IterableDataset) or not hasattr(dataset, "__getitem__"):
            return Pipeline(lambda: iter(dataset), UNKNOWN, "from_dataset")
        n = len(dataset)
        return Pipeline(lambda: (dataset[i] for i in range(n)), n, "from_dataset")

    @staticmethod
    def range(*args: int) -> "Pipeline":  # noqa: A003 - mirrors tf.data.Dataset.range
        """``Pipeline.range(5)``, ``Pipeline.range(2, 10, 2)``: integers like Python's ``range``."""
        r = range(*args)
        return Pipeline(lambda: iter(r), len(r), "range")

    @staticmethod
    def zip(*pipelines: "Pipeline") -> "Pipeline":  # noqa: A003
        """Tuples of one element from each pipeline; stops at the shortest."""
        if len(pipelines) == 1 and isinstance(pipelines[0], (list, tuple)):
            pipelines = tuple(pipelines[0])
        cards = [p._cardinality for p in pipelines]
        finite = [c for c in cards if c >= 0]
        card = min(finite) if finite else (INFINITE if all(c == INFINITE for c in cards) else UNKNOWN)
        if finite and any(c == UNKNOWN for c in cards):
            card = UNKNOWN
        return Pipeline(lambda: zip(*(iter(p) for p in pipelines)), card, "zip")

    # ------------------------------------------------------------------ #
    # iteration
    # ------------------------------------------------------------------ #
    def __iter__(self) -> Iterator[Any]:
        return iter(self._make_iter())

    def cardinality(self) -> int:
        """Number of elements, :data:`INFINITE` (endless) or :data:`UNKNOWN` (data-dependent)."""
        return self._cardinality

    def __len__(self) -> int:
        if self._cardinality < 0:
            raise TypeError("this pipeline's length is " + ("infinite" if self._cardinality == INFINITE
                                                           else "unknown (it depends on the data)"))
        return self._cardinality

    def as_numpy_iterator(self) -> Iterator[Any]:
        """Elements with every Tensor converted to a NumPy array."""
        for element in self:
            leaves, treedef = tree_flatten(element)
            yield tree_unflatten(treedef, [x.numpy() if isinstance(x, Tensor) else x for x in leaves])

    def _then(self, make_iter: Callable[[], Iterator[Any]], cardinality: int, name: str) -> "Pipeline":
        return Pipeline(make_iter, cardinality, name)

    def __repr__(self) -> str:
        card = {INFINITE: "infinite", UNKNOWN: "unknown"}.get(self._cardinality, self._cardinality)
        return f"<Pipeline {self._name} cardinality={card}>"

    # ------------------------------------------------------------------ #
    # element-wise transformations
    # ------------------------------------------------------------------ #
    def map(self, fn: Callable[..., Any], num_parallel_calls: Optional[int] = None,  # noqa: A003
            deterministic: bool = True) -> "Pipeline":
        """Apply ``fn`` to every element (tuples are unpacked into arguments).

        With ``num_parallel_calls`` (or :data:`AUTOTUNE`), up to that many elements are
        transformed at once on worker threads. Output order is the input order unless
        ``deterministic=False``, which yields each element as soon as it is ready.
        """
        workers = _workers(num_parallel_calls)
        if workers == 1:
            return self._then(lambda: (_call(fn, e) for e in self), self._cardinality, "map")
        return self._then(lambda: _parallel_map(iter(self), fn, workers, deterministic), self._cardinality, "map")

    def filter(self, predicate: Callable[..., Any]) -> "Pipeline":  # noqa: A003
        """Keep the elements for which ``predicate`` is true."""
        card = INFINITE if self._cardinality == INFINITE else UNKNOWN
        return self._then(lambda: (e for e in self if bool(_call(predicate, e))), card, "filter")

    def enumerate(self, start: int = 0) -> "Pipeline":  # noqa: A003
        """``(index, element)`` pairs."""
        return self._then(lambda: ((i, e) for i, e in enumerate(self, start)), self._cardinality, "enumerate")

    def apply(self, transformation: Callable[["Pipeline"], "Pipeline"]) -> "Pipeline":
        """``transformation(self)``: package a reusable chain of steps as one function."""
        out = transformation(self)
        if not isinstance(out, Pipeline):
            raise TypeError("apply() needs a function that returns a Pipeline")
        return out

    # ------------------------------------------------------------------ #
    # ordering, counting, sharding
    # ------------------------------------------------------------------ #
    def shuffle(self, buffer_size: int, seed: Optional[int] = None,
                reshuffle_each_iteration: bool = True) -> "Pipeline":
        """Shuffle with a buffer of ``buffer_size`` elements (a full shuffle when it holds the whole dataset).

        Each pass uses a new order unless ``reshuffle_each_iteration=False``. With a ``seed``,
        the sequence of orders is reproducible.
        """
        if buffer_size == AUTOTUNE:
            buffer_size = self._cardinality if self._cardinality > 0 else 10_000
        if buffer_size < 1:
            raise ValueError("buffer_size must be >= 1")
        passes = [0]
        fixed: list = []  # the order's seed, kept when reshuffle_each_iteration=False and no seed is given

        def gen() -> Iterator[Any]:
            if seed is not None:
                rng = np.random.default_rng([int(seed), passes[0] if reshuffle_each_iteration else 0])
            elif reshuffle_each_iteration:
                rng = np.random.default_rng(int(RNG.generator.integers(2 ** 63)))
            else:
                if not fixed:
                    fixed.append(int(RNG.generator.integers(2 ** 63)))
                rng = np.random.default_rng(fixed[0])
            passes[0] += 1
            return shuffle_buffer(iter(self), int(buffer_size), rng)

        return self._then(gen, self._cardinality, "shuffle")

    def repeat(self, count: Optional[int] = None) -> "Pipeline":
        """Run the pipeline ``count`` times back to back (``None``: forever)."""
        if count is not None and count < 0:
            count = None

        def gen() -> Iterator[Any]:
            i = 0
            while count is None or i < count:
                yielded = False
                for e in self:
                    yielded = True
                    yield e
                i += 1
                if not yielded and count is None:
                    return  # an empty pipeline repeated forever is still empty
        c = self._cardinality
        if count is None:
            card = 0 if c == 0 else INFINITE
        else:
            card = c * count if c >= 0 else c
        return self._then(gen, card, "repeat")

    def take(self, count: int) -> "Pipeline":
        """The first ``count`` elements (``-1``: all of them)."""
        if count < 0:
            return self
        import itertools

        c = self._cardinality
        card = count if c == INFINITE else (min(count, c) if c >= 0 else UNKNOWN)
        return self._then(lambda: itertools.islice(iter(self), count), card, "take")

    def skip(self, count: int) -> "Pipeline":
        """Everything after the first ``count`` elements."""
        import itertools

        card = self._cardinality if self._cardinality < 0 else max(0, self._cardinality - count)
        return self._then(lambda: itertools.islice(iter(self), count, None), card, "skip")

    def shard(self, num_shards: int, index: int) -> "Pipeline":
        """Every ``num_shards``-th element starting at ``index`` (one shard per worker or rank)."""
        if not 0 <= index < num_shards:
            raise ValueError("shard index must be in [0, num_shards)")
        import itertools

        card = self._cardinality
        if card >= 0:
            card = len(range(index, card, num_shards))
        return self._then(lambda: itertools.islice(iter(self), index, None, num_shards), card, "shard")

    def concatenate(self, other: "Pipeline") -> "Pipeline":
        """This pipeline's elements followed by ``other``'s."""
        import itertools

        a, b = self._cardinality, other._cardinality
        card = a + b if a >= 0 and b >= 0 else (INFINITE if INFINITE in (a, b) else UNKNOWN)
        return self._then(lambda: itertools.chain(iter(self), iter(other)), card, "concatenate")

    def interleave(self, fn: Callable[..., Any], cycle_length: int = 4, block_length: int = 1) -> "Pipeline":
        """Map each element to a pipeline (or iterable) and mix their elements round-robin.

        ``cycle_length`` inputs are open at a time, and ``block_length`` consecutive elements
        are taken from each before moving to the next. A typical use reads several files at once:
        ``Pipeline.from_tensor_slices(paths).interleave(read_file, cycle_length=4)``.
        """
        if cycle_length < 1 or block_length < 1:
            raise ValueError("cycle_length and block_length must be >= 1")
        return self._then(lambda: _interleave(iter(self), fn, cycle_length, block_length), UNKNOWN, "interleave")

    # ------------------------------------------------------------------ #
    # batching
    # ------------------------------------------------------------------ #
    def _batch_card(self, batch_size: int, drop_remainder: bool) -> int:
        c = self._cardinality
        if c < 0:
            return c
        return c // batch_size if drop_remainder else -(-c // batch_size)

    def batch(self, batch_size: int, drop_remainder: bool = False,
              collate_fn: Optional[Callable[[list], Any]] = None) -> "Pipeline":
        """Group ``batch_size`` consecutive elements and collate them (stack into Tensors)."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        card = self._batch_card(batch_size, drop_remainder)
        if collate_fn is None and self._slices is not None and all(
                isinstance(a, np.ndarray) and a.dtype.kind in "biuf" for a in self._slices[0]):
            arrays, treedef = self._slices  # straight from from_tensor_slices: slice whole batches

            def sliced() -> Iterator[Any]:
                n = _len0(arrays[0])
                stop = n - n % batch_size if drop_remainder else n
                for i in range(0, stop, batch_size):
                    yield tree_unflatten(treedef, [_collate_rows(a[i:i + batch_size]) for a in arrays])

            return self._then(sliced, card, "batch")
        collate = collate_fn or default_collate
        return self._then(lambda: (collate(b) for b in _chunks(iter(self), batch_size, drop_remainder)), card,
                          "batch")

    def padded_batch(self, batch_size: int, padded_shapes: Any = None, padding_values: Any = 0,
                     drop_remainder: bool = False) -> "Pipeline":
        """Batch items of different shapes by padding each component to the largest in the batch.

        ``padded_shapes`` (same structure as an element) fixes some sizes, with ``None`` for
        "largest in the batch". ``padding_values`` is a scalar or a structure of scalars.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        return self._then(lambda: (_pad_collate(b, padded_shapes, padding_values)
                                   for b in _chunks(iter(self), batch_size, drop_remainder)),
                          self._batch_card(batch_size, drop_remainder), "padded_batch")

    def ragged_batch(self, batch_size: int, drop_remainder: bool = False) -> "Pipeline":
        """Batch items of different lengths into :class:`~axyvora.ragged.RaggedTensor` components.

        Components whose items all have the same shape are stacked as usual.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        return self._then(lambda: (_ragged_collate(b) for b in _chunks(iter(self), batch_size, drop_remainder)),
                          self._batch_card(batch_size, drop_remainder), "ragged_batch")

    def unbatch(self) -> "Pipeline":
        """Split batched elements back into single items along the first dimension."""
        def gen() -> Iterator[Any]:
            for e in self:
                leaves, treedef = tree_flatten(e)
                n = _len0(leaves[0])
                for i in range(n):
                    yield tree_unflatten(treedef, [_slice(x, i) for x in leaves])
        return self._then(gen, UNKNOWN, "unbatch")

    # ------------------------------------------------------------------ #
    # performance
    # ------------------------------------------------------------------ #
    def prefetch(self, buffer_size: int = AUTOTUNE) -> "Pipeline":
        """Produce up to ``buffer_size`` elements ahead on a background thread."""
        size = 2 if buffer_size == AUTOTUNE else int(buffer_size)
        if size < 1:
            raise ValueError("buffer_size must be >= 1 or AUTOTUNE")
        return self._then(lambda: _prefetch(iter(self), size), self._cardinality, "prefetch")

    def cache(self, filename: Optional[str] = None) -> "Pipeline":
        """Keep the elements of the first complete pass and replay them on later passes.

        Without ``filename`` the elements stay in memory. With one, they are written to
        ``<filename>.cache/`` as ``.npz`` chunks (no pickle). Later passes, and later processes,
        read the files instead of rerunning the steps before ``cache()``. An interrupted first pass
        leaves no partial cache.
        """
        if filename is None:
            store: dict = {}

            def gen() -> Iterator[Any]:
                if "items" in store:
                    yield from store["items"]
                    return
                items = []
                for e in self:
                    items.append(e)
                    yield e
                store["items"] = items  # only a complete pass is cached
            return self._then(gen, self._cardinality, "cache")
        return self._then(lambda: _file_cache(iter(self), str(filename)), self._cardinality, "cache")


# --------------------------------------------------------------------------- #
# implementation helpers
# --------------------------------------------------------------------------- #
def _collate_rows(rows: np.ndarray) -> Tensor:
    """What :func:`default_collate` makes of these rows one by one, from a slice (always a copy)."""
    if rows.ndim > 1:
        return _make(np.array(rows, dtype=_dt.get_default_dtype() if rows.dtype == np.float64 else rows.dtype))
    kind = rows.dtype.kind  # 1-D: the elements were NumPy scalars
    if kind == "b":
        return _make(rows.astype(np.bool_))
    if kind in "iu":
        return _make(rows.astype(np.int64))
    return _make(rows.astype(_dt.get_default_dtype()))


def _chunks(it: Iterator[Any], n: int, drop_remainder: bool) -> Iterator[list]:
    buf: list = []
    for e in it:
        buf.append(e)
        if len(buf) == n:
            yield buf
            buf = []
    if buf and not drop_remainder:
        yield buf


def _parallel_map(it: Iterator[Any], fn: Callable[..., Any], workers: int, deterministic: bool) -> Iterator[Any]:
    ex = _cf.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="axyvora-map")
    pending: collections.deque = collections.deque()
    window = 2 * workers
    try:
        for e in it:
            pending.append(ex.submit(_call, fn, e))
            if len(pending) >= window:
                if deterministic:
                    yield pending.popleft().result()
                else:
                    done, _ = _cf.wait(pending, return_when=_cf.FIRST_COMPLETED)
                    first = next(f for f in pending if f in done)
                    pending.remove(first)
                    yield first.result()
        while pending:
            if deterministic:
                yield pending.popleft().result()
            else:
                done, _ = _cf.wait(pending, return_when=_cf.FIRST_COMPLETED)
                first = next(f for f in pending if f in done)
                pending.remove(first)
                yield first.result()
    finally:
        for f in pending:
            f.cancel()
        ex.shutdown(wait=False)


_END = object()


def _prefetch(it: Iterator[Any], size: int) -> Iterator[Any]:
    q: queue.Queue = queue.Queue(maxsize=size)
    stop = threading.Event()

    def produce() -> None:
        try:
            for e in it:
                while not stop.is_set():
                    try:
                        q.put((True, e), timeout=0.05)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    return
            q.put((True, _END))
        except BaseException as exc:  # handed to the consumer, raised there
            q.put((False, exc))

    worker = threading.Thread(target=produce, name="axyvora-prefetch", daemon=True)
    worker.start()
    try:
        while True:
            ok, value = q.get()
            if not ok:
                raise value
            if value is _END:
                return
            yield value
    finally:
        stop.set()
        while worker.is_alive():  # unblock a producer waiting on a full queue
            try:
                q.get_nowait()
            except queue.Empty:
                worker.join(timeout=0.05)


def _interleave(it: Iterator[Any], fn: Callable[..., Any], cycle: int, block: int) -> Iterator[Any]:
    active: list = []
    exhausted_source = False

    def refill() -> None:
        nonlocal exhausted_source
        while len(active) < cycle and not exhausted_source:
            try:
                e = next(it)
            except StopIteration:
                exhausted_source = True
                return
            active.append(iter(_call(fn, e)))

    refill()
    while active:
        i = 0
        while i < len(active):
            sub = active[i]
            finished = False
            for _ in range(block):
                try:
                    yield next(sub)
                except StopIteration:
                    finished = True
                    break
            if finished:
                active.pop(i)
                refill()  # a new input takes the free slot at the end of the cycle
            else:
                i += 1


def _as_array(x: Any) -> np.ndarray:
    return x.numpy() if isinstance(x, Tensor) else np.asarray(x)


def _structure(batch: list) -> tuple[list, TreeDef]:
    columns = None
    treedef = None
    for e in batch:
        leaves, td = tree_flatten(e)
        if treedef is None:
            treedef, columns = td, [[] for _ in leaves]
        elif td != treedef:
            raise ValueError("every element in a batch needs the same structure")
        for col, leaf in zip(columns, leaves):
            col.append(leaf)
    return columns or [], treedef


def _pad_collate(batch: list, padded_shapes: Any, padding_values: Any) -> Any:
    from .dataset import _as_batch_tensor

    columns, treedef = _structure(batch)
    shapes = tree_flatten(padded_shapes, is_leaf=lambda x: isinstance(x, (tuple, list)) and
                          all(d is None or isinstance(d, (int, np.integer)) for d in x))[0] \
        if padded_shapes is not None else [None] * len(columns)
    values = tree_flatten(padding_values)[0] if not np.isscalar(padding_values) else [padding_values] * len(columns)
    if len(shapes) != len(columns) or len(values) != len(columns):
        raise ValueError("padded_shapes / padding_values must match the structure of an element")
    out = []
    for col, shape, pad in zip(columns, shapes, values):
        arrays = [_as_array(x) for x in col]
        if arrays[0].dtype.kind in "USO":
            out.append([x.tolist() if isinstance(x, np.ndarray) else x for x in col])
            continue
        ndim = arrays[0].ndim
        if any(a.ndim != ndim for a in arrays):
            raise ValueError("items of one component need the same number of dimensions to be padded")
        target = [max(a.shape[d] for a in arrays) for d in range(ndim)]
        if shape is not None:
            if len(shape) != ndim:
                raise ValueError(f"padded shape {tuple(shape)} has the wrong rank for items with {ndim} dimensions")
            for d, s in enumerate(shape):
                if s is not None:
                    if s < target[d]:
                        raise ValueError(f"an item of size {target[d]} does not fit the padded size {s}")
                    target[d] = int(s)
        dtype = np.result_type(*arrays)
        buf = np.full((len(arrays),) + tuple(target), pad, dtype=dtype)
        for i, a in enumerate(arrays):
            buf[(i,) + tuple(slice(0, s) for s in a.shape)] = a
        out.append(_as_batch_tensor(buf))
    return tree_unflatten(treedef, out)


def _ragged_collate(batch: list) -> Any:
    from ..ragged import from_rows
    from .dataset import _as_batch_tensor

    columns, treedef = _structure(batch)
    out = []
    for col in columns:
        arrays = [_as_array(x) for x in col]
        if arrays[0].dtype.kind in "USO":
            out.append(list(col))
        elif all(a.shape == arrays[0].shape for a in arrays):
            out.append(_as_batch_tensor(np.stack(arrays)))
        else:
            if any(a.ndim == 0 for a in arrays):
                raise ValueError("ragged_batch needs items with at least one dimension")
            rows = [a.astype(_dt.get_default_dtype()) if a.dtype == np.float64 else a for a in arrays]
            out.append(from_rows(rows))
    return tree_unflatten(treedef, out)


# -- file cache ---------------------------------------------------------------- #
_CHUNK = 256


def _encode(td: TreeDef) -> Any:
    if td.kind == "*":
        return "*"
    if td.kind is None:
        return None
    kids = [_encode(c) for c in td.children]
    if td.kind is dict or td.kind is collections.OrderedDict:
        if not all(isinstance(k, str) for k in td.aux):
            raise TypeError("cache(filename) needs dict elements with string keys")
        return {"dict": list(td.aux), "c": kids}
    if td.kind is list:
        return {"list": kids}
    if isinstance(td.kind, type) and issubclass(td.kind, tuple):
        return {"tuple": kids}
    raise TypeError(f"cache(filename) cannot store elements containing {td.kind}")


def _decode(obj: Any) -> TreeDef:
    from ..tree import LEAF, NONE

    if obj == "*":
        return LEAF
    if obj is None:
        return NONE
    if "dict" in obj:
        return TreeDef(dict, tuple(obj["dict"]), tuple(_decode(c) for c in obj["c"]))
    if "list" in obj:
        return TreeDef(list, None, tuple(_decode(c) for c in obj["list"]))
    return TreeDef(tuple, None, tuple(_decode(c) for c in obj["tuple"]))


def _leaf_kind(x: Any) -> str:
    if isinstance(x, Tensor):
        return "tensor"
    if isinstance(x, np.ndarray):
        return "array"
    if isinstance(x, (bool, np.bool_)):
        return "bool"
    if isinstance(x, (int, np.integer)):
        return "int" if isinstance(x, int) else "np"
    if isinstance(x, (float, np.floating)):
        return "float" if isinstance(x, float) else "np"
    if isinstance(x, str):
        return "str"
    raise TypeError(f"cache(filename) can store arrays, Tensors, numbers and strings, not {type(x).__name__}")


def _restore(kind: str, a: np.ndarray) -> Any:
    if kind == "tensor":
        from .._tensor import _make

        return _make(a)
    if kind == "array":
        return a
    if kind == "np":
        return a[()]
    return {"bool": bool, "int": int, "float": float, "str": str}[kind](a[()])


def _file_cache(it: Iterator[Any], filename: str) -> Iterator[Any]:
    root = filename + ".cache"
    manifest = os.path.join(root, "manifest.json")
    if os.path.isfile(manifest):
        with open(manifest, encoding="utf-8") as f:
            meta = json.load(f)
        for c in range(meta["chunks"]):
            with np.load(os.path.join(root, f"chunk-{c:06d}.npz"), allow_pickle=False) as z:
                for i in range(int(z["count"])):
                    td = _decode(json.loads(str(z[f"s{i}"])))
                    kinds = str(z[f"k{i}"]).split(",") if str(z[f"k{i}"]) else []
                    yield tree_unflatten(td, [_restore(k, z[f"e{i}_{j}"]) for j, k in enumerate(kinds)])
        return
    tmp = f"{root}.tmp-{os.getpid()}-{threading.get_ident()}"
    os.makedirs(tmp, exist_ok=True)
    chunk: dict = {}
    count = chunks = 0

    def flush() -> None:
        nonlocal chunk, count, chunks
        chunk["count"] = np.asarray(count)
        np.savez(os.path.join(tmp, f"chunk-{chunks:06d}.npz"), **chunk)
        chunks += 1
        chunk, count = {}, 0

    complete = False
    try:
        for e in it:
            leaves, td = tree_flatten(e)
            kinds = [_leaf_kind(x) for x in leaves]
            chunk[f"s{count}"] = np.asarray(json.dumps(_encode(td)))
            chunk[f"k{count}"] = np.asarray(",".join(kinds))
            for j, x in enumerate(leaves):
                chunk[f"e{count}_{j}"] = x.numpy() if isinstance(x, Tensor) else np.asarray(x)
            count += 1
            yield e
            if count == _CHUNK:
                flush()
        if count:
            flush()
        with open(os.path.join(tmp, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump({"chunks": chunks, "format": 1}, f)
        complete = True
    finally:
        if complete and not os.path.isdir(root):
            os.replace(tmp, root)
        else:
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)

