"""Pipeline parallelism over an Axyvora process group: GPipe and 1F1B schedules.

An ``nn.Sequential`` is cut into consecutive *stages*, one per rank, and each batch into
*micro-batches* that flow through the stages. While rank 1 runs micro-batch 0, rank 0 already
runs micro-batch 1, so every rank holds and computes only its own share of the layers::

    from axyvora.distributed import pipeline_parallel as pp

    def worker():                                    # ax.distributed.launch(worker, nprocs=4)
        ax.manual_seed(0)                            # same model on every rank
        pipe = pp.parallelize(build_model(), micro_batches=8, loss_fn=F.cross_entropy)
        opt = ax.optim.AdamW(pipe.parameters(), lr=1e-3)     # this stage's parameters
        for x, y in batches:
            loss = pipe.train_step(x, y, optimizer=opt)      # the batch loss, on every rank

Schedules:

* ``"1f1b"`` (the default; PipeDream-Flush): after a warm-up, each stage alternates one forward
  and one backward micro-batch, so stage ``s`` of ``n`` keeps at most ``n - s`` micro-batches of
  activations alive;
* ``"gpipe"``: all forward passes, then all backward passes; every stage keeps the activations
  of all ``micro_batches`` alive.

Both compute the gradients of one full-batch step on a single process: each micro-batch's loss
is weighted by its share of the batch, which is exact for mean-reduced losses, also when the
batch does not divide evenly. A stage idles for ``(n - 1) / (micro_batches + n - 1)`` of a step
(the pipeline "bubble"), so use several micro-batches per stage.

Activations go forward and their gradients backward between neighbouring ranks over the process
group's TCP connections. Sends run on background threads, so communication overlaps compute and
the schedules cannot deadlock on full socket buffers. Limits:

* one pipeline spans the whole process group (no data parallelism across pipelines);
* the tensor between two stages is a single tensor;
* BatchNorm sees micro-batches, as with gradient accumulation;
* a stage waits for its neighbours at most the group's ``timeout``.
"""

from __future__ import annotations

import math
import queue
import socket
import struct
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Iterator, Optional, Sequence, Union

import numpy as np

from .._state import set_grad_enabled
from .._tensor import Tensor, _make

__all__ = ["PipelineParallel", "parallelize", "partition"]

_META = struct.Struct("!BB")  # length of the dtype string, number of dimensions
_NO_GRAD = np.zeros(0, np.float32)  # sent back when a stage input received no gradient


def _error(msg: str) -> Exception:
    from . import DistributedError

    return DistributedError(msg)


# --------------------------------------------------------------------------- #
# point-to-point transport: arrays without pickling or intermediate copies
# --------------------------------------------------------------------------- #
def _send_array(sock: socket.socket, arr: np.ndarray) -> None:
    arr = np.asarray(arr)
    if not arr.flags.c_contiguous:  # (np.ascontiguousarray would also turn 0-d arrays into 1-d ones)
        arr = np.ascontiguousarray(arr)
    dt = arr.dtype.str.encode()
    sock.sendall(_META.pack(len(dt), arr.ndim) + dt + struct.pack(f"!{arr.ndim}q", *arr.shape))
    if arr.nbytes:
        sock.sendall(memoryview(arr.reshape(-1)).cast("B"))


def _recv_into(sock: socket.socket, view: memoryview) -> None:
    while view.nbytes:
        n = sock.recv_into(view)
        if n == 0:
            raise _error("peer closed the connection (it may have exited)")
        view = view[n:]


def _recv_array(sock: socket.socket) -> np.ndarray:
    head = bytearray(_META.size)
    _recv_into(sock, memoryview(head))
    dlen, ndim = _META.unpack(head)
    rest = bytearray(dlen + 8 * ndim)
    _recv_into(sock, memoryview(rest))
    arr = np.empty(struct.unpack(f"!{ndim}q", bytes(rest[dlen:])), np.dtype(bytes(rest[:dlen]).decode()))
    if arr.nbytes:
        _recv_into(sock, memoryview(arr.reshape(-1)).cast("B"))
    return arr


class _Sender:
    """Sends arrays on one socket from a background thread, in the order they were queued."""

    def __init__(self, sock: socket.socket, name: str) -> None:
        self.sock = sock
        self.queue: queue.Queue = queue.Queue()
        self.error: Optional[BaseException] = None
        self.sent_bytes = 0
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            arr = self.queue.get()
            try:
                if arr is None:
                    return
                if self.error is None:
                    _send_array(self.sock, arr)
                    self.sent_bytes += arr.nbytes
            except BaseException as e:  # noqa: BLE001 - reported on the training thread by put()/flush()
                self.error = e
            finally:
                self.queue.task_done()

    def _check(self) -> None:
        if self.error is not None:
            raise _error(f"sending to a neighbouring stage failed: {self.error}")

    def put(self, arr: np.ndarray) -> None:
        self._check()
        self.queue.put(arr)

    def flush(self) -> None:
        """Wait until everything queued is sent (the socket's timeout bounds each send)."""
        self.queue.join()
        self._check()

    def close(self) -> None:
        self.queue.put(None)
        self.thread.join(5)


# --------------------------------------------------------------------------- #
# partitioning
# --------------------------------------------------------------------------- #
def _layer_times(model: Any, example_input: Any, repeat: int = 3) -> list:
    """Forward + backward seconds of each layer on the activations ``example_input`` produces."""
    params = list(model.parameters())
    saved = {id(p): p.grad for p in params}
    x = example_input if isinstance(example_input, Tensor) else _make(np.asarray(example_input))
    costs = []
    try:
        for layer in model:
            best = math.inf
            y = None
            for _ in range(max(1, repeat)):
                inp = _make(x.data, requires_grad=x.data.dtype.kind in "fc")
                t0 = time.perf_counter()
                with set_grad_enabled(True):
                    y = layer(inp)
                if y.requires_grad:
                    y.backward(_make(np.ones_like(y.data)))
                best = min(best, time.perf_counter() - t0)
            costs.append(best)
            x = _make(y.data)
    finally:
        for p in params:
            p.grad = saved[id(p)]
    return costs


def _balanced_sizes(costs: Sequence[float], n: int) -> list:
    """Split ``costs`` into ``n`` contiguous non-empty blocks with the smallest maximum block sum."""
    c = np.asarray(costs, dtype=np.float64)
    size = len(c)
    pre = np.concatenate([[0.0], np.cumsum(c)])
    best = np.full((n + 1, size + 1), np.inf)
    cut = np.zeros((n + 1, size + 1), dtype=np.int64)
    best[0, 0] = 0.0
    for k in range(1, n + 1):
        for i in range(k, size - (n - k) + 1):  # leave at least one layer for each later stage
            j = np.arange(k - 1, i)  # the k-th block is layers j .. i-1
            cand = np.maximum(best[k - 1, j], pre[i] - pre[j])
            t = int(np.argmin(cand))
            best[k, i], cut[k, i] = cand[t], j[t]
    sizes, i = [], size
    for k in range(n, 0, -1):
        j = int(cut[k, i])
        sizes.append(i - j)
        i = j
    return sizes[::-1]


def partition(model: Any, num_stages: int, balance: Union[str, Sequence[int]] = "params",
              example_input: Any = None) -> list:
    """Cut an ``nn.Sequential`` into ``num_stages`` consecutive ``nn.Sequential`` stages.

    ``balance``:

    * ``"params"`` (default): about the same number of parameters per stage;
    * ``"time"``: about the same forward + backward time per stage, measured layer by layer on
      ``example_input`` (a batch the size of one micro-batch);
    * a list of layer counts, e.g. ``[3, 2, 2, 1]``.

    The stages share the model's layers, and their parameter names are the model's own
    (``"4.weight"``), so a stage's ``state_dict`` is a slice of the model's.
    """
    from ..nn.modules.module import Sequential

    if not isinstance(model, Sequential):
        raise TypeError(f"pipeline parallelism splits an nn.Sequential into stages, not {type(model).__name__}")
    n, size = int(num_stages), len(model)
    if not 1 <= n <= size:
        raise ValueError(f"cannot split {size} layers into {n} stages: each stage needs at least one layer")
    if isinstance(balance, str):
        if balance == "params":
            costs = [sum(p.numel() for p in layer.parameters()) for layer in model]
        elif balance == "time":
            if example_input is None:
                raise ValueError('balance="time" measures the layers: pass example_input')
            costs = _layer_times(model, example_input)
        else:
            raise ValueError(f'balance must be "params", "time" or a list of layer counts, not {balance!r}')
        sizes = _balanced_sizes(costs, n)
    else:
        sizes = [int(b) for b in balance]
        if len(sizes) != n or sum(sizes) != size or min(sizes) < 1:
            raise ValueError(f"balance {list(balance)} must give {n} positive layer counts that add up to {size}")
    items = list(model._modules.items())
    bounds = np.cumsum([0] + sizes).tolist()
    return [Sequential(OrderedDict(items[a:b])) for a, b in zip(bounds[:-1], bounds[1:])]


# --------------------------------------------------------------------------- #
# the pipeline
# --------------------------------------------------------------------------- #
def _host(a: Any) -> np.ndarray:
    from ..backend import to_device

    return np.asarray(to_device(a.data if isinstance(a, Tensor) else a, "cpu"))


def _split(a: Any, m: int, what: str) -> list:
    if a is None:
        raise ValueError(f"this stage needs the {what}")
    arr = _host(a)
    if arr.ndim == 0 or len(arr) < m:
        raise ValueError(f"a batch of {0 if arr.ndim == 0 else len(arr)} {what} cannot be split into "
                         f"{m} micro-batches")
    return np.array_split(arr, m)


class PipelineParallel:
    """This rank's stage of a pipeline: rank ``r`` of ``n`` runs stage ``r``.

    ``stage``: the layers this rank runs (see :func:`partition`; :func:`parallelize` does both).
    ``micro_batches``: how many pieces each batch is cut into. ``loss_fn(output, target)``: a
    mean-reduced loss, needed on the last stage. ``schedule``: ``"1f1b"`` or ``"gpipe"``.

    Every rank calls :meth:`train_step` (or :meth:`predict`) with the same batch. The first stage
    reads the inputs, the last stage the targets, and the others may pass ``None``. Without a
    process group (or with one rank) the pipeline is a single stage that accumulates gradients
    over micro-batches. ``last_stats`` describes the latest step.
    """

    def __init__(self, stage: Any, *, micro_batches: int, loss_fn: Optional[Callable[..., Any]] = None,
                 schedule: str = "1f1b") -> None:
        from . import _GROUP

        if schedule not in ("1f1b", "gpipe"):
            raise ValueError(f'schedule must be "1f1b" or "gpipe", not {schedule!r}')
        if int(micro_batches) < 1:
            raise ValueError("micro_batches must be at least 1")
        self.module = stage
        self.micro_batches = int(micro_batches)
        self.loss_fn = loss_fn
        self.schedule = schedule
        self._group = _GROUP
        self.stage_id = _GROUP.rank if _GROUP is not None else 0
        self.num_stages = _GROUP.world if _GROUP is not None else 1
        self._next: Optional[_Sender] = None
        self._prev: Optional[_Sender] = None
        if self.num_stages > 1:
            if self.stage_id < self.num_stages - 1:
                self._next = _Sender(_GROUP.next, f"axyvora-pipeline-{self.stage_id}-next")
            if self.stage_id > 0:
                self._prev = _Sender(_GROUP.prev, f"axyvora-pipeline-{self.stage_id}-prev")
        self._broken = False
        self._device: Any = None
        self._wait = 0.0
        self.last_stats: dict = {}

    # ---- module-like helpers ---- #
    def parameters(self) -> Iterator[Any]:
        return self.module.parameters()

    def named_parameters(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
        return self.module.named_parameters(*args, **kwargs)

    def state_dict(self, *args: Any, **kwargs: Any) -> Any:
        return self.module.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict: Any, strict: bool = True) -> Any:
        """Load this stage's entries of a whole-model state dict (other stages' keys are skipped)."""
        own = set(self.module.state_dict())
        return self.module.load_state_dict({k: v for k, v in state_dict.items() if k in own}, strict=strict)

    def train(self, mode: bool = True) -> "PipelineParallel":
        self.module.train(mode)
        return self

    def eval(self) -> "PipelineParallel":
        return self.train(False)

    def close(self) -> None:
        """Stop the sender threads (they are daemons; this is optional)."""
        for s in (self._next, self._prev):
            if s is not None:
                s.close()

    def __repr__(self) -> str:
        stage = type(self.module).__name__ + (f" of {len(self.module)} layers" if hasattr(self.module, "__len__")
                                               else "")
        return (f"PipelineParallel(stage {self.stage_id} of {self.num_stages}: {stage}, "
                f"micro_batches={self.micro_batches}, schedule={self.schedule!r})")

    # ---- communication ---- #
    def _recv(self, sock: socket.socket, what: str) -> np.ndarray:
        t0 = time.perf_counter()
        try:
            arr = _recv_array(sock)
        except socket.timeout:
            raise _error(f"pipeline stage {self.stage_id}: no {what} within {self._group.timeout} s "
                         "(a neighbouring stage may have failed)") from None
        except OSError as e:
            raise _error(f"pipeline stage {self.stage_id}: {e}") from None
        self._wait += time.perf_counter() - t0
        return arr

    def _to_stage(self, arr: np.ndarray) -> Any:
        dev = self._device
        if dev is None or dev.type == "cpu":
            return arr
        from ..backend import to_device

        return to_device(arr, dev)

    # ---- the schedule ---- #
    def _run(self, x: Any, target: Any, train: bool) -> Any:
        if self._broken:
            raise _error("this pipeline failed during an earlier step and its neighbours are out of step; "
                         "restart the process group")
        n, s, m = self.num_stages, self.stage_id, self.micro_batches
        first, last = s == 0, s == n - 1
        if train and last and self.loss_fn is None:
            raise ValueError("the last stage computes the loss: pass loss_fn")
        xs = _split(x, m, "inputs") if first else None
        ts = _split(target, m, "targets") if (train and last) else None
        batch = sum(len(t) for t in ts) if ts is not None else 0
        self._wait = 0.0
        self._device = next((p.device for p in self.module.parameters()), None)
        senders = [sd for sd in (self._next, self._prev) if sd is not None]
        sent_before = sum(sd.sent_bytes for sd in senders)
        st = {"compute": 0.0, "loss": 0.0, "peak": 0}
        saved: dict = {}
        outputs: list = []
        t_step = time.perf_counter()

        def forward(i: int) -> None:
            if first:
                inp = _make(self._to_stage(xs[i]))
            else:
                a = self._recv(self._group.prev, f"activations for micro-batch {i}")
                inp = _make(self._to_stage(a), requires_grad=train and a.dtype.kind in "fc")
            t0 = time.perf_counter()
            with set_grad_enabled(train):
                y = self.module(inp)
            if not isinstance(y, Tensor):
                raise TypeError(f"a pipeline stage must return one Tensor, not {type(y).__name__}")
            if last and train:
                tgt = ts[i]
                if y.shape[0] != len(tgt):
                    raise ValueError(f"micro-batch {i}: {y.shape[0]} outputs but {len(tgt)} targets "
                                     "(inputs and targets must have the same length)")
                with set_grad_enabled(True):
                    loss = self.loss_fn(y, _make(self._to_stage(tgt)))
                weight = len(tgt) / batch
                st["loss"] += weight * float(loss.item())
                saved[i] = (inp, loss * weight)
            elif last:
                outputs.append(_host(y))
            else:
                self._next.put(_host(y))
                if train:
                    saved[i] = (inp, y)
            st["compute"] += time.perf_counter() - t0
            st["peak"] = max(st["peak"], len(saved))

        def backward(i: int) -> None:
            inp, y = saved.pop(i)
            grad = None
            if not last:
                grad = self._recv(self._group.next, f"the gradient of micro-batch {i}")
            t0 = time.perf_counter()
            if y.requires_grad and (grad is None or grad.size):
                y.backward(None if grad is None else _make(self._to_stage(grad)))
            st["compute"] += time.perf_counter() - t0
            if not first:
                g = inp.grad if inp.requires_grad else None
                self._prev.put(_NO_GRAD if g is None else _host(g))

        try:
            if not train:
                for i in range(m):
                    forward(i)
            elif self.schedule == "gpipe":
                for i in range(m):
                    forward(i)
                for i in reversed(range(m)):
                    backward(i)
            else:  # 1F1B: warm up, then one forward and one backward at a time, then drain
                warm = min(n - s - 1, m)
                for i in range(warm):
                    forward(i)
                for i in range(m - warm):
                    forward(warm + i)
                    backward(i)
                for i in range(m - warm, m):
                    backward(i)
            for sender in senders:
                sender.flush()
            loss = st["loss"]
            if train and n > 1:
                from . import broadcast

                loss = float(broadcast(np.array([loss], np.float64), src=n - 1)[0])
        except BaseException:
            self._broken = n > 1  # the neighbours' streams no longer line up with this rank's
            raise
        step = time.perf_counter() - t_step
        self.last_stats = {
            "step_s": step, "compute_s": st["compute"], "wait_s": self._wait,
            "peak_live_micro_batches": st["peak"],
            "bubble_fraction_theory": (n - 1) / (m + n - 1),
            "sent_bytes": sum(sd.sent_bytes for sd in senders) - sent_before,
        }
        if train:
            return loss
        return _make(np.concatenate(outputs)) if last else None

    def train_step(self, x: Any = None, target: Any = None, optimizer: Any = None) -> float:
        """Forward and backward passes over all micro-batches; returns the batch loss on every rank.

        Gradients accumulate into this stage's parameters. With ``optimizer``, the step zeroes the
        gradients first and calls ``optimizer.step()`` after the backward pass. Without it, the
        gradients are left for you (for :meth:`clip_grad_norm_`, then ``optimizer.step()``).
        """
        if optimizer is not None:
            optimizer.zero_grad()
        loss = self._run(x, target, train=True)
        if optimizer is not None:
            optimizer.step()
        return loss

    def predict(self, x: Any = None) -> Optional[Tensor]:
        """Forward passes only (gradients off); the outputs on the last stage, ``None`` elsewhere."""
        return self._run(x, None, train=False)

    def clip_grad_norm_(self, max_norm: float, norm_type: float = 2.0) -> float:
        """Scale every stage's gradients so the norm over the whole model is at most ``max_norm``.

        A collective: every rank calls it after :meth:`train_step`. Returns the norm before clipping.
        """
        grads = [p.grad for p in self.module.parameters() if p.grad is not None]
        inf = math.isinf(norm_type)
        if inf:
            local = max((float(np.max(np.abs(_host(g)))) for g in grads if g.data.size), default=0.0)
        else:
            local = sum(float(np.sum(np.abs(_host(g).astype(np.float64)) ** norm_type)) for g in grads)
        if self.num_stages > 1:
            from . import all_reduce

            local = float(all_reduce(np.array([local], np.float64), op="max" if inf else "sum")[0])
        total = local if inf else local ** (1.0 / norm_type)
        coef = max_norm / (total + 1e-6)
        if coef < 1.0:
            for g in grads:
                g.data = g.data * coef
        return total


def parallelize(model: Any, *, micro_batches: int, loss_fn: Optional[Callable[..., Any]] = None,
                schedule: str = "1f1b", balance: Union[str, Sequence[int]] = "params",
                example_input: Any = None) -> PipelineParallel:
    """Split ``model`` with :func:`partition` and keep this rank's stage as a :class:`PipelineParallel`.

    Every rank builds the same model (same seed or checkpoint) and calls this. Rank 0 decides the
    split and sends it to the others, so a timed balance cannot differ between ranks. To avoid
    building the whole model on every rank, build only this rank's layers and use
    :class:`PipelineParallel` directly.
    """
    from . import all_gather, broadcast, get_rank, get_world_size, is_initialized

    world = get_world_size()
    sizes = None
    if not isinstance(balance, str):
        sizes = [int(b) for b in balance]
    elif get_rank() == 0:  # rank 0 decides; a timed balance could differ between ranks
        sizes = [len(s) for s in partition(model, world, balance, example_input)]
    if is_initialized() and world > 1:
        shape = np.array([len(model), sum(p.numel() for p in model.parameters())], np.int64)
        if any(not np.array_equal(o, shape) for o in all_gather(shape)):
            raise ValueError("the ranks built different models: every rank must build the same nn.Sequential")
        sizes = broadcast(np.array(sizes if sizes is not None else [0] * world, np.int64), src=0).tolist()
    stages = partition(model, world, sizes)
    return PipelineParallel(stages[get_rank()], micro_batches=micro_batches, loss_fn=loss_fn, schedule=schedule)
