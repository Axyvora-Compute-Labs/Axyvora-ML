"""Multi-process data-parallel training (``ax.distributed``), standard library only.

* :func:`init_process_group` — ranks rendezvous over TCP at ``MASTER_ADDR:MASTER_PORT``
  and connect in a ring;
* collectives — :func:`all_reduce` (**ring all-reduce**: reduce-scatter + all-gather,
  bandwidth-optimal), :func:`broadcast`, :func:`all_gather`, :func:`barrier`;
* :class:`DistributedDataParallel` — broadcasts rank 0's parameters at start and
  averages gradients across ranks with one bucketed all-reduce per step;
* :class:`DistributedSampler` — disjoint, equally sized index shards per rank;
* :func:`launch` — run a function in ``nprocs`` processes on one machine with the
  environment set, propagate the first failure (other workers are terminated) and
  optionally restart the group (``max_restarts``); no worker outlives the call, or the
  process that made it;
* :func:`save_sharded` / :func:`load_sharded` — sharded checkpoints, one file per rank,
  reshardable to a different number of ranks (:mod:`axyvora.distributed.checkpoint`);
* model parallelism: :mod:`axyvora.distributed.tensor_parallel` (Megatron-style layers) and
  :mod:`axyvora.distributed.pipeline_parallel` (GPipe and 1F1B pipelines over the ranks).

Every rank must make the same collective calls in the same order, with equal shapes and
dtypes; a rank that finds its neighbour in another call raises :class:`DistributedError`.
Collectives time out (``timeout`` seconds) instead of hanging when a peer dies. After a
failed collective the ranks no longer know what the others have received, so the group
cannot be used again: later calls raise until the group is formed anew.
Tensors on a GPU are moved to host memory for communication (no NCCL); the
transport is TCP, so this scales across processes on one machine or a small
cluster, not to large GPU clusters.
"""

from __future__ import annotations

import contextlib
import json
import math
import multiprocessing
import os
import signal
import socket
import struct
import threading
import time
import traceback
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

from .._tensor import Tensor, _make

__all__ = ["DistributedError", "init_process_group", "destroy_process_group", "is_initialized", "get_rank",
           "get_world_size", "all_reduce", "broadcast", "all_gather", "barrier", "DistributedDataParallel",
           "DistributedSampler", "launch", "save_on_rank0", "save_sharded", "load_sharded", "latest_checkpoint",
           "sharding_spec"]


class DistributedError(RuntimeError):
    """Communication failure (peer exited, timeout, protocol error)."""

    peer_lost = False  # the connection to a neighbour broke: that rank failed first, this is a consequence


def _peer_lost(message: str) -> DistributedError:
    e = DistributedError(message)
    e.peer_lost = True
    return e


_GROUP: Optional["_Group"] = None
_HDR = struct.Struct("!Q")
_LOOPBACK = ("127.0.0.1", "localhost")


def _send(sock: socket.socket, data: bytes) -> None:
    sock.sendall(_HDR.pack(len(data)) + data)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise _peer_lost("peer closed the connection (it may have exited)")
        buf += chunk
    return bytes(buf)


def _recv(sock: socket.socket, limit: Optional[int] = None) -> bytes:
    (n,) = _HDR.unpack(_recv_exact(sock, _HDR.size))
    if limit is not None and n > limit:
        raise DistributedError("not a message of this protocol")
    return _recv_exact(sock, n)


def _arr_bytes(a: np.ndarray, call: str) -> bytes:
    """``a`` in C order, with its dtype and shape and the collective ``call`` it belongs to."""
    head = f"{a.dtype.str};{','.join(map(str, a.shape))};{call}".encode()  # ';' (dtype strings may contain '|')
    return struct.pack("!H", len(head)) + head + a.tobytes()


def _bytes_arr(b: bytes) -> tuple[np.ndarray, str]:
    (hl,) = struct.unpack("!H", b[:2])
    dt, shape, call = b[2:2 + hl].decode().split(";", 2)
    shp = tuple(int(s) for s in shape.split(",") if s)
    return np.frombuffer(b[2 + hl:], dtype=np.dtype(dt)).reshape(shp).copy(), call


class _Group:
    """This rank's connections in the ring. ``listener``: rank 0's listening socket, if the caller made it."""

    def __init__(self, rank: int, world: int, addr: str, port: int, timeout: float,
                 listener: Optional[socket.socket] = None, join_timeout: Optional[float] = None) -> None:
        self.rank, self.world, self.timeout = rank, world, timeout
        self.next = self.prev = None
        self.failure: Optional[str] = None
        if world == 1:
            return
        self._deadline = time.monotonic() + (timeout if join_timeout is None else join_timeout)
        if listener is None:
            # Other ranks take a free port; on one machine they need not be reachable from the network.
            host = addr if rank == 0 or addr in _LOOPBACK else ""
            try:
                listener = socket.create_server((host, port if rank == 0 else 0), backlog=max(world, 16))
            except OSError as e:
                raise DistributedError(f"rank {rank} cannot listen on {host or '*'}:{port if rank == 0 else 0}: "
                                       f"{e.strerror or e}") from None
        try:
            table = self._meet_ranks(listener, addr) if rank == 0 else self._meet_rank0(listener, addr, port)
            nxt = (rank + 1) % world
            self.next = self._connect(table[nxt], f"rank {nxt}")
            _send(self.next, json.dumps(rank).encode())
            self.prev = self._accept_prev(listener)
        except BaseException as e:
            self.close()
            if isinstance(e, OSError):
                raise _peer_lost(f"rank {rank}: lost a connection while the ranks were joining: {e}") from None
            raise
        finally:
            listener.close()

    def _left(self) -> float:
        return max(self._deadline - time.monotonic(), 0.05)

    def _hello(self, conn: socket.socket) -> Any:
        """A new connection's first message; ``None`` if something other than a rank connected."""
        try:
            conn.settimeout(min(self._left(), 5.0))
            return json.loads(_recv(conn, limit=4096))
        except (OSError, ValueError, DistributedError):  # e.g. a port scanner or a health check
            conn.close()
            return None

    def _accept(self, listener: socket.socket) -> tuple[socket.socket, str, Any]:
        """The next connection that introduces itself: ``(socket, its address, its hello)``."""
        while time.monotonic() < self._deadline:
            listener.settimeout(self._left())
            conn, peer = listener.accept()
            hello = self._hello(conn)
            if hello is not None:
                return conn, peer[0], hello
        raise socket.timeout

    def _meet_ranks(self, listener: socket.socket, addr: str) -> list:
        """Rank 0: learn where every rank listens, then tell all of them."""
        table: dict[int, tuple] = {0: (addr, listener.getsockname()[1])}
        conns: list = []
        try:
            while len(table) < self.world:
                try:
                    conn, host, hello = self._accept(listener)
                except socket.timeout:
                    missing = [r for r in range(self.world) if r not in table]
                    raise DistributedError(f"rendezvous timed out: {len(table)}/{self.world} ranks joined; missing "
                                           f"ranks: {missing}") from None
                conns.append(conn)
                if not (isinstance(hello, list) and len(hello) == 3):
                    continue
                r, world, port = hello
                if world != self.world or r in table:
                    raise DistributedError(f"rank {r} joined twice: every process needs its own rank" if r in table else
                                           f"rank {r} expects {world} ranks, but rank 0 expects {self.world}")
                table[r] = (host, port)  # the address it reached rank 0 from, so the others can reach it too
            ring = [table[r] for r in range(self.world)]
            for conn in conns:
                _send(conn, json.dumps(ring).encode())
            return ring
        finally:
            for conn in conns:
                conn.close()

    def _meet_rank0(self, listener: socket.socket, addr: str, port: int) -> list:
        conn = self._connect((addr, port), "rank 0")
        try:
            _send(conn, json.dumps([self.rank, self.world, listener.getsockname()[1]]).encode())
            conn.settimeout(self._left())
            return json.loads(_recv(conn))
        except (OSError, DistributedError) as e:
            raise _peer_lost(f"rank {self.rank}: rank 0 at {addr}:{port} did not complete the "
                             f"rendezvous: {e}") from None
        finally:
            conn.close()

    def _connect(self, address: Sequence, who: str) -> socket.socket:
        while True:
            try:
                s = socket.create_connection(tuple(address), timeout=self._left())
                s.settimeout(self.timeout)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                return s
            except OSError as e:
                if time.monotonic() > self._deadline:
                    raise DistributedError(f"rank {self.rank} could not connect to {who} at "
                                           f"{address[0]}:{address[1]}: {e}") from None
                time.sleep(0.05)

    def _accept_prev(self, listener: socket.socket) -> socket.socket:
        prev = (self.rank - 1) % self.world
        while True:
            try:
                s, _, hello = self._accept(listener)
            except socket.timeout:
                raise DistributedError(f"rank {self.rank}: timed out waiting for rank {prev} to connect") from None
            if hello == prev:
                s.settimeout(self.timeout)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                return s
            s.close()

    def send(self, arr: np.ndarray, call: str) -> None:
        """Send to the next rank."""
        nxt = (self.rank + 1) % self.world
        try:
            _send(self.next, _arr_bytes(arr, call))
        except socket.timeout:
            raise DistributedError(f"rank {self.rank}: {call} timed out after {self.timeout:g} s: rank {nxt} did not "
                                   "take the data") from None
        except OSError as e:
            raise _peer_lost(f"rank {self.rank}: {call}: lost the connection to rank {nxt}: {e}") from None

    def recv(self, call: str) -> np.ndarray:
        """What the previous rank sent, which must belong to the same collective ``call``."""
        prev = (self.rank - 1) % self.world
        try:
            arr, theirs = _bytes_arr(_recv(self.prev))
        except socket.timeout:
            raise DistributedError(f"rank {self.rank}: {call} timed out after {self.timeout:g} s waiting for "
                                   f"rank {prev}") from None
        except (OSError, DistributedError) as e:
            raise _peer_lost(f"rank {self.rank}: {call}: lost the connection to rank {prev}: {e}") from None
        if theirs != call:
            raise DistributedError(f"rank {self.rank} called {call} but rank {prev} called {theirs}: every rank must "
                                   "make the same collective calls in the same order, with equal shapes and dtypes")
        return arr

    def exchange(self, arr: np.ndarray, call: str) -> np.ndarray:
        """Send to the next rank and receive from the previous one (concurrently safe for large data)."""
        err: list = []

        def sender() -> None:
            try:
                self.send(arr, call)
            except DistributedError as e:
                err.append(e)

        t = threading.Thread(target=sender, daemon=True)
        t.start()
        out = self.recv(call)
        t.join()  # bounded by the socket's timeout
        if err:
            raise err[0]
        return out

    def fail(self, reason: str) -> None:
        """Give the group up: the ranks are out of step, so what arrives next could belong to another call.

        Closing the connections makes the other ranks fail now instead of after their own timeout."""
        if self.failure is None:
            self.failure = reason
        self.close()

    def close(self) -> None:
        for s in (self.next, self.prev):
            if s is not None:
                with contextlib.suppress(OSError):  # already disconnected
                    # also wakes a thread that is still sending, and tells the peer even if a forked child
                    # process holds a copy of the socket
                    s.shutdown(socket.SHUT_RDWR)
                s.close()


def init_process_group(rank: Optional[int] = None, world_size: Optional[int] = None,
                       master_addr: Optional[str] = None, master_port: Optional[int] = None,
                       timeout: float = 60.0) -> None:
    """Join the process group (arguments default to ``AXYVORA_RANK``, ``AXYVORA_WORLD_SIZE``,
    ``MASTER_ADDR`` and ``MASTER_PORT``). ``timeout``: seconds to wait for the other ranks, here and
    in every collective."""
    global _GROUP
    if _GROUP is not None:
        raise DistributedError("process group already initialised")
    rank = int(rank if rank is not None else os.environ.get("AXYVORA_RANK", os.environ.get("RANK", 0)))
    world = int(world_size if world_size is not None else
                os.environ.get("AXYVORA_WORLD_SIZE", os.environ.get("WORLD_SIZE", 1)))
    addr = master_addr or os.environ.get("MASTER_ADDR", "127.0.0.1")
    port = int(master_port or os.environ.get("MASTER_PORT", 29500))
    if not 0 <= rank < world:
        raise ValueError(f"rank {rank} is outside world_size {world}")
    if not timeout > 0:
        raise ValueError(f"timeout must be a positive number of seconds, not {timeout}")
    _GROUP = _Group(rank, world, addr, port, timeout)


def destroy_process_group() -> None:
    global _GROUP
    if _GROUP is not None:
        _GROUP.close()
        _GROUP = None


def is_initialized() -> bool:
    return _GROUP is not None


def _group() -> _Group:
    if _GROUP is None:
        raise DistributedError("call init_process_group() first")
    return _GROUP


def get_rank() -> int:
    return _GROUP.rank if _GROUP is not None else 0


def get_world_size() -> int:
    return _GROUP.world if _GROUP is not None else 1


def _to_np(x: Any) -> tuple[np.ndarray, bool]:
    if isinstance(x, Tensor):
        from ..backend import to_device

        arr, was_tensor = np.asarray(to_device(x.data, "cpu")), True
    else:
        arr, was_tensor = np.asarray(x), False
    if arr.dtype.kind in "OV":  # checked before anything is sent, so the group stays usable
        raise TypeError(f"cannot send an array of dtype {arr.dtype} to other ranks")
    return arr, was_tensor


def _like(arr: np.ndarray, x: Tensor) -> Any:
    """``arr`` with the dtype of tensor ``x``, on its device."""
    from ..backend import to_device

    arr = arr.astype(x.dtype, copy=False)
    return arr if x.device.type == "cpu" else to_device(arr, x.device)


@contextlib.contextmanager
def _collective(call: str) -> Iterator[_Group]:
    """The process group for one collective ``call``; a call that fails half-way ends the group."""
    g = _group()
    if g.failure is not None:
        raise DistributedError(f"rank {g.rank}: this process group cannot be used after a failure ({g.failure}); "
                               "restart the job, or call destroy_process_group() and init_process_group() on "
                               "every rank")
    try:
        yield g
    except BaseException as e:
        g.fail(f"{type(e).__name__}: {e}")
        raise


_OPS = {"sum": np.add, "mean": np.add, "max": np.maximum, "min": np.minimum, "prod": np.multiply}


def _ring_reduce(g: _Group, arr: np.ndarray, fn: Callable, call: str) -> np.ndarray:
    chunks = np.array_split(arr.reshape(-1).copy(), g.world)
    r, w = g.rank, g.world
    for step in range(w - 1):  # reduce-scatter
        send_i, recv_i = (r - step) % w, (r - step - 1) % w
        chunks[recv_i] = fn(chunks[recv_i], g.exchange(chunks[send_i], call))
    for step in range(w - 1):  # all-gather
        send_i, recv_i = (r - step + 1) % w, (r - step) % w
        chunks[recv_i] = g.exchange(chunks[send_i], call)
    return np.concatenate(chunks).reshape(arr.shape)


def all_reduce(x: Any, op: str = "sum") -> Any:
    """Element-wise reduction of ``x`` over all ranks (ring algorithm); returns the result on every rank.

    ``op``: ``"sum"``, ``"mean"``, ``"max"``, ``"min"`` or ``"prod"``. Every rank must pass the same
    shape and dtype. The mean of an integer or boolean array is a float64 array; the sum of booleans
    is their logical or, like NumPy's ``+``. A tensor is updated in place and keeps its dtype, so
    the mean of an integer tensor is truncated.
    """
    if op not in _OPS:
        raise ValueError(f"op must be one of {sorted(_OPS)}")
    arr, was_tensor = _to_np(x)
    call = f"all_reduce(shape {arr.shape}, {arr.dtype}, {op!r})"
    out = arr
    if op == "mean" and (arr.dtype.kind in "biu" or arr.dtype == np.float16):
        # the sum can leave the input's own type: 100 + 100 in int8, True + True, 60000 + 60000 in float16
        out = arr.astype(np.float32 if arr.dtype.kind == "f" else np.float64)
    with _collective(call) as g:
        out = _ring_reduce(g, out, _OPS[op], call) if g.world > 1 else out.copy()
    if op == "mean":
        out = (out / g.world).astype(arr.dtype) if arr.dtype.kind == "f" else out / g.world
    if was_tensor:
        x.data = _like(out, x)
        return x
    return out


def broadcast(x: Any, src: int = 0) -> Any:
    """Copy ``x`` from rank ``src`` to every rank (passed around the ring).

    An array argument of another rank is ignored: the result has the shape and dtype of ``src``'s
    array. A tensor is updated in place and must have the same shape on every rank.
    """
    world = _group().world
    if not 0 <= src < world:
        raise ValueError(f"src must be a rank from 0 to {world - 1}, not {src}")
    arr, was_tensor = _to_np(x)
    call = f"broadcast(src={src})"
    with _collective(call) as g:
        arr = arr.copy() if g.rank == src else g.recv(call)
        if (g.rank + 1) % world != src:
            g.send(arr, call)
    if was_tensor:
        if arr.shape != tuple(x.shape):
            raise DistributedError(f"rank {g.rank}: broadcast of a tensor of shape {arr.shape} from rank {src} into "
                                   f"one of shape {tuple(x.shape)}")
        x.data = _like(arr, x)
        return x
    return arr


def all_gather(x: Any) -> list[np.ndarray]:
    """``[x from rank 0, x from rank 1, ...]`` on every rank (shapes may differ)."""
    arr, _ = _to_np(x)
    call = "all_gather()"
    with _collective(call) as g:
        parts = [arr.copy()] * g.world
        cur = arr
        for step in range(g.world - 1):
            cur = g.exchange(cur, call)
            parts[(g.rank - step - 1) % g.world] = cur
    return parts


def barrier() -> None:
    """Return once every rank has called it."""
    call = "barrier()"
    with _collective(call) as g:
        if g.world > 1:
            _ring_reduce(g, np.zeros(1, np.int8), np.add, call)


# --------------------------------------------------------------------------- #
# training utilities
# --------------------------------------------------------------------------- #
class DistributedDataParallel:
    """Data parallelism: same model on every rank, gradients averaged across ranks.

    Usage::

        ddp = DistributedDataParallel(model)        # broadcasts rank 0's weights
        loss = loss_fn(ddp(x_shard), y_shard)
        opt.zero_grad(); loss.backward()
        ddp.sync_gradients()                         # one all-reduce over a flat gradient bucket
        opt.step()

    Every rank must hold the same model (names, shapes, dtypes); construction checks it. The mean
    over the ranks equals the full-batch gradient when every rank's batch has the same size.
    A parameter that no rank used keeps ``grad=None``, as in one process, so optimizers skip it.
    Buffers (e.g. BatchNorm running statistics) are broadcast from rank 0 by
    :meth:`sync_buffers` (called at construction; call it again before evaluating or saving).
    """

    def __init__(self, model: Any, broadcast_parameters: bool = True) -> None:
        self.module = model
        if get_world_size() > 1:
            self._check_same_model()
        if broadcast_parameters:
            for p in model.parameters():
                broadcast(p)
            self.sync_buffers()

    def _check_same_model(self) -> None:
        def layout(named: Any) -> list:
            return [f"{n} {tuple(t.shape)} {t.dtype}" for n, t in named]

        mine = layout(self.module.named_parameters()) + layout(self.module.named_buffers())
        for r, theirs in enumerate(_gather_json(mine)):
            if theirs != mine:
                only = [e for e in theirs if e not in mine][:1] or ["nothing else"]
                own = [e for e in mine if e not in theirs][:1] or ["nothing else"]
                raise ValueError(f"the ranks hold different models: rank {r} has {only[0]}, rank {get_rank()} has "
                                 f"{own[0]} ({len(theirs)} and {len(mine)} tensors)")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.module(*args, **kwargs)

    def parameters(self) -> Iterator[Any]:
        return self.module.parameters()

    def sync_buffers(self) -> None:
        for b in self.module.buffers():
            broadcast(b)

    def sync_gradients(self) -> None:
        params = [p for p in self.module.parameters() if p.requires_grad]
        if get_world_size() == 1 or not params:
            return
        grads = [None if p.grad is None else _to_np(p.grad)[0] for p in params]
        dt = np.complex128 if any(np.dtype(p.dtype).kind == "c" for p in params) else np.float64
        used = np.array([g is not None for g in grads])
        flat = [np.zeros(p.data.size, dt) if g is None else g.reshape(-1).astype(dt) for p, g in zip(params, grads)]
        avg = all_reduce(np.concatenate([used.astype(dt)] + flat), op="mean")
        off = len(params)
        for p, some_rank in zip(params, avg[:off] != 0):
            n = p.data.size
            if some_rank:
                p.grad = _make(_like(avg[off:off + n].reshape(p.shape).copy(), p))
            off += n


class DistributedSampler:
    """Indices of this rank's shard: every rank gets the same number of samples (padded by repetition
    unless ``drop_last``), reshuffled per epoch with a seed shared by all ranks (:meth:`set_epoch`)."""

    def __init__(self, num_samples: int, rank: Optional[int] = None, world_size: Optional[int] = None,
                 shuffle: bool = True, seed: int = 0, drop_last: bool = False) -> None:
        self.n = int(num_samples)
        self.rank = get_rank() if rank is None else int(rank)
        self.world = get_world_size() if world_size is None else int(world_size)
        if not 0 <= self.rank < self.world:
            raise ValueError(f"rank {self.rank} is outside world_size {self.world}")
        self.shuffle, self.seed, self.drop_last, self.epoch = shuffle, int(seed), drop_last, 0
        per = self.n // self.world if drop_last else -(-self.n // self.world)
        self.num_per_rank = per

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        idx = np.random.default_rng((self.seed, self.epoch)).permutation(self.n) if self.shuffle else np.arange(self.n)
        total = self.num_per_rank * self.world
        idx = idx[:total] if self.drop_last else np.resize(idx, total)
        return iter(idx[self.rank::self.world].tolist())

    def __len__(self) -> int:
        return self.num_per_rank


def save_on_rank0(path: str, state: Any) -> None:
    """Checkpoint from rank 0 only, then wait until it is written (all ranks call this)."""
    if get_rank() == 0:
        from ..serialization import save

        save(state, path)
    if is_initialized():
        barrier()


# --------------------------------------------------------------------------- #
# launcher
# --------------------------------------------------------------------------- #
_GRACE = 5.0  # seconds a worker gets to clean up after SIGTERM before it is killed


def _raise_exit(signum: int, frame: Any) -> None:
    raise SystemExit(128 + signum)


def _stop_with_launcher() -> None:
    """End this worker when the process that launched it is gone: nobody would read its result or stop it."""
    launcher = multiprocessing.parent_process()
    if launcher is None:
        return

    def watch() -> None:
        launcher.join()
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(_GRACE)
        os._exit(1)

    threading.Thread(target=watch, daemon=True, name="axyvora-launcher-watch").start()


def _worker(fn: Callable, rank: int, world: int, args: tuple, conn: Any, timeout: float) -> None:
    global _GROUP
    _stop_with_launcher()
    if signal.getsignal(signal.SIGTERM) == signal.SIG_DFL:
        # unwind on SIGTERM, so that ``finally`` blocks run and this rank's own child processes (data workers) end
        signal.signal(signal.SIGTERM, _raise_exit)
    listener = None
    try:
        # Rank 0 binds a free port itself and the launcher passes the number on: a port picked in advance could
        # be taken by another program before rank 0 listens on it.
        if world > 1 and rank == 0:
            listener = socket.create_server(("127.0.0.1", 0), backlog=max(world, 16))
            conn.send(("port", listener.getsockname()[1]))
        port = listener.getsockname()[1] if listener is not None else conn.recv() if world > 1 else _free_port()
        os.environ.update({"AXYVORA_RANK": str(rank), "AXYVORA_WORLD_SIZE": str(world), "MASTER_ADDR": "127.0.0.1",
                           "MASTER_PORT": str(port)})
        # The launcher notices a rank that dies while starting, so a slow start needs no tight limit.
        _GROUP = _Group(rank, world, "127.0.0.1", port, timeout, listener, join_timeout=max(timeout, 300.0))
        result = fn(*args)
        conn.send(("ok", result))
    except BaseException as e:  # noqa: BLE001 - report every failure to the launcher
        severity = 1 + e.peer_lost if isinstance(e, DistributedError) else 0
        with contextlib.suppress(OSError):  # the launcher itself is gone
            conn.send(("error", (severity, traceback.format_exc().rstrip())))
    finally:
        destroy_process_group()
        conn.close()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _pipe_ready(conn: Any, timeout: float) -> bool:
    """``conn.poll(timeout)``, treating a pipe whose writer has gone as readable.

    On POSIX, ``poll`` then returns True and ``recv`` raises ``EOFError``. On Windows ``poll``
    itself raises ``BrokenPipeError`` ([WinError 109]) once the worker process has exited."""
    try:
        return conn.poll(timeout)
    except OSError:  # BrokenPipeError on Windows: the next recv reports end of file
        return True


def _pipe_recv(conn: Any) -> Any:
    """``conn.recv()``; a closed pipe raises ``EOFError`` on every platform."""
    try:
        return conn.recv()
    except OSError as e:  # Windows: BrokenPipeError instead of EOFError
        raise EOFError(str(e)) from None


def _how_it_ended(p: Any) -> str:
    p.join(1)  # let the exit code settle
    code = p.exitcode
    if code is not None and code < 0:
        try:
            name = signal.Signals(-code).name
        except ValueError:
            name = "an unknown signal"
        hint = "; the system may have run out of memory" if name == "SIGKILL" else ""
        return f"exited (code {code}, killed by {name}{hint}) without a result"
    return f"exited (code {code}) without a result"


def _stop(procs: list) -> None:
    """End the workers that are still running: SIGTERM first, then SIGKILL for those that ignore it."""
    for p in procs:
        if p.is_alive():
            p.terminate()
    deadline = time.monotonic() + _GRACE
    for p in procs:
        p.join(max(0.0, deadline - time.monotonic()))
    for p in procs:
        if p.is_alive():
            p.kill()
            p.join()


def _describe(failures: dict, running: list) -> str:
    """The root cause first, then the other ranks in one line each.

    When one rank fails, its neighbours fail too with communication errors; those arrive in any
    order, so they are sorted: a rank's own error or death, then a collective that timed out or
    did not match, then a lost connection."""
    ordered = sorted(failures, key=lambda r: failures[r][0])  # stable: in order of arrival
    text = f"rank {ordered[0]} {failures[ordered[0]][1]}"
    if len(ordered) > 1:
        rest = "; ".join(f"rank {r}: {failures[r][1].splitlines()[-1]}" for r in ordered[1:])
        text += f"\n({len(ordered) - 1} further failure(s), likely consequences: {rest})"
    if running:
        text += f"\n(stopped while still running: rank {', '.join(map(str, running))})"
    return text


def _run_ranks(ctx: Any, fn: Callable, nprocs: int, args: tuple, timeout: float) -> tuple[list, Optional[str]]:
    """Start one group and wait for it: ``(results, None)``, or ``(results, what went wrong)``."""
    from .._multiprocessing import start

    pipes: list = []
    procs: list = []
    results: list[Any] = [None] * nprocs
    failures: dict[int, tuple] = {}  # rank -> (0 own error, 1 collective, 2 lost connection; text)
    try:
        for r in range(nprocs):
            parent, child = ctx.Pipe()
            pipes.append(parent)
            try:
                p = ctx.Process(target=_worker, args=(fn, r, nprocs, args, child, timeout), name=f"axyvora-rank-{r}")
                start(p)
            finally:
                child.close()
            procs.append(p)
        waiting = list(range(nprocs))
        deadline = math.inf  # after a first failure the others get a moment to report theirs
        while waiting and time.monotonic() < deadline:
            for r in list(waiting):
                if not _pipe_ready(pipes[r], 0.05 if not failures else 0.01):
                    continue
                try:
                    status, payload = _pipe_recv(pipes[r])
                except EOFError:
                    status, payload = "error", (0, _how_it_ended(procs[r]))
                except Exception:  # noqa: BLE001 - e.g. a class that this process cannot import
                    status, payload = "error", (0, f"returned a result that cannot be read here:\n"
                                                   f"{traceback.format_exc().rstrip()}")
                else:
                    if status == "error":
                        payload = (payload[0], f"failed:\n{payload[1]}")
                if status == "port":
                    for other in pipes[1:]:
                        with contextlib.suppress(OSError):  # that rank has died: its pipe says so
                            other.send(payload)
                    continue
                waiting.remove(r)
                if status == "ok":
                    results[r] = payload
                else:
                    failures[r] = payload
                    deadline = min(deadline, time.monotonic() + 2.0)
        if not failures:
            deadline = time.monotonic() + _GRACE
            for p in procs:
                p.join(max(0.0, deadline - time.monotonic()))
        return results, _describe(failures, waiting) if failures else None
    finally:  # also when this process is interrupted: no worker outlives the call
        _stop(procs)
        for conn in pipes:
            conn.close()


def launch(fn: Callable, nprocs: int, args: Sequence[Any] = (), timeout: float = 120.0, max_restarts: int = 0,
           start_method: Optional[str] = None) -> list[Any]:
    """Run ``fn(*args)`` in ``nprocs`` processes forming a process group; return every rank's result.

    ``timeout``: seconds a collective waits for the other ranks before it raises. The job itself may
    run for as long as it needs. If a worker raises or dies, the remaining workers are terminated and
    the group is restarted up to ``max_restarts`` times (``fn`` should resume from its checkpoint);
    after that a :class:`DistributedError` carrying the failing rank's traceback is raised.
    The workers also end when this process is interrupted, terminated or killed.
    ``fn`` and ``args`` must be picklable (module-level function). As with every use of
    :mod:`multiprocessing`, a script calls ``launch`` under ``if __name__ == "__main__":``.
    """
    from .._multiprocessing import get_context

    if int(nprocs) < 1:
        raise ValueError(f"nprocs must be at least 1, not {nprocs}")
    if not timeout > 0:
        raise ValueError(f"timeout must be a positive number of seconds, not {timeout}")
    ctx = get_context(start_method)  # forkserver where the platform default is fork
    attempts = max(int(max_restarts), 0) + 1
    for _attempt in range(attempts):
        results, failure = _run_ranks(ctx, fn, int(nprocs), tuple(args), timeout)
        if failure is None:
            return results
    raise DistributedError(f"distributed job failed after {attempts} attempt(s):\n{failure}")


from .checkpoint import _gather_json, latest_checkpoint, load_sharded, save_sharded, sharding_spec  # noqa: E402
