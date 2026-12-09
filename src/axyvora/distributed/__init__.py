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
  optionally restart the group (``max_restarts``);
* :func:`save_sharded` / :func:`load_sharded` — sharded checkpoints, one file per rank,
  reshardable to a different number of ranks (:mod:`axyvora.distributed.checkpoint`);
* model parallelism: :mod:`axyvora.distributed.tensor_parallel` (Megatron-style layers) and
  :mod:`axyvora.distributed.pipeline_parallel` (GPipe and 1F1B pipelines over the ranks).

Collectives time out (``timeout`` seconds) instead of hanging when a peer dies.
Tensors on a GPU are moved to host memory for communication (no NCCL); the
transport is TCP, so this scales across processes on one machine or a small
cluster, not to large GPU clusters.
"""

from __future__ import annotations

import os
import pickle  # only for launcher result / error transport between processes this module starts
import socket
import struct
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


_GROUP: Optional["_Group"] = None
_HDR = struct.Struct("!Q")


def _send(sock: socket.socket, data: bytes) -> None:
    sock.sendall(_HDR.pack(len(data)) + data)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise DistributedError("peer closed the connection (it may have exited)")
        buf += chunk
    return bytes(buf)


def _recv(sock: socket.socket) -> bytes:
    (n,) = _HDR.unpack(_recv_exact(sock, _HDR.size))
    return _recv_exact(sock, n)


def _arr_bytes(a: np.ndarray) -> bytes:
    a = np.ascontiguousarray(a)
    head = f"{a.dtype.str};{','.join(map(str, a.shape))}".encode()  # ';' (dtype strings may contain '|')
    return struct.pack("!H", len(head)) + head + a.tobytes()


def _bytes_arr(b: bytes) -> np.ndarray:
    (hl,) = struct.unpack("!H", b[:2])
    dt, shape = b[2:2 + hl].decode().split(";")
    shp = tuple(int(s) for s in shape.split(",") if s)
    return np.frombuffer(b[2 + hl:], dtype=np.dtype(dt)).reshape(shp).copy()


class _Group:
    def __init__(self, rank: int, world: int, addr: str, port: int, timeout: float) -> None:
        self.rank, self.world, self.timeout = rank, world, timeout
        self.next = self.prev = None
        if world == 1:
            return
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((addr if rank == 0 else "", port if rank == 0 else 0))
        listener.listen(world)
        listener.settimeout(timeout)
        my_port = listener.getsockname()[1]
        host = socket.gethostbyname(socket.gethostname()) if addr not in ("127.0.0.1", "localhost") else addr
        if rank == 0:  # rendezvous: collect everyone's ring address, send the table back
            table = {0: (host, my_port)}
            conns = []
            deadline = time.monotonic() + timeout
            while len(table) < world:
                if time.monotonic() > deadline:
                    raise DistributedError(f"rendezvous timed out: {len(table)}/{world} ranks joined")
                c, _ = listener.accept()
                c.settimeout(timeout)
                r, h, p = pickle.loads(_recv(c))  # noqa: S301 - peers are processes of this job
                table[r] = (h, p)
                conns.append(c)
            for c in conns:
                _send(c, pickle.dumps(table))
                c.close()
        else:
            c = self._connect((addr, port))
            _send(c, pickle.dumps((rank, host, my_port)))
            table = pickle.loads(_recv(c))  # noqa: S301
            c.close()
        nxt = (rank + 1) % world
        # even ranks connect first then accept; odd ranks accept first (avoids deadlock for world=2)
        if rank % 2 == 0:
            self.next = self._connect(table[nxt])
            self.prev = self._accept(listener)
        else:
            self.prev = self._accept(listener)
            self.next = self._connect(table[nxt])
        listener.close()

    def _connect(self, address: tuple) -> socket.socket:
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                s = socket.create_connection(address, timeout=self.timeout)
                s.settimeout(self.timeout)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                return s
            except OSError as e:
                if time.monotonic() > deadline:
                    raise DistributedError(f"rank {self.rank} could not connect to {address}: {e}") from None
                time.sleep(0.05)

    def _accept(self, listener: socket.socket) -> socket.socket:
        try:
            s, _ = listener.accept()
        except socket.timeout:
            raise DistributedError(f"rank {self.rank}: timed out waiting for its ring neighbour") from None
        s.settimeout(self.timeout)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return s

    def exchange(self, data: bytes) -> bytes:
        """Send to the next rank and receive from the previous one (concurrently safe for large data)."""
        import threading

        err: list = []

        def sender() -> None:
            try:
                _send(self.next, data)
            except OSError as e:
                err.append(e)

        t = threading.Thread(target=sender, daemon=True)
        t.start()
        try:
            out = _recv(self.prev)
        except socket.timeout:
            raise DistributedError(f"rank {self.rank}: collective timed out after {self.timeout} s") from None
        except OSError as e:
            raise DistributedError(f"rank {self.rank}: {e}") from None
        t.join(self.timeout)
        if err:
            raise DistributedError(f"rank {self.rank}: send failed: {err[0]}")
        return out

    def close(self) -> None:
        for s in (self.next, self.prev):
            if s is not None:
                s.close()


def init_process_group(rank: Optional[int] = None, world_size: Optional[int] = None,
                       master_addr: Optional[str] = None, master_port: Optional[int] = None,
                       timeout: float = 60.0) -> None:
    """Join the process group (arguments default to ``AXYVORA_RANK``, ``AXYVORA_WORLD_SIZE``,
    ``MASTER_ADDR`` and ``MASTER_PORT``)."""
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

        return np.asarray(to_device(x.data, "cpu")), True
    return np.asarray(x), False


_OPS = {"sum": np.add, "mean": np.add, "max": np.maximum, "min": np.minimum, "prod": np.multiply}


def all_reduce(x: Any, op: str = "sum") -> Any:
    """Element-wise reduction of ``x`` over all ranks (ring algorithm); returns the result on every rank."""
    if op not in _OPS:
        raise ValueError(f"op must be one of {sorted(_OPS)}")
    g = _group()
    arr, was_tensor = _to_np(x)
    if g.world == 1:
        out = arr.copy()
    else:
        flat = arr.astype(arr.dtype, copy=True).reshape(-1)
        chunks = np.array_split(flat, g.world)
        fn, r, w = _OPS[op], g.rank, g.world
        for step in range(w - 1):  # reduce-scatter
            send_i, recv_i = (r - step) % w, (r - step - 1) % w
            chunks[recv_i] = fn(chunks[recv_i], _bytes_arr(g.exchange(_arr_bytes(chunks[send_i]))))
        for step in range(w - 1):  # all-gather
            send_i, recv_i = (r - step + 1) % w, (r - step) % w
            chunks[recv_i] = _bytes_arr(g.exchange(_arr_bytes(chunks[send_i])))
        out = np.concatenate(chunks).reshape(arr.shape)
    if op == "mean":
        out = (out / g.world).astype(arr.dtype) if arr.dtype.kind == "f" else out / g.world
    if was_tensor:
        x.data = out.astype(x.dtype) if isinstance(x, Tensor) else out
        return x
    return out


def broadcast(x: Any, src: int = 0) -> Any:
    """Copy ``x`` from rank ``src`` to every rank (passed around the ring)."""
    g = _group()
    arr, was_tensor = _to_np(x)
    if g.world > 1:
        hops = (g.rank - src) % g.world
        if hops != 0:
            arr = _bytes_arr(_recv(g.prev))
        if (g.rank + 1) % g.world != src:
            _send(g.next, _arr_bytes(arr))
    if was_tensor:
        x.data = arr.astype(x.dtype)
        return x
    return arr


def all_gather(x: Any) -> list[np.ndarray]:
    """``[x from rank 0, x from rank 1, ...]`` on every rank (shapes may differ)."""
    g = _group()
    arr, _ = _to_np(x)
    parts: list[Optional[np.ndarray]] = [None] * g.world
    parts[g.rank] = arr
    cur = arr
    for step in range(g.world - 1):
        cur = _bytes_arr(g.exchange(_arr_bytes(cur)))
        parts[(g.rank - step - 1) % g.world] = cur
    return parts  # type: ignore[return-value]


def barrier() -> None:
    all_reduce(np.zeros(1, np.int8))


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

    Buffers (e.g. BatchNorm running statistics) are broadcast from rank 0 by
    :meth:`sync_buffers` (called at construction; call it again before evaluating).
    """

    def __init__(self, model: Any, broadcast_parameters: bool = True) -> None:
        self.module = model
        if broadcast_parameters:
            for p in model.parameters():
                broadcast(p)
            self.sync_buffers()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.module(*args, **kwargs)

    def parameters(self) -> Iterator[Any]:
        return self.module.parameters()

    def sync_buffers(self) -> None:
        for b in self.module.buffers():
            broadcast(b)

    def sync_gradients(self) -> None:
        params = [p for p in self.module.parameters() if p.requires_grad]
        if get_world_size() == 1:
            return
        grads = [np.zeros(p.shape, p.dtype) if p.grad is None else np.asarray(p.grad.data) for p in params]
        bucket = np.concatenate([g.reshape(-1).astype(np.float64) for g in grads]) if grads else np.zeros(0)
        avg = all_reduce(bucket, op="mean")
        off = 0
        for p, g in zip(params, grads):
            n = g.size
            p.grad = _make(avg[off:off + n].reshape(g.shape).astype(p.dtype))
            off += n


class DistributedSampler:
    """Indices of this rank's shard: every rank gets the same number of samples (padded by repetition
    unless ``drop_last``), reshuffled per epoch with a seed shared by all ranks (:meth:`set_epoch`)."""

    def __init__(self, num_samples: int, rank: Optional[int] = None, world_size: Optional[int] = None,
                 shuffle: bool = True, seed: int = 0, drop_last: bool = False) -> None:
        self.n = int(num_samples)
        self.rank = get_rank() if rank is None else int(rank)
        self.world = get_world_size() if world_size is None else int(world_size)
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
def _worker(fn: Callable, rank: int, world: int, port: int, args: tuple, conn: Any, timeout: float) -> None:
    os.environ.update({"AXYVORA_RANK": str(rank), "AXYVORA_WORLD_SIZE": str(world), "MASTER_ADDR": "127.0.0.1",
                       "MASTER_PORT": str(port)})
    try:
        init_process_group(rank, world, "127.0.0.1", port, timeout)
        result = fn(*args)
        conn.send(("ok", result))
    except BaseException:  # noqa: BLE001 - report every failure to the launcher
        conn.send(("error", f"rank {rank}:\n{traceback.format_exc()}"))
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


def _root_cause(first: str, pipes: list, done: list, wait: float = 2.0) -> str:
    """Collect the other ranks' errors for a moment; report the root cause before the consequences.

    When one rank fails, its neighbours fail too with communication errors ("peer closed the
    connection"); those arrive in arbitrary order, so the first message is often not the cause."""
    errors = [first]
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        for r, conn in enumerate(pipes):
            if not done[r] and _pipe_ready(conn, 0):
                try:
                    status, payload = _pipe_recv(conn)
                except EOFError:
                    done[r] = True
                    continue
                done[r] = True
                if status == "error":
                    errors.append(payload)
        time.sleep(0.02)
    primary = [e for e in errors if "DistributedError" not in e and "exited" not in e]
    secondary = [e for e in errors if e not in primary]
    ordered = primary + secondary
    if len(ordered) > 1:
        heads = "; ".join(e.splitlines()[0] for e in ordered[1:])
        return ordered[0] + f"\n({len(ordered) - 1} further failure(s), likely consequences: {heads})"
    return ordered[0]


def launch(fn: Callable, nprocs: int, args: Sequence[Any] = (), timeout: float = 120.0, max_restarts: int = 0,
           start_method: Optional[str] = None) -> list[Any]:
    """Run ``fn(*args)`` in ``nprocs`` processes forming a process group; return every rank's result.

    If a worker raises or dies, the remaining workers are terminated and the group is
    restarted up to ``max_restarts`` times (``fn`` should resume from its checkpoint);
    after that a :class:`DistributedError` carrying the failing rank's traceback is raised.
    ``fn`` and ``args`` must be picklable (module-level function).
    """
    from .._multiprocessing import get_context, start

    ctx = get_context(start_method)  # forkserver where the platform default is fork
    last_error = ""
    for _attempt in range(max_restarts + 1):
        port = _free_port()
        pipes, procs = [], []
        for r in range(nprocs):
            parent, child = ctx.Pipe(duplex=False)
            p = ctx.Process(target=_worker, args=(fn, r, nprocs, port, tuple(args), child, timeout),
                            name=f"axyvora-rank-{r}")
            start(p)
            child.close()
            pipes.append(parent)
            procs.append(p)
        results: list[Any] = [None] * nprocs
        done = [False] * nprocs
        failed = None
        deadline = time.monotonic() + timeout * 10
        while not all(done) and failed is None:
            for r, (conn, p) in enumerate(zip(pipes, procs)):
                if done[r]:
                    continue
                if _pipe_ready(conn, 0.05):
                    try:
                        status, payload = _pipe_recv(conn)
                    except EOFError:
                        p.join(1)  # let the exit code settle so the message says how the rank ended
                        status, payload = "error", f"rank {r} exited (code {p.exitcode}) without a result"
                    if status == "ok":
                        results[r], done[r] = payload, True
                    else:
                        failed = payload
                        break
                elif not p.is_alive() and not _pipe_ready(conn, 0):
                    failed = f"rank {r} exited unexpectedly (exit code {p.exitcode})"
                    break
            if time.monotonic() > deadline:
                failed = "launch timed out"
        if failed is not None:
            failed = _root_cause(failed, pipes, done)
        for p in procs:
            if failed is not None and p.is_alive():
                p.terminate()
            p.join(5)
        if failed is None:
            return results
        last_error = failed
    raise DistributedError(f"distributed job failed after {max_restarts + 1} attempt(s):\n{last_error}")


from .checkpoint import latest_checkpoint, load_sharded, save_sharded, sharding_spec  # noqa: E402
