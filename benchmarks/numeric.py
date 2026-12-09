"""Benchmarks for ``axyvora.numeric``: each backend against the NumPy reference, by category.

::

    python benchmarks/numeric.py                         # every category, a few minutes
    python benchmarks/numeric.py --quick                 # shorter timings and sizes (smoke run)
    python benchmarks/numeric.py --only reductions,fft --out results/numeric.json

Categories: matmul, elementwise, fft, reductions, moving, large, random, autodiff, gpu, distributed,
compile, threads. Each row gives the median wall time of a call through the public API (dispatch
included) and its ratio to NumPy on the same input. Where measured it also gives:

* ``cpu``: process CPU time / wall time over the timed calls (1.0 = one core busy, 8.0 = eight);
* ``traced_mib``: peak memory traced by ``tracemalloc`` during one call: NumPy's allocations, not
  XLA's, Numba's runtime's or NumExpr's internal buffers, nor pages of memory-mapped files (the OS
  can drop those at any time). This is the memory a computation needs to fit in RAM;
* ``gpu_util``: GPU busy percentage sampled through NVML during the timed calls (``axyvora.gpu``).

A backend that is not installed gives a ``skipped`` row with the reason, never a silent gap. The
"selection checks" at the end compare each automatic-selection threshold with the crossover
measured on this machine. Every number comes from this run on this machine: ratios carry over to
other machines better than absolute times, and the thresholds are re-checked by running this.
"""

# Every lambda below runs inside its own loop iteration (Bench.run calls it at once), so the late
# binding that B023 warns about cannot happen.
# ruff: noqa: B023
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import tracemalloc
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
from harness import environment  # noqa: E402

import axyvora.numeric as nx  # noqa: E402

warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices, fallbacks: timed, not reported
CATEGORIES = ("matmul", "elementwise", "fft", "reductions", "moving", "large", "random", "autodiff", "gpu",
              "distributed", "compile", "threads")
EXPRESSION = "a * b + sin(a) ** 2 - 0.5 * exp(-b * b)"


class Bench:
    def __init__(self, quick: bool) -> None:
        self.quick = quick
        self.min_time = 0.05 if quick else 0.3
        self.rows: list = []
        self.rng = np.random.default_rng(0)

    # -- measurement --------------------------------------------------------------------------------- #
    def time(self, fn, min_time=None, single=False) -> dict:
        """Median wall time per call and CPU utilisation over the timed calls (2 untimed calls first;
        ``single``: one timed call and no warm-up, for slow reference computations)."""
        if not single:
            fn()
            fn()
        times: list = []
        budget = self.min_time if min_time is None else min_time
        least = 1 if single else 3
        gpu = _GpuSampler() if _gpu_util_available() else None
        c0, w0 = time.process_time(), time.perf_counter()
        while len(times) < least or (not single and time.perf_counter() - w0 < budget and len(times) < 5000):
            t = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t)
        wall = time.perf_counter() - w0
        out = {"ms": statistics.median(times) * 1e3, "cpu": (time.process_time() - c0) / wall, "calls": len(times)}
        if gpu is not None:
            out["gpu_util"] = gpu.stop()
        return out

    @staticmethod
    def memory(fn) -> dict:
        gc.collect()
        tracemalloc.start()
        try:
            fn()
            traced = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        return {"traced_mib": traced / 2**20}

    def add(self, category, case, backend, n=None, note="", **values) -> None:
        self.rows.append({"category": category, "case": case, "backend": backend, "n": n, "note": note, **values})

    def run(self, category, case, backend, fn, n=None, memory=False, note="", min_time=None, single=False) -> dict:
        try:
            result = self.time(fn, min_time, single)
            if memory:
                result.update(self.memory(fn))
        except Exception as e:  # noqa: BLE001 - reported as a row, not hidden
            self.add(category, case, backend, n, note=f"failed: {type(e).__name__}: {e}"[:160])
            return {}
        self.add(category, case, backend, n, note=note, **result)
        return result

    def skip(self, category, case, backend, reason) -> None:
        self.add(category, case, backend, note=f"skipped: {reason}")

    def available(self, category, case, name) -> bool:
        reason = nx.get_backend(name).unavailable_reason()
        if reason:
            self.skip(category, case, name, reason)
        return reason is None


# -- samplers ---------------------------------------------------------------------------------------------- #
def _gpu_util_available() -> bool:
    try:
        from axyvora import gpu

        return bool(gpu.utilization())
    except Exception:  # noqa: BLE001
        return False


class _GpuSampler:
    def __init__(self) -> None:
        from axyvora import gpu

        self.gpu, self.samples, self.running = gpu, [], True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while self.running:
            self.samples.append(max(d["gpu_percent"] for d in self.gpu.utilization()))
            time.sleep(0.02)

    def stop(self):
        self.running = False
        self.thread.join()
        return statistics.mean(self.samples) if self.samples else None


def _block(x):
    """Wait for asynchronous backends (JAX, CuPy) so the time covers the work, not the launch."""
    if hasattr(x, "block_until_ready"):
        x.block_until_ready()
    elif type(x).__module__.partition(".")[0] == "cupy":
        import cupy

        cupy.cuda.Stream.null.synchronize()
    return x


def _jax(b: Bench, category: str, case: str):
    if not b.available(category, case, "jax"):
        return None
    from axyvora.numeric import jax_backend

    jax_backend.enable_x64()  # float64 inputs keep their precision
    return jax_backend


# -- categories ------------------------------------------------------------------------------------------- #
def bench_matmul(b: Bench) -> None:
    sizes = [256, 1024] if not b.quick else [256]
    for n in sizes:
        for dtype in (np.float64, np.float32):
            case = f"{n}x{n} {np.dtype(dtype).name}"
            x = b.rng.standard_normal((n, n)).astype(dtype)
            b.run("matmul", case, "numpy", lambda: nx.matmul(x, x), n * n, memory=True)
            if _jax(b, "matmul", case):
                jx = nx.to_backend(x, "jax")
                b.run("matmul", case, "jax", lambda: _block(nx.matmul(jx, jx)), n * n)
            if n >= 1024 and b.available("matmul", case, "dask"):
                dx = nx.to_backend(x, "dask", chunks=n // 2)
                b.run("matmul", case, "dask", lambda: nx.matmul(dx, dx).compute(), n * n, note="4 chunks, threads")


def bench_elementwise(b: Bench) -> None:
    powers = [12, 14, 16, 18, 20, 22] if not b.quick else [12, 16, 20]
    for p in powers:
        n = 2**p
        a, c = b.rng.standard_normal(n), b.rng.standard_normal(n)
        case = f"2^{p} float64"
        b.run("elementwise", case, "numpy", lambda: nx.evaluate(EXPRESSION, a=a, b=c, backend="numpy"), n,
              memory=p >= 20)
        for name in ("numexpr", "numba"):
            if b.available("elementwise", case, name):
                b.run("elementwise", case, name, lambda name=name: nx.evaluate(EXPRESSION, a=a, b=c, backend=name), n,
                      memory=p >= 20)
        if p >= 16 and _jax(b, "elementwise", case):
            ja, jc = nx.to_backend(a, "jax"), nx.to_backend(c, "jax")
            b.run("elementwise", case, "jax", lambda: _block(nx.evaluate(EXPRESSION, a=ja, b=jc)), n, note="jit")
    n = 2**20
    a32, c32 = b.rng.standard_normal(n).astype(np.float32), b.rng.standard_normal(n).astype(np.float32)
    for name in ("numpy", "numexpr", "numba"):
        if name == "numpy" or b.available("elementwise", "2^20 float32", name):
            b.run("elementwise", "2^20 float32", name,
                  lambda name=name: nx.evaluate(EXPRESSION, a=a32, b=c32, backend=name), n)


def bench_fft(b: Bench) -> None:
    cases = [("1 x 2^8", (2**8,)), ("1 x 2^12", (2**12,)), ("1 x 2^14", (2**14,)), ("1 x 2^16", (2**16,)),
             ("1 x 2^20", (2**20,)), ("8 x 256", (8, 256)), ("16 x 1024", (16, 1024)), ("64 x 512", (64, 512)),
             ("256 x 1024", (256, 1024)), ("1024 x 1024", (1024, 1024))]
    if b.quick:
        cases = [cases[1], cases[3], cases[8]]
    for case, shape in cases:
        x = b.rng.standard_normal(shape)
        n = int(np.prod(shape))
        b.run("fft", case, "numpy", lambda: nx.fft(x, backend="numpy"), n)
        if b.available("fft", case, "scipy"):
            b.run("fft", case, "scipy", lambda: nx.fft(x, backend="scipy"), n, note="workers=all cores")
        if _jax(b, "fft", case):
            jx = nx.to_backend(x, "jax")
            b.run("fft", case, "jax", lambda: _block(nx.fft(jx)), n)


def bench_reductions(b: Bench) -> None:
    powers = [8, 11, 14, 17, 20, 22] if not b.quick else [8, 14, 20]
    ops = ("nansum", "nanmean", "nanstd", "nanmax")
    for p in powers:
        x = b.rng.standard_normal(2**p)
        x[::50] = np.nan
        for op in ops:
            case = f"{op} 2^{p} float64"
            fn = getattr(nx, op)
            b.run("reductions", case, "numpy", lambda fn=fn: fn(x, backend="numpy"), x.size)
            for name in ("bottleneck", "numba", "cython", "pythran"):
                if (p >= 14 or name == "bottleneck") and b.available("reductions", case, name):
                    b.run("reductions", case, name, lambda fn=fn, name=name: fn(x, backend=name), x.size)
            if p == 20 and _jax(b, "reductions", case):
                jx = nx.to_backend(x, "jax")
                b.run("reductions", case, "jax", lambda fn=fn: _block(fn(jx)), x.size)
    x32 = b.rng.standard_normal(2**20).astype(np.float32)
    exact = np.sum(x32.astype(np.float64))
    for name in ("numpy", "bottleneck", "numba"):
        if name != "numpy" and not b.available("reductions", "nansum 2^20 float32 accuracy", name):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = float(nx.nansum(x32, backend=name))
            ran = nx.last_dispatch().backend
        err = abs(got - exact) / abs(exact)
        b.run("reductions", "nansum 2^20 float32", name, lambda name=name: nx.nansum(x32, backend=name), x32.size,
              note=f"ran on {ran}; relative error {err:.1e}")


def bench_moving(b: Bench) -> None:
    shape = (4, 2**16) if not b.quick else (2, 2**14)
    for dtype in (np.float64, np.float32):
        x = b.rng.standard_normal(shape).astype(dtype)
        x[b.rng.random(shape) < 0.01] = np.nan
        for window in (20, 500):
            for op in ("mean", "std", "max"):
                case = f"move_{op} w={window} {np.dtype(dtype).name}"
                fn = getattr(nx, f"move_{op}")
                b.run("moving", case, "numpy", lambda fn=fn: fn(x, window, axis=1, backend="numpy"), x.size,
                      memory=window == 500 and op == "mean", single=True, note="exact reference, O(n*window)")
                for name in ("bottleneck", "numba", "cython", "pythran"):
                    if b.available("moving", case, name):
                        b.run("moving", case, name, lambda fn=fn, name=name: fn(x, window, axis=1, backend=name),
                              x.size, memory=window == 500 and op == "mean")


def bench_large(b: Bench) -> None:
    n = 2**23 if not b.quick else 2**20
    a, c = b.rng.standard_normal(n), b.rng.standard_normal(n)
    case = f"expression over 2 x {n * 8 // 2**20} MiB"
    b.run("large", case, "numpy", lambda: nx.evaluate(EXPRESSION, a=a, b=c, backend="numpy"), n, memory=True,
          note="unbounded temporaries")
    budget = 16 * 2**20
    b.run("large", case, "numpy", lambda: nx.evaluate(EXPRESSION, a=a, b=c, backend="numpy", max_memory=budget), n,
          memory=True, note="max_memory=16 MiB: blockwise")
    if b.available("large", case, "numexpr"):
        b.run("large", case, "numexpr", lambda: nx.evaluate(EXPRESSION, a=a, b=c, backend="numexpr"), n,
              memory=True, note="no full-size temporaries")
    a = c = None  # free 128 MiB before the file test
    gc.collect()
    if not b.available("large", "memmap file", "dask"):
        return
    rows = 2**16 if not b.quick else 2**13  # 256 MiB of float32 (32 MiB quick)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "data.npy")
        mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(rows, 1024))
        for i in range(0, rows, 4096):
            mm[i:i + 4096] = b.rng.standard_normal((min(4096, rows - i), 1024)).astype(np.float32)
        mm.flush()
        del mm
        mib = rows * 1024 * 4 // 2**20
        case = f"column means of move_mean, {mib} MiB float32 file"

        def in_memory():
            data = np.load(path)  # the whole file in RAM
            return nx.nanmean(nx.move_mean(data, 10, axis=0), axis=0)

        def streamed():
            d = nx.to_backend(np.load(path, mmap_mode="r"), "dask", chunks=(1024, 1024))
            return nx.to_numpy(nx.nanmean(nx.move_mean(d, 10, axis=0), axis=0))

        b.run("large", case, "numpy", in_memory, rows * 1024, memory=True, min_time=0.0, note="np.load + Bottleneck")
        b.run("large", case, "dask", streamed, rows * 1024, memory=True, min_time=0.0,
              note="memmap, 4 MiB chunks, threads")


def bench_random(b: Bench) -> None:
    n = 2**22 if not b.quick else 2**18
    for dtype in (np.float64, np.float32):
        case = f"normal 2^{n.bit_length() - 1} {np.dtype(dtype).name}"
        b.run("random", case, "numpy", lambda: nx.normal(n, seed=1, dtype=dtype), n)
        if _jax(b, "random", case):
            b.run("random", case, "jax", lambda: _block(nx.normal(n, seed=1, dtype=dtype, backend="jax")), n)
        if b.available("random", case, "dask"):
            b.run("random", case, "dask", lambda: nx.normal(n, seed=1, dtype=dtype, backend="dask").compute(), n,
                  note="default chunks, threads")


def bench_autodiff(b: Bench) -> None:
    def f(x):
        xp = nx.array_namespace(x)
        return xp.sum(xp.tanh(x) ** 2) + xp.sum(x[1:] * x[:-1])

    for p in ([12, 16, 20] if not b.quick else [12, 16]):
        x = b.rng.standard_normal(2**p)
        case = f"grad 2^{p}"
        b.run("autodiff", case, "axyvora", lambda: nx.grad(f)(x), x.size, note="NumPy input: Axyvora autograd")
        jb = _jax(b, "autodiff", case)
        if jb is None:
            continue
        import jax

        jx = nx.to_backend(x, "jax")
        b.run("autodiff", case, "jax", lambda: _block(nx.grad(f)(jx)), x.size, note="jax.grad, not jitted")
        compiled = jax.jit(nx.grad(f))
        t0 = time.perf_counter()
        _block(compiled(jx))
        first = (time.perf_counter() - t0) * 1e3
        b.run("autodiff", case, "jax", lambda: _block(compiled(jx)), x.size,
              note=f"jit(grad); first call {first:.0f} ms")


def bench_gpu(b: Bench) -> None:
    case = "GPU"
    if not b.available("gpu", case, "cupy"):
        b.add("gpu", case, "gpu_util", note="n/a: no NVIDIA GPU (NVML)" if not _gpu_util_available() else "")
        jb = nx.get_backend("jax")
        if jb.available() and not any(d["type"] in ("gpu", "tpu") for d in jb.devices()):
            b.skip("gpu", case, "jax", "JAX sees no GPU or TPU")
        return
    import cupy as cp

    n = 4096 if not b.quick else 1024
    x = b.rng.standard_normal((n, n)).astype(np.float32)
    b.run("gpu", f"matmul {n}x{n} float32", "numpy", lambda: nx.matmul(x, x), n * n)
    gx = nx.to_backend(x, "cupy")
    b.run("gpu", f"matmul {n}x{n} float32", "cupy", lambda: _block(nx.matmul(gx, gx)), n * n)
    m = 2**24
    a, c = b.rng.standard_normal(m).astype(np.float32), b.rng.standard_normal(m).astype(np.float32)
    ga, gc_ = nx.to_backend(a, "cupy"), nx.to_backend(c, "cupy")
    b.run("gpu", "elementwise 2^24 float32", "numpy", lambda: nx.evaluate(EXPRESSION, a=a, b=c), m)
    b.run("gpu", "elementwise 2^24 float32", "cupy", lambda: _block(nx.evaluate(EXPRESSION, a=ga, b=gc_)), m)
    big = b.rng.standard_normal(2**25).astype(np.float32)  # 128 MiB
    r = b.run("gpu", "host -> GPU 128 MiB", "cupy", lambda: _block(nx.to_backend(big, "cupy")), big.size)
    if r:
        b.rows[-1]["note"] = f"{128 / 1024 / (r['ms'] / 1e3):.1f} GiB/s"
    gbig = nx.to_backend(big, "cupy")
    r = b.run("gpu", "GPU -> host 128 MiB", "cupy", lambda: nx.to_numpy(gbig), big.size)
    if r:
        b.rows[-1]["note"] = f"{128 / 1024 / (r['ms'] / 1e3):.1f} GiB/s"
    gx = ga = gc_ = gbig = None  # release the GPU arrays before freeing the pool
    cp.get_default_memory_pool().free_all_blocks()


def bench_distributed(b: Bench) -> None:
    if not b.available("distributed", "pipeline", "dask"):
        return
    rows = 2**20 if not b.quick else 2**17
    x = b.rng.standard_normal((rows, 8))
    case = f"move_mean + nanstd, {rows * 8 * 8 // 2**20} MiB"
    b.run("distributed", case, "numpy", lambda: nx.nanstd(nx.move_mean(x, 20, axis=0), axis=0), x.size,
          note="in memory (Bottleneck)")
    d = nx.to_backend(x, "dask", chunks=(rows // 8, 8))
    lazy = nx.nanstd(nx.move_mean(d, 20, axis=0), axis=0)
    b.run("distributed", case, "dask", lambda: lazy.compute(), x.size, note="threaded scheduler, 8 chunks")
    try:
        from distributed import wait

        from axyvora.numeric import dask_backend as dkb

        for workers in (1, 2, 4):
            with dkb.local_cluster(n_workers=workers, threads_per_worker=1) as client, \
                    warnings.catch_warnings():
                # The array lives in this process, so the graph carries it to the workers on every
                # call; Dask warns about that. It is what the first row measures.
                warnings.filterwarnings("ignore", "Sending large graph", UserWarning)
                b.run("distributed", case, "dask", lambda: lazy.compute(), x.size,
                      note=f"local cluster, {workers} worker(s) x 1 thread; data sent with each call")
                held = client.persist(d)
                wait(held)
                remote = nx.nanstd(nx.move_mean(held, 20, axis=0), axis=0)
                b.run("distributed", case, "dask", lambda: remote.compute(), x.size,
                      note=f"local cluster, {workers} worker(s) x 1 thread; data already on the workers")
                held = remote = None
    except ImportError as e:
        b.skip("distributed", case, "dask", f"distributed is not installed ({e})")


_COMPILE_SCRIPT = textwrap.dedent("""
    import json, sys, time
    t0 = time.perf_counter()
    import numpy as np
    import axyvora.numeric as nx
    name = sys.argv[1]
    x = np.random.default_rng(0).standard_normal((2, 2**14))
    t1 = time.perf_counter()
    nx.move_mean(x, 10, axis=1, backend=name)
    t2 = time.perf_counter()
    for _ in range(3):
        nx.move_mean(x, 10, axis=1, backend=name)
    t3 = time.perf_counter()
    print(json.dumps({"first_ms": (t2 - t1) * 1e3, "steady_ms": (t3 - t2) / 3 * 1e3,
                      "backend": nx.last_dispatch().backend}))
""")


def bench_compile(b: Bench) -> None:
    for name in ("numba", "cython", "pythran"):
        if not b.available("compile", "first use", name):
            continue
        with tempfile.TemporaryDirectory() as cache:
            env = dict(os.environ, AXYVORA_CACHE_DIR=cache, NUMBA_CACHE_DIR=cache, PYTHONPATH=os.path.join(HERE, "..",
                                                                                                          "src"))
            for state in ("cold cache", "warm cache"):
                out = subprocess.run([sys.executable, "-c", _COMPILE_SCRIPT, name], capture_output=True, text=True,
                                     env=env, timeout=900)
                try:
                    r = json.loads(out.stdout.strip().splitlines()[-1])
                except (ValueError, IndexError):
                    b.add("compile", f"move_mean first call, {state}", name, note=f"failed: {out.stderr[-160:]}")
                    continue
                b.add("compile", f"move_mean first call, {state}", name, ms=r["first_ms"],
                      note=f"steady state {r['steady_ms']:.2f} ms; ran on {r['backend']}")
    if nx.get_backend("numba").available():
        a = b.rng.standard_normal(2**16)
        for i in range(3):
            text = f"a * {i + 2} + sin(a) ** 2"
            t0 = time.perf_counter()
            nx.evaluate(text, a=a, backend="numba")
            first = (time.perf_counter() - t0) * 1e3
            b.add("compile", "numba.vectorize of a new expression", "numba", ms=first, note=text)
    if nx.get_backend("jax").available():
        import jax

        x = nx.to_backend(b.rng.standard_normal(2**16), "jax")
        for i in range(3):
            fn = jax.jit(lambda v, i=i: (v * (i + 2) + jax.numpy.sin(v) ** 2).sum())
            t0 = time.perf_counter()
            _block(fn(x))
            b.add("compile", "jax.jit of a new function", "jax", ms=(time.perf_counter() - t0) * 1e3)


def bench_threads(b: Bench) -> None:
    counts = sorted({1, 2, 4, os.cpu_count() or 1})
    if nx.get_backend("numba").available():
        from axyvora.numeric import numba_backend

        x = b.rng.standard_normal((8, 2**17))
        previous = numba_backend.set_threads(1)
        try:
            for t in counts:
                numba_backend.set_threads(t)
                b.run("threads", "numba move_std w=50, 8 x 2^17", "numba", lambda: nx.move_std(x, 50, axis=1,
                                                                                               backend="numba"),
                      x.size, note=f"{t} thread(s)")
        finally:
            numba_backend.set_threads(previous)
    else:
        b.skip("threads", "numba", "numba", nx.get_backend("numba").unavailable_reason())
    if nx.get_backend("numexpr").available():
        from axyvora.numeric import numexpr_backend

        a, c = b.rng.standard_normal(2**22), b.rng.standard_normal(2**22)
        previous = numexpr_backend.set_threads(1)
        try:
            for t in counts:
                numexpr_backend.set_threads(t)
                b.run("threads", "numexpr expression 2^22", "numexpr",
                      lambda: nx.evaluate(EXPRESSION, a=a, b=c, backend="numexpr"), a.size, note=f"{t} thread(s)")
        finally:
            numexpr_backend.set_threads(previous)
    else:
        b.skip("threads", "numexpr", "numexpr", nx.get_backend("numexpr").unavailable_reason())


# -- analysis -------------------------------------------------------------------------------------------- #
def add_ratios(rows: list) -> None:
    """``vs_numpy``: NumPy's time divided by this row's (>1: faster), for rows with a NumPy baseline."""
    base = {}
    for r in rows:  # the first NumPy row of a case is its baseline
        key = (r["category"], r["case"])
        if r["backend"] == "numpy" and "ms" in r and key not in base:
            base[key] = r["ms"]
    for r in rows:
        ref = base.get((r["category"], r["case"]))
        if ref and "ms" in r and r["ms"] > 0:
            r["vs_numpy"] = ref / r["ms"]


def _ratio(rows, category, case, backend):
    for r in rows:
        if (r["category"], r["case"], r["backend"]) == (category, case, backend) and "vs_numpy" in r:
            return r["vs_numpy"]
    return None


def selection_checks(rows: list) -> list:
    """Compare automatic-selection thresholds with the crossovers measured in this run."""
    from axyvora.numeric import bottleneck_backend, numexpr_backend, scipy_backend

    checks = []
    sweep = [(int(r["case"].split()[0][2:]), r["vs_numpy"]) for r in rows if r["category"] == "elementwise"
             and r["backend"] == "numexpr" and r["case"].endswith("float64") and "vs_numpy" in r]
    if sweep:
        faster = [p for p, ratio in sorted(sweep) if ratio >= 1.1]
        cross = next((p for p, _ in sorted(sweep) if all(ratio >= 1.1 for q, ratio in sweep if q >= p)), None)
        auto = numexpr_backend.AUTO_MIN_SIZE.bit_length() - 1
        checks.append({"threshold": f"numexpr AUTO_MIN_SIZE = 2^{auto}",
                       "measured": f"NumExpr >= 1.1x NumPy from 2^{cross} on" if cross else
                       f"never consistently faster (faster at 2^{faster})",
                       "consistent": cross is not None and abs(cross - auto) <= 2,
                       "ratios": {f"2^{p}": round(r, 2) for p, r in sorted(sweep)}})
    fft = [(r["case"], r["n"], r["vs_numpy"]) for r in rows if r["category"] == "fft" and r["backend"] == "scipy"
           and "vs_numpy" in r]
    if fft:
        single, batch = scipy_backend.AUTO_MIN_SINGLE, scipy_backend.AUTO_MIN_SIZE

        def picked(case, n):
            return n >= (single if case.startswith("1 x") else batch)

        chosen = {c: round(v, 2) for c, n, v in fft if picked(c, n)}
        others = {c: round(v, 2) for c, n, v in fft if not picked(c, n)}
        checks.append({"threshold": f"scipy.fft for one transform of >= 2^{single.bit_length() - 1} points or a "
                                    f"batch of >= 2^{batch.bit_length() - 1} elements",
                       "measured": {"chosen": chosen, "not chosen": others},
                       # chosen cases must not be slower; declined ones must not leave much on the table
                       "consistent": all(v >= 1.0 for v in chosen.values()) and all(v < 1.25 for v in others.values())})
    red = {}
    for r in rows:
        if r["category"] == "reductions" and r["backend"] == "bottleneck" and "vs_numpy" in r and \
                r["case"].endswith("float64"):
            op, size = r["case"].split()[:2]
            red.setdefault(int(size[2:]), []).append(r["vs_numpy"])
    if red:
        wins = [p for p, ratios in sorted(red.items()) if statistics.median(ratios) >= 1.0]
        auto = bottleneck_backend.AUTO_MAX_SIZE.bit_length() - 1
        largest = max(wins) if wins else None
        checks.append({"threshold": f"bottleneck reductions up to AUTO_MAX_SIZE = 2^{auto}",
                       "measured": f"Bottleneck faster (median over ops) up to 2^{largest}" if wins
                       else "never faster",
                       "consistent": largest is not None and abs(largest - auto) <= 3,
                       "median_ratios": {f"2^{p}": round(statistics.median(v), 2) for p, v in sorted(red.items())}})
    return checks


# -- report --------------------------------------------------------------------------------------------- #
def _fmt(v, digits=3):
    if v is None:
        return ""
    if isinstance(v, float):
        if v == 0:
            return "0"
        return f"{v:.{digits}g}" if abs(v) < 1000 else f"{v:,.0f}"
    return str(v)


def markdown(report: dict) -> str:
    env = report["environment"]
    lines = [f"Machine: {env.get('processor') or env.get('machine')}, {env.get('cpu_count')} CPUs, Python "
             f"{env.get('python')}, NumPy {env.get('numpy')}; load average {_fmt(env.get('load_avg_1m'))}; "
             f"Low Power Mode: {env.get('low_power_mode')}.", ""]
    lines += [f"> {w}" for w in env.get("warnings", [])]
    lines.append("Versions: " + ", ".join(f"{k} {v}" for k, v in report["versions"].items() if v))
    for category in CATEGORIES:
        rows = [r for r in report["rows"] if r["category"] == category]
        if not rows:
            continue
        lines += ["", f"### {category}", "",
                  "| case | backend | ms | vs NumPy | CPU | traced MiB | note |",
                  "|---|---|---:|---:|---:|---:|---|"]
        for r in rows:
            vs = f"{r['vs_numpy']:.2f}x" if "vs_numpy" in r else ""
            lines.append(f"| {r['case']} | {r['backend']} | {_fmt(r.get('ms'))} | {vs} | {_fmt(r.get('cpu'), 2)} | "
                         f"{_fmt(r.get('traced_mib'))} | {r.get('note', '')} |")
    if report["checks"]:
        lines += ["", "### selection checks", ""]
        for c in report["checks"]:
            mark = "consistent" if c["consistent"] else "NOT consistent: re-tune"
            detail = {k: v for k, v in c.items() if k not in ("threshold", "consistent")}
            lines.append(f"- {c['threshold']}: {mark}. {json.dumps(detail)}")
    return "\n".join(lines)


def versions() -> dict:
    out = {}
    for name in ("numpy", "scipy", "numexpr", "bottleneck", "numba", "Cython", "pythran", "jax", "jaxlib", "dask",
                 "distributed", "xarray", "sympy", "cupy"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "?")
        except Exception:  # noqa: BLE001
            out[name] = None
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quick", action="store_true", help="shorter timings and smaller sizes")
    ap.add_argument("--only", help=f"comma-separated categories ({', '.join(CATEGORIES)})")
    ap.add_argument("--out", help="write the full report as JSON")
    ap.add_argument("--markdown", help="write the report as Markdown")
    args = ap.parse_args(argv)
    chosen = args.only.split(",") if args.only else list(CATEGORIES)
    unknown = set(chosen) - set(CATEGORIES)
    if unknown:
        ap.error(f"unknown categories: {', '.join(sorted(unknown))}")
    b = Bench(args.quick)
    for category in chosen:
        t0 = time.perf_counter()
        globals()[f"bench_{category}"](b)
        gc.collect()
        print(f"[{category}: {time.perf_counter() - t0:.1f} s]", file=sys.stderr, flush=True)
    add_ratios(b.rows)
    report = {"environment": environment(os.path.join(HERE, "..")), "versions": versions(), "quick": args.quick,
              "rows": b.rows, "checks": selection_checks(b.rows)}
    text = markdown(report)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1, default=str)
    if args.markdown:
        with open(args.markdown, "w") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
