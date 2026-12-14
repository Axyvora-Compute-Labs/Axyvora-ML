# Numerical backends (`axyvora.numeric`)

`axyvora.numeric` runs array computations on whichever numerical library suits the data and the
machine: NumPy, NumExpr, Bottleneck, SciPy, Numba, Cython, Pythran, CuPy, JAX and Dask, plus xarray
and SymPy integrations. It is one interface with explicit rules. The data decides the library family,
nothing is converted behind your back, automatic choices come from measurements, and every
optional library stays optional: without them everything runs on NumPy.

```python
import numpy as np
from axyvora import numeric as nx

x = np.random.default_rng(0).standard_normal((1000, 1000))
nx.evaluate("2*a + sin(a)**2", a=x)        # NumExpr when installed (from 2^14 elements), else NumPy
nx.move_std(x, 20, axis=1)                 # trailing, NaN-aware window: Bottleneck when installed
nx.nanmean(x, axis=0)                      # NumPy (its SIMD loops win at this size)
with nx.use_backend("numba"):              # compiled, multithreaded kernels: chosen explicitly
    nx.move_std(x, 20, axis=1)
nx.last_dispatch()                         # what ran, what was skipped and why
print(nx.report())                         # installed backends, versions, devices, memory
```

## Installing the backends

The core needs only NumPy. Since 0.3.0 `pip install axyvora-ml` installs every backend below but
`[gpu]` (on Windows, `[compile]` too), so `nx.report()` lists them as available. The extras still
work, for an install made with `--no-deps` or before 0.3.0:

| extra | adds | notes |
|---|---|---|
| `[cpu]` | NumExpr, Bottleneck, Numba, SciPy, psutil | wheels for Linux, macOS and Windows. Each Numba release supports a fixed NumPy range, so installing it can change your NumPy version; Intel Macs get Numba 0.62.1, the last release for them |
| `[compile]` | Cython, Pythran, setuptools | builds the kernels on first use: needs a C compiler (Cython) and a C++ compiler (Pythran) at run time |
| `[gpu]` | CuPy for CUDA 12 | Linux and Windows with an NVIDIA driver for CUDA 12. No macOS wheels, so the extra installs nothing there |
| `[ml]` | JAX and jaxlib (CPU) | for CUDA GPUs install `jax[cuda12]` as JAX documents; TPU VMs ship their own JAX. Intel Macs get JAX 0.4.38, the last release for them |
| `[distributed]` | Dask, distributed, xarray, pandas | |
| `[symbolic]` | SymPy | |
| `[all]` | every extra above except `[gpu]` | |

```bash
pip install "axyvora-ml[cpu] @ git+https://github.com/Axyvora-Compute-Labs/Axyvora-ML.git"
pip install -e ".[cpu,ml]"               # in a clone of the repository
```

[Installation](installation.md) covers pinned versions, release files and CPU-only or GPU setups.

The tested version ranges, Python versions and platforms are in [compatibility.md](compatibility.md).

## How a backend is chosen

**1. The data decides the family.** `backend_of(x)` reads the array's type without importing anything:

| input | family | backends |
|---|---|---|
| `numpy.ndarray`, `np.memmap`, lists | `numpy` | `numpy` (reference), `numexpr`, `bottleneck`, `scipy`, `numba`, `cython`, `pythran` |
| `cupy.ndarray` | `cupy` | `cupy` |
| `jax.Array` | `jax` | `jax` |
| `dask.array.Array` | `dask` | `dask` |

Arrays of different families in one call raise `BackendMismatch` ("nothing is converted
implicitly"). The one exception: NumPy operands next to Dask arrays join the Dask graph, which is
what Dask itself does.

**2. Automatic selection** (the default) tries, per operation, the backends in `nx.AUTO` order and
takes the first that is installed and accepts the input. Each threshold was measured on the
development machine; [numeric-benchmarks.md](numeric-benchmarks.md) has the numbers, and
`python benchmarks/numeric.py` re-measures them on yours.

| operation (NumPy arrays) | automatic choice | measured reason |
|---|---|---|
| `evaluate` | NumExpr from 2^14 elements | 2.3x NumPy at 2^14 and 3.8x to 5.1x from 2^16; 0.83x at 2^12 |
| `move_*` | Bottleneck | O(n) running windows; NumPy's reference recomputes every window (5x to 650x slower) |
| `nan*` reductions | Bottleneck up to 2^11 elements, then NumPy | Bottleneck has less call overhead (1.3x to 4.7x at 2^8 elements); NumPy 2's SIMD loops are up to 12x faster on larger arrays |
| `fft`, `rfft`, ... | SciPy for one transform of 2^12+ points or a batch of 2^14+ elements | 1.2x to 6.2x where chosen; smaller inputs are slower in SciPy (0.43x for 8 × 256 points) |
| `matmul`, random numbers | NumPy | |

Numba, Cython and Pythran compile code on first use, so they are **never chosen automatically**.

**3. Explicit selection** overrides the automatic choice, for one call, a block or the process:

```python
nx.move_mean(x, 20, backend="numba")
with nx.use_backend("cython"):          # this thread or asyncio task only
    ...
nx.set_backend("numba")                 # the whole process; nx.set_backend("auto") restores
```

**4. Fallback.** A selected backend that cannot run an operation (not installed, a dtype it does not
take, or an exception) is replaced by the family's reference backend, with one
`NumericFallbackWarning` per reason. With `strict=True` (`use_backend(name, strict=True)`,
`set_backend(name, strict=True)`) it raises `UnsupportedOperation` or `BackendUnavailable` instead.
`nx.last_dispatch()` reports what ran, what was requested, the skipped candidates with their
reasons, and the time taken.

## Converting between libraries

Conversion is always a call you write: `nx.to_backend(x, "jax")`, `nx.to_numpy(x)`. The `copy`
argument follows the array API: `None` shares memory when the libraries can, `True` never shares
and `False` raises `ConversionError` rather than copy.

| from to | memory | notes |
|---|---|---|
| NumPy to JAX (CPU) | shared through DLPack when C-contiguous and 64-byte aligned | XLA copies other buffers, so `copy=False` raises for them |
| JAX (CPU) to NumPy | a read-only view | JAX arrays are immutable |
| NumPy to Dask | not copied: the graph reads chunks of your array | memory-mapped files are read one chunk per task (Dask's own `from_array` would copy the input first) |
| NumPy and CuPy | always copied | host and GPU memory are separate; `copy=False` raises |
| CuPy and JAX on one GPU | DLPack | |
| NumPy and Axyvora tensors | shared | |

JAX disables 64-bit types by default and would silently round float64 data to float32.
`to_backend` refuses instead: call `nx.jax_backend.enable_x64()` first, or round explicitly with
`dtype=np.float32`. A result that shares memory with its input sees later writes to that input:
pass `copy=True` when the input will change.

`nx.array_namespace(x)` returns the matching module (`numpy`, `cupy`, `jax.numpy`, `dask.array`,
or `axyvora` for tensors), so one function body runs on every backend:

```python
def energy(x):
    xp = nx.array_namespace(x)
    return xp.sum(xp.tanh(x) ** 2)
```

## Operations

| function | NumPy family | CuPy | JAX | Dask |
|---|---|---|---|---|
| `matmul(a, b)` | BLAS | cuBLAS | XLA | blocked, lazy |
| `evaluate(expr, **arrays)` | NumPy, NumExpr, Numba ufunc | CUDA kernels | `jax.jit` | lazy |
| `sum mean std var min max`, `nan*` | NumPy, Bottleneck, Numba, Cython, Pythran | yes | yes | lazy |
| `move_sum mean std var min max` | NumPy reference, Bottleneck, Numba, Cython, Pythran | no | no | per chunk with overlap |
| `fft ifft rfft irfft` | `numpy.fft`, `scipy.fft` | cuFFT | XLA | lazy, rechunked along the axis |
| `normal uniform` | `numpy.random.Generator` | CuPy generator | `jax.random` | `dask.array.random` |

The same seed gives the same numbers on the same backend, not across backends: each library has
its own generator.

### Expressions

`evaluate("2*a + where(b > 0, sqrt(b), 0)", a=x, b=y)` accepts a small language: numbers, variable
names, `+ - * / **`, comparisons, `& | ~`, parentheses, `pi`, and the functions `sin cos tan
arcsin arccos arctan arctan2 sinh cosh tanh arcsinh arccosh arctanh exp expm1 log log10 log1p log2
sqrt abs floor ceil sign isnan isfinite isinf where maximum minimum hypot copysign`. Nothing else
parses, so untrusted text cannot reach attributes, indexing or calls outside that list.

Results have NumPy's dtype on every backend. NumPy computes a Python number next to float32 data in
float32, and NumExpr and Numba compute it in float64, so `a > 0.1` would disagree with NumPy where
`a == float32(0.1)`. Such numbers are therefore passed to them as float32 constants. Expressions
that NumExpr still types differently run on NumPy, with the reason in `last_dispatch()`. Examples:
`maximum`, `minimum`, `hypot` and `sign` of float32, `abs` of int32, int32 + float32.

On NumPy, `max_memory="512MB"` evaluates in blocks of rows so that temporaries stay within the
budget. Without it, expressions whose temporaries exceed a quarter of the available RAM are split
automatically. `out=` writes into an existing array (NumPy, NumExpr, Numba, CuPy).

### Moving windows

`move_mean(x, window, axis=-1, min_count=None, ddof=0)` and the other `move_*` functions follow
Bottleneck's semantics on every backend:

- the window at position `i` is `x[i-window+1 : i+1]`, shorter at the start;
- NaNs are skipped;
- a position with fewer than `min_count` values (default `window`) is NaN, and so is a `std`/`var`
  with `ddof` values or fewer;
- float32 input gives float32, integer input gives float64.

The NumPy reference sums every window in float64 (exact, O(n·window)). The accelerators keep running
sums (O(n)), which has a limit: when the mean is far larger than the spread, the running variance
loses relative accuracy. Data with an offset of 1e6 and a spread of 1e-3 gave relative errors of 1e-5
to 8e-5 in Bottleneck, Numba, Cython and Pythran alike. Subtract a typical value first (`x - x[0]`)
for such data.

Bottleneck keeps float32 sums in float32, which drifts: a 20-value moving mean was off by 8e-5 for
values near 3. This backend therefore computes float32 `move_sum/mean/std/var` in float64 blocks of
at most 8 MiB, which is 8 % to 29 % slower and accurate to float32 rounding. For the same reason it
declines float32 `nansum/nanmean/nanstd/nanvar`, where its relative error was 1.8e-5 to 1.8e-3
against NumPy's 1e-9, and NumPy runs them.

## Compiled backends: Numba, Cython, Pythran

The three share one set of loop kernels (`_kernels.py`, and `_kernels.pyx` for Cython). Rows, and
long rows cut into chunks, are the units of work, and their partial results are merged exactly
(Chan's formula for moments).

| | Numba | Cython | Pythran |
|---|---|---|---|
| first use (cold cache) | 0.7 to 0.8 s JIT | 5.7 to 6.6 s C build | 8.0 to 8.8 s C++ build |
| later processes (warm cache) | 0.12 to 0.14 s | 0.08 to 0.10 s | 0.02 to 0.05 s |
| threads | all cores (`numba_backend.set_threads`) | one (no OpenMP in Apple clang) | one |
| cache | `NUMBA_CACHE_DIR` or next to the module | `$AXYVORA_CACHE_DIR/numeric/cython` | `$AXYVORA_CACHE_DIR/numeric/pythran` |

`AXYVORA_CACHE_DIR` defaults to `~/.cache/axyvora`. A build that fails, for example because there is
no compiler, makes the backend unavailable with the compiler's message; it never breaks the import.

Where they help ([numeric-benchmarks.md](numeric-benchmarks.md) has every row):

- **Moving windows** (4 × 2^16 values): Numba is 9x to 890x the NumPy reference and 1.3x to 3.4x
  Bottleneck. Cython and Pythran are 2.4x to 204x the reference, but 0.3x to 0.7x Bottleneck.
- **Reductions on 2^20 or more elements**: Numba's threads beat NumPy 2.1x to 3.8x for `nansum`,
  `nanmean` and `nanstd`, but not for `nanmax`. Cython and Pythran loops are serial and scalar:
  NumPy's SIMD reductions are 1.4x to 2.9x faster than them, and 5x to 12x for `nanmax`.
- **Small inputs**: NumPy, or Bottleneck up to 2^11 elements.

Your own kernels:

```python
@nx.jit(backend="numba", parallel=True)          # numba.njit
def total(v):
    ...

mod = nx.pythran_backend.compile_module('''
#pythran export rms(float64[:])
import numpy as np
def rms(x):
    return np.sqrt(np.mean(x * x))
''')                                              # cached by source hash
```

`nx.jit(fn)` without a backend picks the compiler from the first call's arguments: Numba for NumPy
arrays, `jax.jit` for JAX arrays. NumPy code that Numba cannot compile runs uncompiled, with a
warning.

## GPUs: CuPy and JAX

```python
xb = nx.best_backend()                   # "cupy" with a CUDA GPU, "jax" if JAX sees a GPU/TPU, else "numpy"
a = nx.to_backend(host_array, xb)        # explicit copy to the device
y = nx.matmul(a, a)                      # runs where the data is
host = nx.to_numpy(y)                    # explicit copy back
nx.to_backend(host_array, "cupy", device="cuda:1")
nx.cupy_backend.set_memory_limit(fraction=0.8); nx.cupy_backend.free_memory()
```

Without a usable CUDA device the CuPy backend reports itself unavailable and `best_backend()`
returns `"numpy"`, so the same code runs on the CPU. The GPU code paths are written against CuPy's
documented API and are covered by `tests/test_numeric_gpu.py`, which the self-hosted GPU workflow
runs. The machine this release was developed on has no NVIDIA GPU, so they have not been run here.

## JAX: transforms, devices, sharding

`nx.grad`, `nx.value_and_grad`, `nx.jit` and `nx.vmap` use JAX's transforms for JAX arrays and
Axyvora's autograd for NumPy arrays. A function written with `array_namespace` gets the same
gradient from both:

```python
g = nx.grad(energy)(np.array([0.5, -1.0]))                    # Axyvora autograd, NumPy result
g = nx.grad(energy)(nx.to_backend(np.float32([0.5, -1.0]), "jax"))  # jax.grad, JAX result
```

`nx.jax_backend.shard(x, axis=0)` splits an array over all JAX devices, and `jax.jit` functions
then run on every device in parallel. `pmap`, `mesh` and `device_count` are also there. These were
tested on four virtual CPU devices (`XLA_FLAGS=--xla_force_host_platform_device_count=4`), not on
GPUs or TPUs. `nx.optimize.minimize(f, x0)` minimises with automatic gradients: L-BFGS-B via SciPy,
or Adam and gradient descent, which stay in JAX for JAX inputs.

## Dask and xarray

Operations on Dask arrays return Dask arrays and compute nothing until `.compute()` or `to_numpy`.
Moving windows use `map_overlap`, so windows that cross chunk borders give the in-memory result.
FFTs rechunk the transformed axis lazily.

```python
big = np.load("series.npy", mmap_mode="r")                 # larger than RAM
d = nx.to_backend(big, "dask", chunks=(1_000_000, 8))      # reads one chunk per task
result = nx.to_numpy(nx.nanstd(nx.move_mean(d, 50, axis=0), axis=0))

with nx.dask_backend.local_cluster(n_workers=4) as client:   # or connect("tcp://scheduler:8786")
    result = nx.to_numpy(...)                                # runs on the cluster
```

For NumPy memmaps, `nx.blockwise(fn, *arrays, out=..., max_memory="256MB")` applies a row-wise
function block by block without Dask.

`nx.labeled` covers the usual first steps of gridded-data analysis with plain xarray objects:

```python
from axyvora.numeric import labeled as lb
ds = lb.example_dataset()                        # synthetic monthly temperatures: not real data
t = lb.chunk(ds["temperature"], {"time": 24})    # Dask-backed, lazy
series = lb.area_weighted_mean(lb.anomalies(t))  # cos(latitude)-weighted mean of the anomalies
lb.rolling(series, "time", 12).compute()
lb.trend(lb.area_weighted_mean(ds["temperature"]))   # degrees per year
```

xarray would turn a JAX array into NumPy silently, so `lb.labeled` refuses JAX arrays.

## SymPy

```python
import sympy as sp
x, y = sp.symbols("x y")
f = sp.sin(x) * sp.exp(-y**2)
fn = nx.symbolic.lambdify(f, (x, y), backend="jax")   # numpy, jax, cupy, numexpr, dask, axyvora
text = nx.symbolic.to_expression(f)                   # "(sin(x) * exp(...))" for nx.evaluate
df = nx.symbolic.lambdify(nx.symbolic.gradient(f, (x, y)), (x, y))   # a cross-check for autodiff
```

## Lightweight alternatives

RustyNum and tinynumpy were installed and measured as possible light backends, and neither became
one. The details are in `nx.lightweight.EVALUATION`.

- **RustyNum 0.1.7** exchanges data with NumPy only through Python lists. Moving one million values
  in took 43 ms and out 68 ms, against 0.5 ms for NumPy's mean of them. It has no Python 3.14
  wheels, and its last release was in May 2025. `to_rustynum`/`from_rustynum` are explicit
  converters only.
- **tinynumpy 1.2.1** (last release 2016) raises `TypeError` on `a + a` under Python 3.13.

NumPy is the light, standard fallback.

## Memory

`nx.host_memory()` reports total and available RAM (psutil, else the OS). `nx.memory_info()` adds
GPU memory. `nx.devices()` lists the CPU, CUDA GPUs, JAX devices and Dask workers. A local cluster
with thread workers runs without Dask's per-worker memory limit unless you pass one. Every worker
would measure the memory of the whole process and pause at 80 % of its own share: with 200 MiB per
worker in a 179 MiB process, a 64 MiB pipeline took 22 s instead of 0.11 s.

## Known limits

- GPU paths (CuPy, JAX on GPU or TPU, multi-node Dask) have not been run on hardware in this
  release. They are marked *Partial* in the [feature tracker](feature-tracker.md).
- O(n) moving `std`/`var` lose relative accuracy on data with a large offset (see above).
- Numba pins NumPy ranges, and Pythran on Windows needs clang-cl. The `[compile]` backends need a
  compiler at run time.
- The automatic thresholds come from one machine, an Apple M2 running in Low Power Mode. Re-run
  `python benchmarks/numeric.py` on yours.
