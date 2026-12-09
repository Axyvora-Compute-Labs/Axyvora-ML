# Numeric backend benchmarks

What each backend of [`axyvora.numeric`](numeric.md) gains or loses against NumPy, measured with
`benchmarks/numeric.py` on 2026-12-09. Every number on this page comes from that run unless it says
otherwise. The full tables are at the end, including the rows where a backend was slower.

```bash
python benchmarks/numeric.py                      # every category, about 2 minutes
python benchmarks/numeric.py --quick              # smaller sizes, shorter timings
python benchmarks/numeric.py --only fft,moving --out numeric.json --markdown numeric.md
```

## Machine and method

| | |
|---|---|
| machine | Apple M2, 8 cores (4 performance, 4 efficiency), macOS 26.3.1 |
| state | Low Power Mode on; load average 3.3 when the run started (other programs were running) |
| Python, NumPy | Python 3.13.5, NumPy 2.5.5 with Apple Accelerate as its BLAS |
| backends | SciPy 1.18.1, NumExpr 2.14.2, Bottleneck 1.6.1, Numba 0.68.1, Cython 3.3.2, Pythran 0.19.0, JAX 0.12.1, Dask and distributed 2026.11.0, xarray 2026.12.0, SymPy 1.14.0 |
| not available | CuPy, an NVIDIA GPU, a TPU, a second machine |

Low Power Mode clocks the CPU down and the other programs compete for it, so absolute times are
inflated and noisy. Ratios between backends, measured on the same input moments apart, carry over
better. Run the script on your own machine before relying on any number here.

How each row is measured:

- **Time**: the median wall time of calls through the public API, so dispatch is included. Each row
  gets two untimed calls, then timed calls for at least 0.3 s (at least three). The slow NumPy
  references for moving windows are timed once.
- **vs NumPy**: the time of the first NumPy row of the same case divided by this row's time. Above
  1 means faster than NumPy.
- **CPU**: process CPU time divided by wall time over the timed calls. 1 means one busy core, 8 all
  eight.
- **traced MiB**: the peak traced by `tracemalloc` during one call. It sees NumPy's allocations. It
  does not see XLA's, Numba's runtime's or NumExpr's internal buffers, or the pages of a
  memory-mapped file.
- **GPU utilisation**: sampled through NVML while the timed calls run, when there is an NVIDIA GPU.
  There was none.
- **Compile overhead**: the first call in a fresh process, with an empty cache (cold) and with the
  cache an earlier process left (warm).
- JAX rows convert the input once, outside the timing, and wait for each result
  (`block_until_ready`). Rows with float64 data turn on JAX's x64 mode.

## Where a backend helped

| work | backend | against NumPy | chosen automatically |
|---|---|---|---|
| element-wise expression (`evaluate`) | NumExpr | 2.3x at 2^14 elements, 3.8x to 5.1x from 2^16, 2.2x for float32 at 2^20; 0.83x at 2^12 | yes, from 2^14 elements |
| | Numba | 1.8x at 2^14, 3.0x to 4.8x from 2^16; 0.62x at 2^12 | no: it compiles |
| | JAX `jit`, on JAX arrays | 3.1x from 2^16 | no: needs JAX arrays |
| FFT | SciPy, all cores | 1.5x for one 2^12-point transform, rising to 5.1x at 2^20; 1.2x to 6.2x for batches of 2^14 or more elements | yes |
| moving windows, 4 × 2^16 values | Numba | 9x to 888x the exact reference; 1.3x to 3.4x Bottleneck | no: it compiles |
| | Bottleneck | 5.4x to 646x the exact reference | yes |
| `nan*` reductions up to 2^11 elements | Bottleneck | 1.3x to 4.7x at 2^8; median 1.45x at 2^11 | yes |
| `nansum`, `nanmean`, `nanstd` from 2^20 elements | Numba, threaded | 2.1x to 3.8x | no: it compiles |
| | JAX, on JAX arrays | 2.0x to 4.6x at 2^20 | no |
| expression over two 64 MiB arrays | NumExpr | 5.5x, with 64 MiB traced against NumPy's 192 MiB | yes |
| moving mean, then column means, of a 256 MiB file | Dask over a memmap | 1.7x, with 151 MiB traced against 896 MiB for loading the file | no: pass a Dask array |
| moving mean and std, 64 MiB in memory | Dask, threaded scheduler | 1.96x | no: pass a Dask array |
| gradient of a function of 2^20 values | `jax.jit(jax.grad(f))` | 2.09 ms against 10.8 ms for Axyvora's autograd on NumPy arrays; the first call compiled for 44 ms | no |

The moving-window reference is NumPy computing every window exactly, in float64, which costs
O(n·window). The other backends keep running sums, which cost O(n). That is why the ratios grow
with the window: Numba is 9x to 72x the reference at a window of 20 and 194x to 888x at 500.

The 896 MiB of the in-memory path is NumPy's: the loaded file (256 MiB), the moving mean (256 MiB),
and the copy and mask that `np.nanmean` makes to replace NaNs (320 MiB). `nx.nanmean` peaks exactly
where `np.nanmean` does.

### Threads

Numba's `move_std` (window 50) over 8 × 2^17 values, and NumExpr's expression over 2^22 values:

| threads | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| Numba | 17.5 ms | 8.79 ms | 4.50 ms | 2.79 ms (6.3x) |
| NumExpr | 80.1 ms | 38.7 ms | 19.6 ms | 13.9 ms (5.8x) |

Both scale almost linearly up to the four performance cores; the four efficiency cores add less.
The 8-thread times vary most between runs (Numba took 2.29 ms in the previous run).

### Compile overhead

The first call of `move_mean` in a new process, then the average of the next three calls:

| | Numba | Cython | Pythran |
|---|---:|---:|---:|
| first call, cold cache | 0.72 s | 5.7 s | 8.0 s |
| first call, warm cache | 0.14 s | 0.08 s | 0.02 s |
| next calls | 0.20 to 0.24 ms | 0.27 ms | 0.20 to 0.30 ms |

Compiling a new expression with `numba.vectorize` took 50 to 84 ms, and `jax.jit` of a new function
6 to 17 ms. Both are cached per expression or function. Compiling is why automatic selection never
picks Numba, Cython or Pythran.

## Where nothing helped

These are results too, and some of them set the defaults:

- **Matrix multiplication.** NumPy calls Accelerate. JAX ran at 0.26x to 0.68x its speed and Dask
  (4 chunks) at 0.39x to 0.78x. `matmul` stays on NumPy.
- **Random numbers.** JAX's `normal` ran at 0.45x to 0.51x NumPy's speed, Dask's at 0.94x. NumPy
  stays the default.
- **Cython and Pythran reductions**: 0.35x to 0.71x NumPy's speed, and 0.08x to 0.19x for `nanmax`.
  Their loops are serial and scalar, while NumPy 2's reductions use SIMD. They run only when asked
  for. For moving windows they were 0.30x to 0.69x Bottleneck's speed.
- **Bottleneck reductions above 2^11 elements**: 0.08x to 0.95x NumPy's speed. This is where
  automatic selection stops using it.
- **Numba reductions on small arrays**: 0.09x to 0.41x at 2^14 elements, from starting threads.
  `nanmax` stayed slower than NumPy at every size (0.37x at 2^20, 0.75x at 2^22).
- **Small FFTs**: SciPy ran at 0.43x for 8 × 256 points and 0.97x for one 2^8-point transform; both
  stay on NumPy. JAX ran single transforms at 0.35x to 0.83x.
- **Dask clusters on one machine.** The 64 MiB pipeline took 94 ms on a local cluster of 4 thread
  workers that already held the data, 114 ms with 2 and 136 ms with 1, against 86 ms for NumPy and
  44 ms for Dask's threaded scheduler. Sending the data with each call added 19 to 90 ms. A cluster
  pays for its scheduler and for passing data between workers, even inside one process. On one
  machine, use the threaded scheduler unless you need what a cluster adds: a dashboard, spilling to
  disk, or more machines later.
- **Blockwise NumPy (`max_memory`)** cut the expression's traced memory from 192 MiB to 76 MiB at
  0.90x the speed. It saves memory, not time.
- **Accurate float32 moving sums in Bottleneck.** Running them in float64 blocks costs 1.29x the
  float64 time for `move_mean` and 1.08x for `move_std`. That is the price of the accuracy described
  in [Moving windows](numeric.md#moving-windows).
- **JAX `grad` without `jit`**: 3.1 ms at 2^12 values, against 0.20 ms for Axyvora's autograd. JAX
  pays off once jitted, or from about 2^20 values.

### Accuracy in the run

The `nansum` of 2^20 float32 values had a relative error of 3.1e-08 against a float64 sum, both in
NumPy and in Numba. Bottleneck declined float32 sums and NumPy ran instead, as the row's note says:
its float32 accumulator was off by 1.8e-5 to 1.8e-3 when that policy was set.

## Automatic selection, checked against this run

The script ends by comparing each threshold that automatic selection uses with the crossover it
has just measured:

| threshold | measured | verdict |
|---|---|---|
| NumExpr from 2^14 elements (`numexpr_backend.AUTO_MIN_SIZE`) | 0.83x at 2^12, 2.33x at 2^14, 3.8x to 5.1x above | consistent |
| SciPy for one transform of 2^12 or more points, or a batch of 2^14 or more elements (`scipy_backend.AUTO_MIN_SINGLE`, `AUTO_MIN_SIZE`) | 1.24x to 6.15x where it is chosen; 0.97x and 0.43x where it is not | consistent |
| Bottleneck reductions up to 2^11 elements (`bottleneck_backend.AUTO_MAX_SIZE`) | median 2.29x at 2^8 and 1.45x at 2^11; 0.43x to 0.71x above | consistent |

The thresholds were set from earlier runs on this machine, and this run confirms them. A machine
with other cores or another BLAS may cross over elsewhere: this check is how to find out.

## Run-to-run variation

The previous full run, seven minutes earlier with a load average of 4.5, also found every threshold
consistent, and most ratios moved by less than 10 %. The largest changes:

| row | previous run | this run |
|---|---:|---:|
| Numba `move_max`, window 20, float64 | 1.10 ms | 2.14 ms |
| Numba `move_std`, 8 threads | 2.29 ms | 2.79 ms |
| NumExpr, 2^22 elements | 20.5 ms (3.46x) | 16.0 ms (4.43x) |
| Dask over the 256 MiB memmap | 149 ms (2.14x) | 185 ms (1.70x) |
| JAX `matmul`, 1024 × 1024 float32 | 6.6 ms | 9.4 ms |

## Not measured

- **GPUs.** CuPy was not installed and the machine has no NVIDIA GPU, so the `gpu` rows say
  "skipped" and GPU utilisation says "n/a". JAX saw only the CPU. To fill them in, install the
  `[gpu]` extra (and `jax[cuda12]` for JAX) on a CUDA machine and run
  `python benchmarks/numeric.py --only gpu`.
- **TPUs and multi-machine Dask clusters**: none were available.
- **Linux and Windows timings**: these numbers are from macOS. CI runs the numeric tests on all
  three systems, but not the benchmarks.

## Full results

Generated by the run above: `python benchmarks/numeric.py --markdown numeric.md`.


### matmul

| case | backend | ms | vs NumPy | CPU | traced MiB | note |
|---|---|---:|---:|---:|---:|---|
| 256x256 float64 | numpy | 0.156 | 1.00x | 1 | 0.501 |  |
| 256x256 float64 | jax | 0.407 | 0.38x | 3.6 |  |  |
| 256x256 float32 | numpy | 0.0578 | 1.00x | 1 | 0.251 |  |
| 256x256 float32 | jax | 0.226 | 0.26x | 3.2 |  |  |
| 1024x1024 float64 | numpy | 9.99 | 1.00x | 1 | 8 |  |
| 1024x1024 float64 | jax | 14.7 | 0.68x | 4.2 |  |  |
| 1024x1024 float64 | dask | 12.8 | 0.78x | 4.2 |  | 4 chunks, threads |
| 1024x1024 float32 | numpy | 2.5 | 1.00x | 0.98 | 4 |  |
| 1024x1024 float32 | jax | 9.4 | 0.27x | 4.4 |  |  |
| 1024x1024 float32 | dask | 6.35 | 0.39x | 2.4 |  | 4 chunks, threads |

### elementwise

| case | backend | ms | vs NumPy | CPU | traced MiB | note |
|---|---|---:|---:|---:|---:|---|
| 2^12 float64 | numpy | 0.0757 | 1.00x | 1 |  |  |
| 2^12 float64 | numexpr | 0.0908 | 0.83x | 2.1 |  |  |
| 2^12 float64 | numba | 0.122 | 0.62x | 2.7 |  |  |
| 2^14 float64 | numpy | 0.292 | 1.00x | 1 |  |  |
| 2^14 float64 | numexpr | 0.125 | 2.33x | 4 |  |  |
| 2^14 float64 | numba | 0.161 | 1.82x | 3.2 |  |  |
| 2^16 float64 | numpy | 1.11 | 1.00x | 1 |  |  |
| 2^16 float64 | numexpr | 0.292 | 3.79x | 5.9 |  |  |
| 2^16 float64 | numba | 0.355 | 3.12x | 4.3 |  |  |
| 2^16 float64 | jax | 0.358 | 3.09x | 2.8 |  | jit |
| 2^18 float64 | numpy | 4.39 | 1.00x | 1 |  |  |
| 2^18 float64 | numexpr | 0.904 | 4.86x | 6.9 |  |  |
| 2^18 float64 | numba | 1.46 | 3.00x | 4.2 |  |  |
| 2^18 float64 | jax | 1.44 | 3.05x | 2.9 |  | jit |
| 2^20 float64 | numpy | 17.7 | 1.00x | 1 | 24 |  |
| 2^20 float64 | numexpr | 3.51 | 5.06x | 6.1 | 8.01 |  |
| 2^20 float64 | numba | 3.69 | 4.81x | 4.3 | 8 |  |
| 2^20 float64 | jax | 5.77 | 3.07x | 2.8 |  | jit |
| 2^22 float64 | numpy | 70.7 | 1.00x | 1 | 96 |  |
| 2^22 float64 | numexpr | 16 | 4.43x | 5.8 | 32 |  |
| 2^22 float64 | numba | 23.4 | 3.02x | 4.5 | 32 |  |
| 2^22 float64 | jax | 22.8 | 3.10x | 3 |  | jit |
| 2^20 float32 | numpy | 7.49 | 1.00x | 1 |  |  |
| 2^20 float32 | numexpr | 3.44 | 2.18x | 5.2 |  |  |
| 2^20 float32 | numba | 3.42 | 2.19x | 4.6 |  |  |

### fft

| case | backend | ms | vs NumPy | CPU | traced MiB | note |
|---|---|---:|---:|---:|---:|---|
| 1 x 2^8 | numpy | 0.0118 | 1.00x | 1 |  |  |
| 1 x 2^8 | scipy | 0.0122 | 0.97x | 1 |  | workers=all cores |
| 1 x 2^8 | jax | 0.0333 | 0.35x | 1.8 |  |  |
| 1 x 2^12 | numpy | 0.0521 | 1.00x | 1 |  |  |
| 1 x 2^12 | scipy | 0.0346 | 1.51x | 1 |  | workers=all cores |
| 1 x 2^12 | jax | 0.0742 | 0.70x | 1.3 |  |  |
| 1 x 2^14 | numpy | 0.226 | 1.00x | 1 |  |  |
| 1 x 2^14 | scipy | 0.127 | 1.78x | 0.99 |  | workers=all cores |
| 1 x 2^14 | jax | 0.271 | 0.83x | 1.1 |  |  |
| 1 x 2^16 | numpy | 0.965 | 1.00x | 1 |  |  |
| 1 x 2^16 | scipy | 0.326 | 2.96x | 2 |  | workers=all cores |
| 1 x 2^16 | jax | 1.16 | 0.83x | 1 |  |  |
| 1 x 2^20 | numpy | 23.9 | 1.00x | 1 |  |  |
| 1 x 2^20 | scipy | 4.69 | 5.10x | 3.3 |  | workers=all cores |
| 1 x 2^20 | jax | 29.8 | 0.80x | 1 |  |  |
| 8 x 256 | numpy | 0.0185 | 1.00x | 1 |  |  |
| 8 x 256 | scipy | 0.0435 | 0.43x | 1.5 |  | workers=all cores |
| 8 x 256 | jax | 0.0475 | 0.39x | 1.5 |  |  |
| 16 x 1024 | numpy | 0.105 | 1.00x | 1 |  |  |
| 16 x 1024 | scipy | 0.0849 | 1.24x | 1.5 |  | workers=all cores |
| 16 x 1024 | jax | 0.129 | 0.81x | 1.2 |  |  |
| 64 x 512 | numpy | 0.157 | 1.00x | 1 |  |  |
| 64 x 512 | scipy | 0.0935 | 1.68x | 2.4 |  | workers=all cores |
| 64 x 512 | jax | 0.112 | 1.40x | 2.8 |  |  |
| 256 x 1024 | numpy | 1.47 | 1.00x | 1 |  |  |
| 256 x 1024 | scipy | 0.281 | 5.22x | 3.5 |  | workers=all cores |
| 256 x 1024 | jax | 0.422 | 3.47x | 4 |  |  |
| 1024 x 1024 | numpy | 6.02 | 1.00x | 1 |  |  |
| 1024 x 1024 | scipy | 0.979 | 6.15x | 4.9 |  | workers=all cores |
| 1024 x 1024 | jax | 2.54 | 2.37x | 4.1 |  |  |

### reductions

| case | backend | ms | vs NumPy | CPU | traced MiB | note |
|---|---|---:|---:|---:|---:|---|
| nansum 2^8 float64 | numpy | 0.00908 | 1.00x | 1 |  |  |
| nansum 2^8 float64 | bottleneck | 0.00517 | 1.76x | 1 |  |  |
| nanmean 2^8 float64 | numpy | 0.0145 | 1.00x | 1 |  |  |
| nanmean 2^8 float64 | bottleneck | 0.00513 | 2.82x | 1 |  |  |
| nanstd 2^8 float64 | numpy | 0.0283 | 1.00x | 1 |  |  |
| nanstd 2^8 float64 | bottleneck | 0.006 | 4.71x | 1 |  |  |
| nanmax 2^8 float64 | numpy | 0.00658 | 1.00x | 1 |  |  |
| nanmax 2^8 float64 | bottleneck | 0.00508 | 1.30x | 1 |  |  |
| nansum 2^11 float64 | numpy | 0.0103 | 1.00x | 1 |  |  |
| nansum 2^11 float64 | bottleneck | 0.00975 | 1.06x | 1 |  |  |
| nanmean 2^11 float64 | numpy | 0.0182 | 1.00x | 1 |  |  |
| nanmean 2^11 float64 | bottleneck | 0.00983 | 1.85x | 1 |  |  |
| nanstd 2^11 float64 | numpy | 0.0363 | 1.00x | 1 |  |  |
| nanstd 2^11 float64 | bottleneck | 0.0161 | 2.26x | 1 |  |  |
| nanmax 2^11 float64 | numpy | 0.00692 | 1.00x | 1 |  |  |
| nanmax 2^11 float64 | bottleneck | 0.00879 | 0.79x | 1 |  |  |
| nansum 2^14 float64 | numpy | 0.026 | 1.00x | 1 |  |  |
| nansum 2^14 float64 | bottleneck | 0.0467 | 0.56x | 1 |  |  |
| nansum 2^14 float64 | numba | 0.124 | 0.21x | 2.3 |  |  |
| nansum 2^14 float64 | cython | 0.0572 | 0.45x | 1 |  |  |
| nansum 2^14 float64 | pythran | 0.0566 | 0.46x | 1 |  |  |
| nanmean 2^14 float64 | numpy | 0.0407 | 1.00x | 1 |  |  |
| nanmean 2^14 float64 | bottleneck | 0.0467 | 0.87x | 1 |  |  |
| nanmean 2^14 float64 | numba | 0.124 | 0.33x | 2.3 |  |  |
| nanmean 2^14 float64 | cython | 0.0575 | 0.71x | 1 |  |  |
| nanmean 2^14 float64 | pythran | 0.0573 | 0.71x | 1 |  |  |
| nanstd 2^14 float64 | numpy | 0.0924 | 1.00x | 0.9 |  |  |
| nanstd 2^14 float64 | bottleneck | 0.0968 | 0.95x | 0.99 |  |  |
| nanstd 2^14 float64 | numba | 0.225 | 0.41x | 1.8 |  |  |
| nanstd 2^14 float64 | cython | 0.154 | 0.60x | 1 |  |  |
| nanstd 2^14 float64 | pythran | 0.154 | 0.60x | 1 |  |  |
| nanmax 2^14 float64 | numpy | 0.0102 | 1.00x | 1 |  |  |
| nanmax 2^14 float64 | bottleneck | 0.0385 | 0.26x | 0.97 |  |  |
| nanmax 2^14 float64 | numba | 0.109 | 0.09x | 2.4 |  |  |
| nanmax 2^14 float64 | cython | 0.0543 | 0.19x | 0.82 |  |  |
| nanmax 2^14 float64 | pythran | 0.0536 | 0.19x | 1 |  |  |
| nansum 2^17 float64 | numpy | 0.128 | 1.00x | 1 |  |  |
| nansum 2^17 float64 | bottleneck | 0.338 | 0.38x | 1 |  |  |
| nansum 2^17 float64 | numba | 0.17 | 0.76x | 3.5 |  |  |
| nansum 2^17 float64 | cython | 0.349 | 0.37x | 1 |  |  |
| nansum 2^17 float64 | pythran | 0.349 | 0.37x | 1 |  |  |
| nanmean 2^17 float64 | numpy | 0.185 | 1.00x | 1 |  |  |
| nanmean 2^17 float64 | bottleneck | 0.339 | 0.55x | 0.99 |  |  |
| nanmean 2^17 float64 | numba | 0.178 | 1.04x | 2.6 |  |  |
| nanmean 2^17 float64 | cython | 0.35 | 0.53x | 1 |  |  |
| nanmean 2^17 float64 | pythran | 0.349 | 0.53x | 1 |  |  |
| nanstd 2^17 float64 | numpy | 0.479 | 1.00x | 0.91 |  |  |
| nanstd 2^17 float64 | bottleneck | 0.746 | 0.64x | 0.99 |  |  |
| nanstd 2^17 float64 | numba | 0.366 | 1.31x | 3.7 |  |  |
| nanstd 2^17 float64 | cython | 1.09 | 0.44x | 1 |  |  |
| nanstd 2^17 float64 | pythran | 1.1 | 0.44x | 0.97 |  |  |
| nanmax 2^17 float64 | numpy | 0.0277 | 1.00x | 1 |  |  |
| nanmax 2^17 float64 | bottleneck | 0.272 | 0.10x | 1 |  |  |
| nanmax 2^17 float64 | numba | 0.147 | 0.19x | 3.2 |  |  |
| nanmax 2^17 float64 | cython | 0.287 | 0.10x | 1 |  |  |
| nanmax 2^17 float64 | pythran | 0.287 | 0.10x | 1 |  |  |
| nansum 2^20 float64 | numpy | 0.945 | 1.00x | 1 |  |  |
| nansum 2^20 float64 | bottleneck | 2.68 | 0.35x | 1 |  |  |
| nansum 2^20 float64 | numba | 0.444 | 2.13x | 5.5 |  |  |
| nansum 2^20 float64 | cython | 2.69 | 0.35x | 1 |  |  |
| nansum 2^20 float64 | pythran | 2.7 | 0.35x | 1 |  |  |
| nansum 2^20 float64 | jax | 0.245 | 3.86x | 3.3 |  |  |
| nanmean 2^20 float64 | numpy | 1.35 | 1.00x | 1 |  |  |
| nanmean 2^20 float64 | bottleneck | 2.69 | 0.50x | 0.99 |  |  |
| nanmean 2^20 float64 | numba | 0.446 | 3.03x | 5.4 |  |  |
| nanmean 2^20 float64 | cython | 2.7 | 0.50x | 1 |  |  |
| nanmean 2^20 float64 | pythran | 2.7 | 0.50x | 1 |  |  |
| nanmean 2^20 float64 | jax | 0.677 | 1.99x | 3.6 |  |  |
| nanstd 2^20 float64 | numpy | 5.14 | 1.00x | 0.91 |  |  |
| nanstd 2^20 float64 | bottleneck | 5.91 | 0.87x | 1 |  |  |
| nanstd 2^20 float64 | numba | 1.53 | 3.36x | 4.7 |  |  |
| nanstd 2^20 float64 | cython | 8.6 | 0.60x | 1 |  |  |
| nanstd 2^20 float64 | pythran | 8.68 | 0.59x | 1 |  |  |
| nanstd 2^20 float64 | jax | 1.13 | 4.57x | 4.7 |  |  |
| nanmax 2^20 float64 | numpy | 0.172 | 1.00x | 1 |  |  |
| nanmax 2^20 float64 | bottleneck | 2.18 | 0.08x | 0.87 |  |  |
| nanmax 2^20 float64 | numba | 0.467 | 0.37x | 4.1 |  |  |
| nanmax 2^20 float64 | cython | 2.16 | 0.08x | 1 |  |  |
| nanmax 2^20 float64 | pythran | 2.16 | 0.08x | 1 |  |  |
| nanmax 2^20 float64 | jax | 0.534 | 0.32x | 3.2 |  |  |
| nansum 2^22 float64 | numpy | 3.93 | 1.00x | 1 |  |  |
| nansum 2^22 float64 | bottleneck | 10.7 | 0.37x | 0.99 |  |  |
| nansum 2^22 float64 | numba | 1.47 | 2.67x | 5.8 |  |  |
| nansum 2^22 float64 | cython | 10.8 | 0.36x | 1 |  |  |
| nansum 2^22 float64 | pythran | 10.8 | 0.36x | 1 |  |  |
| nanmean 2^22 float64 | numpy | 5.52 | 1.00x | 1 |  |  |
| nanmean 2^22 float64 | bottleneck | 10.7 | 0.51x | 1 |  |  |
| nanmean 2^22 float64 | numba | 1.45 | 3.79x | 6.2 |  |  |
| nanmean 2^22 float64 | cython | 10.8 | 0.51x | 1 |  |  |
| nanmean 2^22 float64 | pythran | 10.8 | 0.51x | 1 |  |  |
| nanstd 2^22 float64 | numpy | 14.8 | 1.00x | 1 |  |  |
| nanstd 2^22 float64 | bottleneck | 23.6 | 0.63x | 1 |  |  |
| nanstd 2^22 float64 | numba | 4.77 | 3.10x | 6.6 |  |  |
| nanstd 2^22 float64 | cython | 34.5 | 0.43x | 1 |  |  |
| nanstd 2^22 float64 | pythran | 34.5 | 0.43x | 1 |  |  |
| nanmax 2^22 float64 | numpy | 0.691 | 1.00x | 1 |  |  |
| nanmax 2^22 float64 | bottleneck | 8.6 | 0.08x | 0.99 |  |  |
| nanmax 2^22 float64 | numba | 0.917 | 0.75x | 6 |  |  |
| nanmax 2^22 float64 | cython | 8.63 | 0.08x | 1 |  |  |
| nanmax 2^22 float64 | pythran | 8.62 | 0.08x | 1 |  |  |
| nansum 2^20 float32 | numpy | 0.617 | 1.00x | 1 |  | ran on numpy; relative error 3.1e-08 |
| nansum 2^20 float32 | bottleneck | 0.617 | 1.00x | 1 |  | ran on numpy; relative error 3.1e-08 |
| nansum 2^20 float32 | numba | 0.443 | 1.39x | 5.7 |  | ran on numba; relative error 3.1e-08 |

### moving

| case | backend | ms | vs NumPy | CPU | traced MiB | note |
|---|---|---:|---:|---:|---:|---|
| move_mean w=20 float64 | numpy | 22.5 | 1.00x | 0.95 |  | exact reference, O(n*window) |
| move_mean w=20 float64 | bottleneck | 0.411 | 54.73x | 1 |  |  |
| move_mean w=20 float64 | numba | 0.314 | 71.61x | 4 |  |  |
| move_mean w=20 float64 | cython | 1.39 | 16.16x | 0.95 |  |  |
| move_mean w=20 float64 | pythran | 1.37 | 16.40x | 1 |  |  |
| move_std w=20 float64 | numpy | 41.2 | 1.00x | 0.97 |  | exact reference, O(n*window) |
| move_std w=20 float64 | bottleneck | 1.39 | 29.68x | 1 |  |  |
| move_std w=20 float64 | numba | 1.08 | 37.98x | 4 |  |  |
| move_std w=20 float64 | cython | 4.35 | 9.47x | 0.95 |  |  |
| move_std w=20 float64 | pythran | 4.36 | 9.46x | 0.92 |  |  |
| move_max w=20 float64 | numpy | 19.2 | 1.00x | 1 |  | exact reference, O(n*window) |
| move_max w=20 float64 | bottleneck | 3.59 | 5.36x | 0.88 |  |  |
| move_max w=20 float64 | numba | 2.14 | 9.01x | 3.7 |  |  |
| move_max w=20 float64 | cython | 5.88 | 3.27x | 0.99 |  |  |
| move_max w=20 float64 | pythran | 7.9 | 2.44x | 1 |  |  |
| move_mean w=500 float64 | numpy | 274 | 1.00x | 1 | 22.2 | exact reference, O(n*window) |
| move_mean w=500 float64 | bottleneck | 0.424 | 645.81x | 1 | 2 |  |
| move_mean w=500 float64 | numba | 0.309 | 887.53x | 4.8 | 2 |  |
| move_mean w=500 float64 | cython | 1.35 | 203.60x | 1 | 2 |  |
| move_mean w=500 float64 | pythran | 1.36 | 201.48x | 0.99 | 2 |  |
| move_std w=500 float64 | numpy | 552 | 1.00x | 1 |  | exact reference, O(n*window) |
| move_std w=500 float64 | bottleneck | 1.39 | 395.88x | 1 |  |  |
| move_std w=500 float64 | numba | 0.658 | 838.85x | 5.2 |  |  |
| move_std w=500 float64 | cython | 4.28 | 128.94x | 1 |  |  |
| move_std w=500 float64 | pythran | 4.3 | 128.48x | 1 |  |  |
| move_max w=500 float64 | numpy | 249 | 1.00x | 1 |  | exact reference, O(n*window) |
| move_max w=500 float64 | bottleneck | 3.82 | 65.01x | 1 |  |  |
| move_max w=500 float64 | numba | 1.12 | 221.84x | 6.1 |  |  |
| move_max w=500 float64 | cython | 5.61 | 44.26x | 1 |  |  |
| move_max w=500 float64 | pythran | 7.92 | 31.36x | 1 |  |  |
| move_mean w=20 float32 | numpy | 20.7 | 1.00x | 1 |  | exact reference, O(n*window) |
| move_mean w=20 float32 | bottleneck | 0.532 | 38.82x | 1 |  |  |
| move_mean w=20 float32 | numba | 0.314 | 65.80x | 4.9 |  |  |
| move_mean w=20 float32 | cython | 1.37 | 15.05x | 1 |  |  |
| move_mean w=20 float32 | pythran | 1.4 | 14.81x | 1 |  |  |
| move_std w=20 float32 | numpy | 37.6 | 1.00x | 1 |  | exact reference, O(n*window) |
| move_std w=20 float32 | bottleneck | 1.5 | 25.09x | 1 |  |  |
| move_std w=20 float32 | numba | 0.635 | 59.14x | 5.8 |  |  |
| move_std w=20 float32 | cython | 4.3 | 8.73x | 1 |  |  |
| move_std w=20 float32 | pythran | 4.28 | 8.78x | 0.99 |  |  |
| move_max w=20 float32 | numpy | 18.9 | 1.00x | 1 |  | exact reference, O(n*window) |
| move_max w=20 float32 | bottleneck | 3.53 | 5.35x | 1 |  |  |
| move_max w=20 float32 | numba | 1.11 | 17.04x | 6.4 |  |  |
| move_max w=20 float32 | cython | 5.83 | 3.24x | 1 |  |  |
| move_max w=20 float32 | pythran | 7.8 | 2.42x | 0.95 |  |  |
| move_mean w=500 float32 | numpy | 268 | 1.00x | 1 | 21.2 | exact reference, O(n*window) |
| move_mean w=500 float32 | bottleneck | 0.546 | 491.69x | 1 | 5 |  |
| move_mean w=500 float32 | numba | 0.313 | 858.01x | 4.6 | 1 |  |
| move_mean w=500 float32 | cython | 1.35 | 199.38x | 1 | 1 |  |
| move_mean w=500 float32 | pythran | 1.35 | 198.32x | 1 | 1 |  |
| move_std w=500 float32 | numpy | 552 | 1.00x | 1 |  | exact reference, O(n*window) |
| move_std w=500 float32 | bottleneck | 1.51 | 366.67x | 1 |  |  |
| move_std w=500 float32 | numba | 0.721 | 766.03x | 5.1 |  |  |
| move_std w=500 float32 | cython | 4.28 | 129.15x | 1 |  |  |
| move_std w=500 float32 | pythran | 4.27 | 129.44x | 1 |  |  |
| move_max w=500 float32 | numpy | 247 | 1.00x | 1 |  | exact reference, O(n*window) |
| move_max w=500 float32 | bottleneck | 3.86 | 63.90x | 1 |  |  |
| move_max w=500 float32 | numba | 1.27 | 193.79x | 5.8 |  |  |
| move_max w=500 float32 | cython | 5.6 | 44.10x | 1 |  |  |
| move_max w=500 float32 | pythran | 7.86 | 31.39x | 1 |  |  |

### large

| case | backend | ms | vs NumPy | CPU | traced MiB | note |
|---|---|---:|---:|---:|---:|---|
| expression over 2 x 64 MiB | numpy | 140 | 1.00x | 1 | 192 | unbounded temporaries |
| expression over 2 x 64 MiB | numpy | 155 | 0.90x | 0.98 | 76 | max_memory=16 MiB: blockwise |
| expression over 2 x 64 MiB | numexpr | 25.5 | 5.48x | 7.2 | 64 | no full-size temporaries |
| column means of move_mean, 256 MiB float32 file | numpy | 314 | 1.00x | 1 | 896 | np.load + Bottleneck |
| column means of move_mean, 256 MiB float32 file | dask | 185 | 1.70x | 3.6 | 151 | memmap, 4 MiB chunks, threads |

### random

| case | backend | ms | vs NumPy | CPU | traced MiB | note |
|---|---|---:|---:|---:|---:|---|
| normal 2^22 float64 | numpy | 33.9 | 1.00x | 1 |  |  |
| normal 2^22 float64 | jax | 75.2 | 0.45x | 2.3 |  |  |
| normal 2^22 float64 | dask | 35.9 | 0.94x | 0.99 |  | default chunks, threads |
| normal 2^22 float32 | numpy | 27.7 | 1.00x | 1 |  |  |
| normal 2^22 float32 | jax | 54.2 | 0.51x | 1.4 |  |  |
| normal 2^22 float32 | dask | 29.4 | 0.94x | 1 |  | default chunks, threads |

### autodiff

| case | backend | ms | vs NumPy | CPU | traced MiB | note |
|---|---|---:|---:|---:|---:|---|
| grad 2^12 | axyvora | 0.2 |  | 0.88 |  | NumPy input: Axyvora autograd |
| grad 2^12 | jax | 3.14 |  | 1.1 |  | jax.grad, not jitted |
| grad 2^12 | jax | 0.0359 |  | 1.2 |  | jit(grad); first call 36 ms |
| grad 2^16 | axyvora | 0.812 |  | 1 |  | NumPy input: Axyvora autograd |
| grad 2^16 | jax | 3.2 |  | 1.4 |  | jax.grad, not jitted |
| grad 2^16 | jax | 0.162 |  | 2.5 |  | jit(grad); first call 42 ms |
| grad 2^20 | axyvora | 10.8 |  | 1 |  | NumPy input: Axyvora autograd |
| grad 2^20 | jax | 6.13 |  | 3.3 |  | jax.grad, not jitted |
| grad 2^20 | jax | 2.09 |  | 2.1 |  | jit(grad); first call 44 ms |

### gpu

| case | backend | ms | vs NumPy | CPU | traced MiB | note |
|---|---|---:|---:|---:|---:|---|
| GPU | cupy |  |  |  |  | skipped: the cupy backend is unavailable (ModuleNotFoundError: No module named 'cupy'); install it with: pip install "axyvora-ml[gpu]" |
| GPU | gpu_util |  |  |  |  | n/a: no NVIDIA GPU (NVML) |
| GPU | jax |  |  |  |  | skipped: JAX sees no GPU or TPU |

### distributed

| case | backend | ms | vs NumPy | CPU | traced MiB | note |
|---|---|---:|---:|---:|---:|---|
| move_mean + nanstd, 64 MiB | numpy | 86.2 | 1.00x | 1 |  | in memory (Bottleneck) |
| move_mean + nanstd, 64 MiB | dask | 43.9 | 1.96x | 5.8 |  | threaded scheduler, 8 chunks |
| move_mean + nanstd, 64 MiB | dask | 226 | 0.38x | 0.59 |  | local cluster, 1 worker(s) x 1 thread; data sent with each call |
| move_mean + nanstd, 64 MiB | dask | 136 | 0.63x | 0.88 |  | local cluster, 1 worker(s) x 1 thread; data already on the workers |
| move_mean + nanstd, 64 MiB | dask | 136 | 0.63x | 1.1 |  | local cluster, 2 worker(s) x 1 thread; data sent with each call |
| move_mean + nanstd, 64 MiB | dask | 114 | 0.75x | 1.2 |  | local cluster, 2 worker(s) x 1 thread; data already on the workers |
| move_mean + nanstd, 64 MiB | dask | 113 | 0.76x | 1.5 |  | local cluster, 4 worker(s) x 1 thread; data sent with each call |
| move_mean + nanstd, 64 MiB | dask | 94.1 | 0.92x | 1.8 |  | local cluster, 4 worker(s) x 1 thread; data already on the workers |

### compile

| case | backend | ms | vs NumPy | CPU | traced MiB | note |
|---|---|---:|---:|---:|---:|---|
| move_mean first call, cold cache | numba | 718 |  |  |  | steady state 0.20 ms; ran on numba |
| move_mean first call, warm cache | numba | 135 |  |  |  | steady state 0.24 ms; ran on numba |
| move_mean first call, cold cache | cython | 5,743 |  |  |  | steady state 0.27 ms; ran on cython |
| move_mean first call, warm cache | cython | 80.9 |  |  |  | steady state 0.27 ms; ran on cython |
| move_mean first call, cold cache | pythran | 7,993 |  |  |  | steady state 0.30 ms; ran on pythran |
| move_mean first call, warm cache | pythran | 18.5 |  |  |  | steady state 0.20 ms; ran on pythran |
| numba.vectorize of a new expression | numba | 83.5 |  |  |  | a * 2 + sin(a) ** 2 |
| numba.vectorize of a new expression | numba | 56 |  |  |  | a * 3 + sin(a) ** 2 |
| numba.vectorize of a new expression | numba | 49.8 |  |  |  | a * 4 + sin(a) ** 2 |
| jax.jit of a new function | jax | 17 |  |  |  |  |
| jax.jit of a new function | jax | 6.8 |  |  |  |  |
| jax.jit of a new function | jax | 6.29 |  |  |  |  |

### threads

| case | backend | ms | vs NumPy | CPU | traced MiB | note |
|---|---|---:|---:|---:|---:|---|
| numba move_std w=50, 8 x 2^17 | numba | 17.5 |  | 1 |  | 1 thread(s) |
| numba move_std w=50, 8 x 2^17 | numba | 8.79 |  | 2 |  | 2 thread(s) |
| numba move_std w=50, 8 x 2^17 | numba | 4.5 |  | 3.6 |  | 4 thread(s) |
| numba move_std w=50, 8 x 2^17 | numba | 2.79 |  | 5.5 |  | 8 thread(s) |
| numexpr expression 2^22 | numexpr | 80.1 |  | 0.96 |  | 1 thread(s) |
| numexpr expression 2^22 | numexpr | 38.7 |  | 2 |  | 2 thread(s) |
| numexpr expression 2^22 | numexpr | 19.6 |  | 3.9 |  | 4 thread(s) |
| numexpr expression 2^22 | numexpr | 13.9 |  | 6 |  | 8 thread(s) |

### Selection checks

- numexpr AUTO_MIN_SIZE = 2^14: consistent. {"measured": "NumExpr >= 1.1x NumPy from 2^14 on", "ratios": {"2^12": 0.83, "2^14": 2.33, "2^16": 3.79, "2^18": 4.86, "2^20": 5.06, "2^22": 4.43}}
- scipy.fft for one transform of >= 2^12 points or a batch of >= 2^14 elements: consistent. {"measured": {"chosen": {"1 x 2^12": 1.51, "1 x 2^14": 1.78, "1 x 2^16": 2.96, "1 x 2^20": 5.1, "16 x 1024": 1.24, "64 x 512": 1.68, "256 x 1024": 5.22, "1024 x 1024": 6.15}, "not chosen": {"1 x 2^8": 0.97, "8 x 256": 0.43}}}
- bottleneck reductions up to AUTO_MAX_SIZE = 2^11: consistent. {"measured": "Bottleneck faster (median over ops) up to 2^11", "median_ratios": {"2^8": 2.29, "2^11": 1.45, "2^14": 0.71, "2^17": 0.46, "2^20": 0.43, "2^22": 0.44}}
