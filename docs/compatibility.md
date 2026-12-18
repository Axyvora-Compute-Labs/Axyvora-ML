# Compatibility

What Axyvora ML installs and runs with, checked two ways: the published metadata of every optional
dependency (which releases install where), and test runs in real environments (which ones work).
Checked on 2026-12-09; installs from GitHub on 2026-12-18.

The core needs only Python 3.9 to 3.15 and NumPy 1.23 or newer, on Linux, macOS and Windows. All
GPU, JAX, Dask and compiler support is optional ([installation.md](installation.md)).

## Tested environments

Each environment was created empty with uv, the extras `[cpu,compile,ml,distributed,symbolic,dev]`
were installed, and the `axyvora.numeric` tests were run with every installed backend required
(`AXYVORA_REQUIRE_NUMERIC`), so a backend that failed to load counted as a failure, not a skip.

| Machine | Python | Resolution | Key versions | Result |
|---|---|---|---|---|
| macOS 26.3, Apple M2 | 3.9.6 | lowest allowed (`--resolution lowest-direct`) | NumPy 1.23.0, SciPy 1.9.0, Numba 0.57.0, NumExpr 2.8.4, Bottleneck 1.5.0, JAX/jaxlib 0.4.20, Dask 2023.6.0, xarray 2023.1.0, pandas 1.5.0, SymPy 1.11, Cython 3.0.0, Pythran 0.15.0, setuptools 64.0.0 | 217 passed, 6 skipped (CuPy), after the fixes below; 13 failed at first |
| macOS 26.3, Apple M2 | 3.12.13 | newest | NumPy 2.5.5, SciPy 1.18.1, Numba 0.68.1, NumExpr 2.14.2, Bottleneck 1.6.1, JAX 0.12.1, Dask 2026.11.0, xarray 2026.12.0, pandas 3.1.2, SymPy 1.14.0, Cython 3.3.2, Pythran 0.19.0 | 217 passed, 6 skipped (CuPy) |
| macOS 26.3, Apple M2 | 3.13.5 | pinned, `requirements/dev.txt` | NumPy 2.2.6, Numba 0.62.1, JAX 0.12.1, Dask 2026.11.0, the rest as above | 217 passed, 6 skipped (CuPy) |
| macOS 26.3, Apple M2 | 3.14.6 | newest | as for 3.12 | 217 passed, 6 skipped (CuPy) |

The 6 skipped tests need CuPy and an NVIDIA GPU. Linux and Windows, and GPUs, are covered by CI jobs
(`numeric` in `ci.yml`, `gpu.yml` on a self-hosted GPU runner) that had not run yet when this page
was written.

Bugs these runs found, all fixed:

- NumExpr 2.8.4 lacks `maximum` and `hypot`: the backend declines those expressions and NumPy runs
  them.
- NumPy 1.x computes `float32_array == 16777217` in float64 (value-based casting) where NumPy 2
  computes it in float32. The NumExpr and Numba backends now follow the installed NumPy's rule.
- SciPy 1.9's L-BFGS-B writes into the gradient array it is given; `optimize.minimize` passed a
  read-only view of a JAX gradient, and now passes a copy.
- JAX releases before 0.4.27 do not depend on jaxlib, so `[ml]` installed a JAX that could not run;
  `[ml]` now requires jaxlib too.
- setuptools older than 77 cannot read this project's `pyproject.toml`, and Cython and Pythran
  builds ran in the current directory, where they found it. Builds now run in an empty directory.

### Installed from GitHub with pip

Each row is a fresh environment where `pip install` (pip, not uv) fetched the wheel from the GitHub
release, or this repository's newer wheel, with `--only-binary :all:`: anything that would have needed
compiling fails instead. The Linux images had no C compiler unless the row says so.

| Machine | Python and pip | Installed | Result |
|---|---|---|---|
| macOS 26.3, Apple M2 | 3.9.6, the system Python, with its pip 21.2.4 | v0.3.0 wheel from its release URL | 55 packages in 173 s, `pip check` clean, a use case passes |
| macOS 26.3, Apple M2 | 3.10.20, 3.11.15, 3.12.13, 3.13.5, 3.14.6, 3.15.2; pip 26.3.1 | the same | each: 45 to 54 packages in 94 to 188 s, `pip check` clean, a use case passes |
| macOS 26.3, Apple M2 | 3.12.13, pip 26.3.1 | `git+https://github.com/OWNER/REPO@v0.3.0`, built from source | 59 s, `pip check` clean, the project templates included |
| macOS on x86-64 under Rosetta 2 | 3.9.6, the system Python, pip 21.2.4 | v0.3.0 wheel from its release URL | 203 s, `pip check` clean, a use case passes; JAX cannot start (Rosetta 2 lacks the AVX instructions jaxlib needs, which every Intel Mac has), so the JAX backend reports itself unavailable and NumPy runs instead |
| Linux on ARM (aarch64, Docker on the M2): `python:3.13-slim`, glibc 2.41 | 3.13.18 | this repository's wheel with `[dev]` | the whole test suite: 1,499 passed, 288 skipped (reference libraries, GPUs, the network, C++ compilers) |
| the same, with g++ 14.2 | 3.13.18 | the same | the numeric tests with every backend required, Cython and Pythran built on aarch64: 218 passed |
| Rocky Linux 9.9 (RHEL 9) on aarch64, glibc 2.34 | 3.9.25, the system Python | v0.3.0 wheel from its release URL | 55 packages (NumPy 2.0.2, Numba 0.60.0, JAX 0.4.30, ONNX Runtime 1.19.2: the last releases for Python 3.9) in 215 s, `pip check` clean, its 3 use cases pass |
| the same | the same | this repository's wheel | the 6 use cases pass |

Windows on x86-64 and on ARM, Intel Macs and Linux on x86-64 and ARM run the test suite and the
installers in CI (`ci.yml`).

## Models from earlier releases

A model exported to `.axm` by one release loads, and computes the same outputs, in every later
release. `tests/data/compat/<version>/` keeps five small models exported by each release since 0.2.0
(an MLP with LayerNorm and GELU, a CNN with batch norm and pooling, a Transformer encoder layer, an
LSTM, and token embeddings), with an input of another batch size than the export's example and the
output that release computed. `tests/test_compat_models.py` loads each one with the current code,
as it is and with the graph optimizer, runs it, saves it again and loads that, and requires the
release's outputs (float32, `rtol=1e-4`). It runs in every CI job, so on Linux, macOS and Windows.
Each release adds its models (step 5 of *Every later release* in `RELEASING.md`).

## The public API of earlier releases

Code written against a release keeps working with later ones. `tests/data/api/<version>.json` lists
every public name of a release (the `__all__` of each module in `API_REFERENCE.md`, 1,084 names for
0.3.0) with the shape of its signature, and `tests/test_api_compat.py` requires that each name is
still public in the same module and of the same kind, that positional parameters keep their
position and keyword parameters their name, that optional parameters stay optional, and that new
parameters are optional. Removing something on purpose means deprecating it first and listing it
in the test's `REMOVED`, with the release that announced it.

## Published metadata

From `python tools/compat_matrix.py`: for each requirement of the numeric extras and each Python
version, the newest release pip would install, and the platforms that lack a wheel for it
(`linux-x86_64`, `linux-aarch64`, `macos-arm64`, `macos-x86_64`, `windows-amd64`). "NumPy (newest)"
is the NumPy range the newest release declares. The tool does not evaluate environment markers: the
second Numba row applies only to Intel Macs, and only below Python 3.14.

| package | extra | declared | Py 3.9 | Py 3.10 | Py 3.11 | Py 3.12 | Py 3.13 | Py 3.14 | NumPy (newest) | latest release |
|---|---|---|---|---|---|---|---|---|---|---|
| bottleneck | cpu | `>=1.5` | 1.5.0 (no macos-x86_64) | 1.6.0 (no macos-x86_64) | 1.6.1 | 1.6.1 | 1.6.1 | 1.6.1 | >=2.0.0 | 1.6.1 (2026-11-12) |
| cupy-cuda12x | gpu | `>=13; sys_platform == "linux" or sys_platform == "win32"` | 13.6.0 (no macos-arm64, macos-x86_64) | 14.2.0 (no macos-arm64, macos-x86_64) | 14.2.0 (no macos-arm64, macos-x86_64) | 14.2.0 (no macos-arm64, macos-x86_64) | 14.2.0 (no macos-arm64, macos-x86_64) | 14.2.0 (no macos-arm64, macos-x86_64) | <2.6,>=2.0 | 14.2.0 (2026-08-20) |
| cython | compile | `>=3.0` | 3.3.2 | 3.3.2 | 3.3.2 | 3.3.2 | 3.3.2 | 3.3.2 | - | 3.3.2 (2026-11-25) |
| dask | distributed | `>=2023.6` | 2024.8.0 | 2026.11.0 | 2026.11.0 | 2026.11.0 | 2026.11.0 | 2026.11.0 | - | 2026.11.0 (2026-11-23) |
| distributed | distributed | `>=2023.6` | 2024.8.0 | 2026.11.0 | 2026.11.0 | 2026.11.0 | 2026.11.0 | 2026.11.0 | - | 2026.11.0 (2026-11-23) |
| jax | ml | `>=0.4.20` | 0.4.30 | 0.6.2 | 0.10.2 | 0.12.1 | 0.12.1 | 0.12.1 | >=2.2 | 0.12.1 (2026-11-18) |
| jaxlib | ml | `>=0.4.20` | 0.4.30 | 0.6.2 (no macos-x86_64) | 0.10.2 (no macos-x86_64) | 0.12.1 (no macos-x86_64) | 0.12.1 (no macos-x86_64) | 0.12.1 (no macos-x86_64) | >=2.0 | 0.12.1 (2026-11-18) |
| numba | cpu | `>=0.57; sys_platform != "darwin" or platform_machine != "x86_64"` | 0.60.0 | 0.68.1 (no macos-x86_64) | 0.68.1 (no macos-x86_64) | 0.68.1 (no macos-x86_64) | 0.68.1 (no macos-x86_64) | 0.68.1 (no macos-x86_64) | <2.6,>=1.22 | 0.68.1 (2026-10-27) |
| numba | cpu | `<0.63,>=0.57; sys_platform == "darwin" and platform_machine == "x86_64" and python_version < "3.14"` | 0.60.0 | 0.62.1 | 0.62.1 | 0.62.1 | 0.62.1 | 0.62.1 (sdist only) | <2.4,>=1.22 | 0.68.1 (2026-10-27) |
| numexpr | cpu | `>=2.8.4` | 2.10.2 | 2.14.1 | 2.14.2 | 2.14.2 | 2.14.2 | 2.14.2 | >=1.26.0 | 2.14.2 (2026-07-18) |
| pandas | distributed | `>=1.5` | 2.3.3 | 2.3.3 | 3.1.2 | 3.1.2 | 3.1.2 | 3.1.2 | >=2.0.2; python_version < "3.14" | 3.1.2 (2026-11-30) |
| psutil | cpu | `>=6.0` | 7.2.2 | 7.2.2 | 7.2.2 | 7.2.2 | 7.2.2 | 7.2.2 | - | 7.2.2 (2026-01-28) |
| pythran | compile | `>=0.15` | 0.19.0 | 0.19.0 | 0.19.0 | 0.19.0 | 0.19.0 | 0.19.0 |  | 0.19.0 (2026-08-17) |
| scipy | cpu | `>=1.8` | 1.13.1 | 1.15.3 | 1.17.1 | 1.18.1 | 1.18.1 | 1.18.1 | <2.8,>=2.0.0 | 1.18.1 (2026-08-21) |
| setuptools | compile | `>=64` | 82.0.1 | 84.2.1 | 84.2.1 | 84.2.1 | 84.2.1 | 84.2.1 | - | 84.2.1 (2026-10-20) |
| sympy | symbolic | `>=1.11` | 1.14.0 | 1.14.0 | 1.14.0 | 1.14.0 | 1.14.0 | 1.14.0 | - | 1.14.0 (2025-04-27) |
| xarray | distributed | `>=2023.1` | 2024.7.0 | 2025.6.1 | 2026.9.0 | 2026.12.0 | 2026.12.0 | 2026.12.0 | >=2.2 | 2026.12.0 (2026-12-03) |

Every lowest allowed release has wheels for Python 3.9 on all five platforms, except Bottleneck
1.5.0 (no Intel-Mac wheel: it builds from source there, which needs a C compiler) and CuPy (no macOS
builds at all).

## Pins and markers in the extras, and why

| Requirement | Reason |
|---|---|
| `numba<0.63` on Intel Macs, none on Python 3.14 there | Numba 0.62.1 is the last release with Intel-Mac wheels, and it needs NumPy below 2.4. Newer Numba would be built from source, which fails without LLVM |
| `jax<0.4.39`, `jaxlib<0.4.39` on Intel Macs, none on Python 3.14 there | jaxlib 0.4.38 is the last release with Intel-Mac wheels; jaxlib has no source archive |
| `jaxlib>=0.4.20` | JAX before 0.4.27 does not install jaxlib by itself |
| `bottleneck>=1.5` | the first release with Apple-silicon and Linux-ARM wheels |
| `psutil>=6.0` | the first release with wheels for every platform |
| `cupy-cuda12x` only on Linux and Windows | CuPy publishes no macOS builds |
| pandas 3.x only from Python 3.11 | pandas' own requirement; Python 3.9 and 3.10 get pandas 2.3 |

## GPUs: CUDA, drivers and platforms

From the CuPy, JAX and NVIDIA documentation:

| | CuPy (`[gpu]`: `cupy-cuda12x`) | JAX (`jax[cuda12]` / `jax[cuda13]`) |
|---|---|---|
| Platforms | Linux and Windows, x86_64 and aarch64; no macOS | Linux x86_64 and aarch64; Windows only through WSL2 (experimental); no GPU support on Intel Macs, Apple GPUs experimental |
| CUDA | Toolkit 12.0 to 13.2 (`cupy-cuda12x` for 12.x, `cupy-cuda13x` for 13.x); without a system toolkit, install `cupy-cuda12x[ctk]` | bundled in the pip wheels |
| NVIDIA driver | one that supports the CUDA version: 525 or newer for CUDA 12.x, 580 or newer for CUDA 13.x (NVIDIA's minor-version compatibility table) | 525 or newer for CUDA 12, 580 or newer for CUDA 13 |
| GPU | compute capability 3.0 or newer | SM 5.2 (Maxwell) or newer for CUDA 12; SM 7.5 or newer for CUDA 13 |
| Python, NumPy | CuPy 14: Python 3.10 to 3.14, NumPy 2.0 to 2.4 as tested by CuPy (its metadata allows NumPy below 2.6) | as for JAX on the CPU |
| AMD | ROCm 7 support is experimental and has no PyPI wheels | ROCm on Linux x86_64 |

Sources: [CuPy installation](https://docs.cupy.dev/en/stable/install.html),
[JAX installation](https://docs.jax.dev/en/latest/installation.html),
[CUDA Toolkit release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html).

None of the GPU paths has run on an NVIDIA GPU in this project yet; the
[feature tracker](feature-tracker.md) marks them *Partial*.

## Other known incompatibilities

- **Pythran on Windows** needs clang-cl; the Windows CI job leaves `[compile]` out.
- **Cython and Pythran** need a C or C++ compiler at run time, when they first build their kernels.
- **NumPy 2.5 with CuPy 14**: allowed by CuPy's metadata but outside the NumPy versions CuPy lists
  as tested.
- **Dask local clusters with thread workers** pause on Dask's per-worker memory limit, because each
  worker sees the whole process's memory; `local_cluster` turns the limit off for thread workers
  ([numeric.md](numeric.md#memory)).
- **NumPy 1.23.x wheels on Intel Xeon 6 (Granite Rapids) CPUs** compute wrong float64 matrix
  products. The OpenBLAS bundled in those wheels is older than the CPU and picks kernels that give
  wrong answers. On a GitHub `ubuntu-24.04` runner with an Intel Xeon 6975P-C (2026-12-09), NumPy
  1.23.5's `a @ b` for 300x2 @ 2x300 was wrong in 42,000 of 90,000 entries, by up to 14.9, and
  k-NN, DBSCAN, synthetic data and training failed as a result. The same runner type gives correct
  results with current NumPy. `tests/test_blas.py` checks NumPy's products against its own non-BLAS
  loops and names this cause when they disagree. Fix: upgrade NumPy, or set
  `OPENBLAS_CORETYPE=Haswell` before starting Python so OpenBLAS uses its AVX2 kernels. CI runs
  the NumPy 1.23.5 job that way and reports the default-kernel check separately.

## Checking again

```bash
python tools/check_wheels.py                              # the default install needs no compiler (CI runs it)
python tools/compat_matrix.py --json compat.json          # the metadata table (network access)
uv venv -p 3.9 /tmp/low && uv pip install -p /tmp/low/bin/python --resolution lowest-direct \
    ".[cpu,compile,ml,distributed,symbolic,dev]"
AXYVORA_REQUIRE_NUMERIC=numexpr,bottleneck,scipy,numba,cython,pythran,jax,dask,sympy,xarray,distributed \
    /tmp/low/bin/python -m pytest tests/test_numeric*.py     # "all" would also require CuPy
```
