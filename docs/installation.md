# Installation

Axyvora ML is distributed from GitHub: releases are git tags `vX.Y.Z` with the wheel, the source
archive, `SHA256SUMS` and a Homebrew formula attached. It is not published on PyPI, so
`pip install axyvora-ml` on its own finds nothing. Every command below names the repository.

Requirements: Python 3.9 to 3.15 and NumPy 1.23 or newer, on Linux, macOS and Windows. pip refuses
to install on an older Python (`requires-python >= 3.9`).

From 0.3.0, `pip install` installs `axyvora-ml` with everything it can use on a CPU (the extras
below but `[gpu]`, `[cuda]`, `[dev]` and `[docs]`): 0.8 to 0.9 GB. It never compiles: where a package
has no wheel (ONNX Runtime and NumExpr on Python 3.15, for example), pip leaves it out.
[INSTALL.md](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/INSTALL.md#what-gets-installed)
lists where, and the two setups that need the small install: macOS 13 with Python 3.14, and Alpine
Linux. Axyvora's code needs only NumPy, so `pip install --no-deps <wheel> numpy` gives a small
install, and the Homebrew formula installs Axyvora and NumPy alone.

[INSTALL.md](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/INSTALL.md) is the step-by-step
version of this page, from a new environment to Jupyter notebooks, the use cases and the examples.

The release has two wheels: `axyvora-ml`, the full library, and `axyvora-runtime`, inference only.
Both provide `import axyvora` in the same folder, so install one of them per environment.

## With pip

From a release tag (recommended: the version is fixed):

```bash
pip install "axyvora-ml @ git+https://github.com/Axyvora-Compute-Labs/Axyvora-ML.git@v0.3.0"
```

From the release files, without git (the wheel is pure Python and installs anywhere):

```bash
pip install "https://github.com/Axyvora-Compute-Labs/Axyvora-ML/releases/download/v0.3.0/axyvora_ml-0.3.0-py3-none-any.whl"
```

The newest commit on `main` (not a release):

```bash
pip install "axyvora-ml @ git+https://github.com/Axyvora-Compute-Labs/Axyvora-ML.git"
```

Extras go before the `@`:

```bash
pip install "axyvora-ml[cpu,ml] @ git+https://github.com/Axyvora-Compute-Labs/Axyvora-ML.git@v0.3.0"
```

In a `requirements.txt`, the same lines work as written:
`axyvora-ml[cpu] @ git+https://github.com/Axyvora-Compute-Labs/Axyvora-ML.git@v0.3.0`.

### Checking a download

Each release has a `SHA256SUMS` file. To install from files you have checked:

```bash
v=0.3.0
base=https://github.com/Axyvora-Compute-Labs/Axyvora-ML/releases/download/v$v
curl -LO "$base/axyvora_ml-$v-py3-none-any.whl" -LO "$base/SHA256SUMS"
sha256sum --check --ignore-missing SHA256SUMS      # macOS: shasum -a 256 --check --ignore-missing
pip install "./axyvora_ml-$v-py3-none-any.whl"
```

## With Homebrew (macOS and Linux)

```bash
brew tap vishwas1234567/tap
brew trust --formula vishwas1234567/tap/axyvora-ml
brew install axyvora-ml
axyvora --version
```

Current Homebrew (7.0.20 was checked) refuses to load a formula from a tap outside Homebrew's own
until you trust it ("Refusing to load formula ... from untrusted tap"). `brew trust --formula` trusts
this one formula; `brew trust vishwas1234567/tap` would trust everything the tap ever adds. If your
Homebrew has no `brew trust` command, skip that line.

Homebrew installs the release's source archive into a virtualenv of its own and links the `axyvora`
command. Homebrew does not install Python dependencies by reading the package's metadata, so the
formula names them: NumPy comes from Homebrew's `numpy` formula and Python from `python@3.14`. The
optional extras are not part of the formula. To use Axyvora from your own Python code, or with
extras, install it with pip into your environment instead.

## Optional extras

Installed by default from 0.3.0: every extra in this table but `[cuda]`, `[gpu]` and `[dev]`, except
where a package has no wheel (on Windows, `[compile]` too). Naming an extra installs its packages even
there, building them from source if needed: `pip install "axyvora-ml[cpu]"` on Python 3.15 compiles
NumExpr. The names still work, so commands that use them keep working.

| Extra | Adds | Notes |
|---|---|---|
| `[fast]` | SciPy | the exact erf in GELU, faster sparse products |
| `[onnx]` | onnx, onnxruntime | running exported ONNX files; on Python 3.15 onnx alone (no onnxruntime release for 3.15 yet) |
| `[grpc]` | grpcio | the gRPC endpoint of the model server |
| `[cuda]` | CuPy for CUDA 12 | the experimental GPU backend of `axyvora` |
| `[cpu]` | NumExpr, Bottleneck, Numba, SciPy, psutil | CPU accelerators for [`axyvora.numeric`](numeric.md) |
| `[compile]` | Cython, Pythran, setuptools | need a C and a C++ compiler at run time |
| `[gpu]` | CuPy for CUDA 12 | Linux and Windows only; installs nothing on macOS |
| `[ml]` | JAX and jaxlib (CPU) | |
| `[distributed]` | Dask, distributed, xarray, pandas | |
| `[symbolic]` | SymPy | |
| `[all]` | every extra of `axyvora.numeric` except `[gpu]` | |
| `[dev]` | pytest, ruff, build, twine, ... | contributing |

**CPU only** (any machine): the default install. Nothing in Axyvora needs a GPU.
`axyvora suite doctor NAME` checks the packages a [suite](suite.md) uses, and
`axyvora suite env NAME` writes an environment file for it.

**NVIDIA GPU** (Linux or Windows): `[gpu]` installs `cupy-cuda12x`, which needs an NVIDIA driver for
CUDA 12 (version 525 or newer on Linux) and, unless the CUDA toolkit is installed, CuPy's own
`[ctk]` extra: `pip install "cupy-cuda12x[ctk]"`. JAX on GPUs is a separate install,
`pip install "jax[cuda12]"` (Linux only). [compatibility.md](compatibility.md) lists the versions.

## In Jupyter notebooks

Install into the Python the notebook's kernel runs, with `%pip` in a cell (`!pip` can pick another
Python), then restart the kernel, which keeps the version it imported before:

```python
%pip install "https://github.com/Axyvora-Compute-Labs/Axyvora-ML/releases/download/v0.3.0/axyvora_ml-0.3.0-py3-none-any.whl"
```

To use an environment of your own as a kernel, run `python -m pip install ipykernel` and
`python -m ipykernel install --user --name axyvora --display-name "Python (axyvora)"` in it, then
choose "Python (axyvora)" in Jupyter, JupyterLab or VS Code. The use cases run in a notebook too:
`from axyvora import usecases; usecases.run("fraud_detection", quick=True)`.

## For development

```bash
git clone https://github.com/Axyvora-Compute-Labs/Axyvora-ML.git
cd Axyvora-ML
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip                   # pip install -e needs pip 21.3 or newer
pip install -e ".[dev]"
pytest -q
```

To use a checkout without changing it, `pip install .` (or `uv pip install .`) installs a copy. After
`git pull`, or `git checkout` of another version, run the same command again: it installs exactly the
files of the version checked out, and never writes into the folder. Up to 0.3.0, pip left a `build`
folder in the checkout, and files of the version built there went into the next one: before installing
from a checkout of 0.3.0 or older, delete `build`.

## Upgrading and uninstalling

| | pip | Homebrew |
|---|---|---|
| upgrade | run the `pip install` line again with the newer tag (`--upgrade` for an untagged URL) | `brew update && brew upgrade axyvora-ml` |
| uninstall | `pip uninstall axyvora-ml` | `brew uninstall axyvora-ml`, then `brew untap vishwas1234567/tap` |

Check what is installed with `axyvora --version` or `python -m axyvora info`. [Upgrading](migration.md) lists what
can behave differently in a new version.

## Troubleshooting

- **Python older than 3.9**: installing the wheel stops with `Package 'axyvora-ml' requires a
  different Python: 3.8.20 not in '>=3.9'`. Installing from git or the source archive stops earlier,
  while pip prepares the build: `No matching distribution found for setuptools>=77` (setuptools 77
  needs Python 3.9 too). Check with `python --version`, and use Python 3.9 to 3.15.
- **`Directory cannot be installed in editable mode`** from `pip install -e`: pip is older than
  21.3 (Python 3.9 on macOS comes with 21.2). Run `python -m pip install --upgrade pip` first.
- **`git` is not installed**: install from the release files (the wheel URL above), which needs no
  git.
- **`axyvora.nn is not part of the axyvora-runtime package`**: the inference-only `axyvora-runtime`
  is installed. Replace it: `python -m pip uninstall -y axyvora-runtime axyvora-ml`, install the
  `axyvora-ml` wheel, and restart Python (in a notebook, the kernel).
- **Both `axyvora-ml` and `axyvora-runtime` installed** (`pip list` shows both): they share the
  `axyvora` folder. Release 0.2.0 then keeps the runtime's limits, and `pip install axyvora-ml` only
  answers "Requirement already satisfied"; from 0.3.0 it works as the full library and warns. Remove
  both with `python -m pip uninstall -y axyvora-runtime axyvora-ml` and install one: uninstalling
  only one of them deletes files the other needs.
- **A notebook still fails after `%pip install`**: restart the kernel; it keeps the modules it
  imported before.
- **`No matching distribution found for onnxruntime` on Python 3.15**: `onnxruntime` has no release
  for 3.15 yet. From 0.3.0, `[onnx]` installs `onnx` alone there; with 0.2.0, `pip install onnx`.
- **`No module named '_common'`** (release 0.2.0): its use cases are scripts that import the
  `_common.py` next to them, so they fail when pasted into a notebook. From 0.3.0 they are part of the
  package: `python -m axyvora.usecases`, or `axyvora.usecases.run(...)` in Python.
- **`[cpu]` on an Intel Mac**: Numba stopped publishing Intel-Mac wheels after 0.62.1, so the extra
  installs Numba 0.62.1 there, which needs NumPy below 2.4. With Python 3.14 on an Intel Mac, Numba
  is skipped, and the other backends still install. JAX is in the same position: its last
  Intel-Mac release is 0.4.38, which `[ml]` installs there, and on Python 3.14 `[ml]` installs
  nothing on an Intel Mac.
- **`[compile]` backends unavailable**: Cython needs a C compiler and Pythran a C++ compiler when
  they first build their kernels (Xcode command line tools on macOS, `build-essential` on Debian and
  Ubuntu, Visual Studio Build Tools on Windows). `python -c "import axyvora.numeric as nx;
  print(nx.report())"` shows why each backend is unavailable.
- **`[gpu]` on macOS**: CuPy has no macOS builds; the extra installs nothing there, and
  `axyvora.numeric` runs on the CPU.
- **Homebrew: `axyvora` imports, but an extra is missing**: Homebrew's virtualenv holds only
  Axyvora and NumPy. Use pip in your own environment for extras.
- **Behind a proxy or without GitHub access**: download the wheel elsewhere, check it against
  `SHA256SUMS`, and `pip install` the file.
