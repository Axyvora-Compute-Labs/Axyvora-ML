# Install Axyvora ML from GitHub

Axyvora ML is installed from its [GitHub releases](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/releases), not
from PyPI. The commands below install release **v0.4.0** and can be pasted as they are. For another
release, change `0.4.0` everywhere.

You need **Python 3.9 to 3.15**. Check with `python3 --version` (Windows: `py --version`).

## 1. Create an environment

macOS and Linux:

```bash
python3 -m venv ~/venvs/axyvora
source ~/venvs/axyvora/bin/activate
python -m pip install --upgrade pip
```

Windows (PowerShell):

```powershell
py -m venv $HOME\venvs\axyvora
& $HOME\venvs\axyvora\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

The prompt now starts with `(axyvora)`. The last line updates pip in the environment: the pip that
comes with some Pythons is too old for step 7 (Python 3.9 on macOS has pip 21.2). Run every command
below in this window. In a new window, run the second line again first.

## 2. Install

The full library, to train, evaluate, export and serve models, with everything it can use on a CPU
(see [What gets installed](#what-gets-installed)):

```bash
python -m pip install "https://github.com/Axyvora-Compute-Labs/Axyvora-ML/releases/download/v0.4.0/axyvora_ml-0.4.0-py3-none-any.whl"
```

Or only the runtime, which loads, runs and serves exported `.axm` models and depends on NumPy alone:

```bash
python -m pip install "https://github.com/Axyvora-Compute-Labs/Axyvora-ML/releases/download/v0.4.0/axyvora_runtime-0.4.0-py3-none-any.whl"
```

Install **one** of the two per environment: both provide `import axyvora`, in the same folder. If
you installed both, remove both and install the one you want:
`python -m pip uninstall -y axyvora-runtime axyvora-ml`. Uninstalling only one of them deletes files
the other needs.

Or let the release's installer do steps 1 and 2: it checks the wheel against the release's
`SHA256SUMS`, installs wheels only, and removes the other Axyvora package if one is installed.

```bash
curl -fsSLO https://github.com/Axyvora-Compute-Labs/Axyvora-ML/releases/latest/download/install.sh
bash install.sh             # options: --runtime, --small, --venv DIR, --jupyter, --check (bash install.sh --help)
```

```powershell
Invoke-WebRequest https://github.com/Axyvora-Compute-Labs/Axyvora-ML/releases/latest/download/install.ps1 -OutFile install.ps1 -UseBasicParsing
powershell -ExecutionPolicy Bypass -File install.ps1    # options: -Runtime, -Small, -Venv DIR, -Jupyter, -Check
```

[docs/supplychain.md](docs/supplychain.md) explains every option, and
[docs/enterprise.md](docs/enterprise.md) the procedures for managed and air-gapped machines.

### What gets installed

pip installs the full library with everything it can use on a CPU: SciPy, ONNX and ONNX Runtime,
gRPC, the `axyvora.numeric` backends (NumExpr, Bottleneck, Numba, Cython, Pythran), JAX, Dask,
xarray, pandas and SymPy. That is 0.8 to 0.9 GB in the environment.

The install never compiles anything. Where a package has no ready-made wheel, pip leaves it out, and
whatever uses it says so when you call it. On Linux, on macOS 14 or newer and on Windows, that leaves
out:

- **Python 3.15**: ONNX Runtime and NumExpr, which have no releases for 3.15 yet. Exporting ONNX files
  needs neither.
- **Intel Macs**: from Python 3.14, ONNX Runtime, JAX and Numba; on Python 3.9 and 3.10, Bottleneck.
- **Windows**: Cython and Pythran. They come with the `[compile]` extra (Pythran needs clang-cl).
- **Windows on ARM**: JAX and gRPC; Numba before Python 3.12 and on 3.15; Dask before 3.12. On
  Python 3.9 and 3.10, NumPy itself has no wheel there.

Two setups need more than that:

- **macOS 13 or older with Python 3.14**: ONNX Runtime has no wheel there, and pip stops with
  `No matching distribution found for onnxruntime`. Update macOS, or use the small install below.
- **Alpine and other musl-based Linux**: JAX and ONNX Runtime publish no wheels for it, and pip
  cannot tell musl from other Linux. Use the small install below, or a Debian-based image such as
  `python:3.13-slim`.
- **NVIDIA GPUs** (Linux or Windows): CuPy is never installed by default. Add it with the `[gpu]` extra:

  ```bash
  python -m pip install "axyvora-ml[gpu] @ https://github.com/Axyvora-Compute-Labs/Axyvora-ML/releases/download/v0.4.0/axyvora_ml-0.4.0-py3-none-any.whl"
  ```

For a small install, use `--no-deps`. Axyvora's own code needs only NumPy, and a feature that uses
another package names the one to install:

```bash
python -m pip install --no-deps "https://github.com/Axyvora-Compute-Labs/Axyvora-ML/releases/download/v0.4.0/axyvora_ml-0.4.0-py3-none-any.whl" numpy
```

To see what one kind of work uses, `axyvora suite list` names the suites (`research`, `production`,
`enterprise`, `hft`, `edge`, `genai`), and `axyvora suite doctor production` marks each of a suite's
packages `[ok]`, or `[--]` with what to do.

## 3. Check

```bash
python -m axyvora --version
python -c "import axyvora as ax; print(ax.__version__, ax.FLAVOR)"
```

You should see `0.4.0`, then `0.4.0 full` (or `0.4.0 runtime`).

## 4. Jupyter notebooks (optional)

To use the environment from step 1 in Jupyter, JupyterLab or VS Code, give it a kernel:

```bash
python -m pip install notebook ipykernel
python -m ipykernel install --user --name axyvora --display-name "Python (axyvora)"
jupyter notebook
```

In a notebook, choose **Kernel > Change Kernel > Python (axyvora)** (in VS Code: **Select Kernel**),
then run:

```python
import axyvora as ax
print(ax.__version__, ax.FLAVOR)
```

It should print `0.4.0 full`.

To install into a notebook that already runs another kernel (Jupyter, VS Code or Colab), run this in
a cell, then restart the kernel (**Kernel > Restart**):

```python
%pip install "https://github.com/Axyvora-Compute-Labs/Axyvora-ML/releases/download/v0.4.0/axyvora_ml-0.4.0-py3-none-any.whl"
```

- Use `%pip`, not `!pip`. `%pip` installs into the Python the kernel runs; `!pip` installs into
  whichever `pip` comes first on the `PATH`, which can be another Python.
- Restart the kernel after every install or uninstall: a running kernel keeps the version it has
  already imported.
- To remove the kernel later: `jupyter kernelspec uninstall axyvora`.

## 5. Run the use cases

Six end-to-end pipelines are part of the library. Each one generates its data, trains, compares
against baselines, ships the model, and checks its own results with pass/fail gates. They need the
full library from step 2.

```bash
python -m axyvora.usecases --quick
```

It prints a `PASS` line for each use case and `6 passed, 0 failed` (about 30 seconds on a laptop).
Leave out `--quick` for the full-size runs, and add `--out results` to keep the reports: a JSON
report and a model card (`<name>.card.md`: intended use, data, every gate with its evidence,
limitations, the SHA-256 of each file shipped, versions and seeds) per use case, and `REPORT.md`.

| Use case | What it does |
|---|---|
| `fraud_detection` | flags fraudulent card transactions and serves the model over HTTP |
| `demand_forecasting` | forecasts 14 days of demand for 40 products and turns them into orders |
| `predictive_maintenance` | diagnoses pump and motor faults and builds int8 C firmware for a microcontroller |
| `benefits_triage` | routes benefit claims to human review, fairly across groups, with the reasons for each |
| `network_intrusion` | detects known attacks and an attack it never saw in training, at a false-alarm budget |
| `federated_agencies` | trains one model across agencies without moving their records, with secure aggregation |

One use case: `python -m axyvora.usecases.demand_forecasting --quick`. In a notebook:

```python
from axyvora import usecases

report = usecases.run("demand_forecasting", quick=True)
report.print()
```

[docs/usecases.md](docs/usecases.md) describes each use case and the results of the full runs.

## 6. Run the examples

The 33 examples (from a first network to RAG, serving and federated learning) are in the release's
source code. Download and unpack it, then run one, or all of them:

macOS and Linux:

```bash
curl -L https://github.com/Axyvora-Compute-Labs/Axyvora-ML/archive/refs/tags/v0.4.0.tar.gz | tar -xz
python Axyvora-ML-0.4.0/examples/01_quickstart.py
python Axyvora-ML-0.4.0/examples/run_all.py --skip-slow
```

Windows (PowerShell, Windows 10 or later):

```powershell
curl.exe -L -o axyvora-0.4.0.tar.gz https://github.com/Axyvora-Compute-Labs/Axyvora-ML/archive/refs/tags/v0.4.0.tar.gz
tar -xzf axyvora-0.4.0.tar.gz
python Axyvora-ML-0.4.0\examples\01_quickstart.py
python Axyvora-ML-0.4.0\examples\run_all.py --skip-slow
```

Each example checks that it learned something, and `run_all.py` prints a `PASS` line per example.
`--skip-slow` leaves out the four longest ones. The examples use the library you installed in step 2;
in a notebook, paste an example into a cell, or `%run` its file.

## 7. Start your own project

```bash
axyvora init my-project --template classifier
cd my-project
python -m pip install -e ".[dev]"
python -m pytest -q
python -m my_project.train --epochs 60
```

Run this in the environment from step 1, where Axyvora ML is installed. The generated `README.md`
explains the rest (predicting, serving with `axyvora serve`, the project layout), and its CI workflow
installs Axyvora ML from the release before the project. `axyvora init --list` shows the other
templates: `llm`, `rag`, `extension`, `hft` and `edge`.

## Installing from a downloaded file

Use this route for a machine without internet access, or to check the file before installing it.

1. From the [v0.4.0 release page](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/releases/tag/v0.4.0),
   download `axyvora_ml-0.4.0-py3-none-any.whl` and `SHA256SUMS` into one folder, and open a terminal
   there. pip still downloads the dependencies from PyPI (see step 5 for a machine without internet).
2. If the browser saved the file as `axyvora_ml-0.4.0-py3-none-any (1).whl`, rename it to remove the
   ` (1)`, because pip rejects that name.
3. Check the file:
   - macOS: `shasum -a 256 -c SHA256SUMS --ignore-missing`
   - Linux: `sha256sum -c SHA256SUMS --ignore-missing`

   Both should print `axyvora_ml-0.4.0-py3-none-any.whl: OK`.
   - Windows: run `(Get-FileHash .\axyvora_ml-0.4.0-py3-none-any.whl).Hash`, and compare the result
     with the file's line in `SHA256SUMS` (letter case doesn't matter).
4. Install it: `python -m pip install ./axyvora_ml-0.4.0-py3-none-any.whl`.
   On Windows, use `.\` in place of `./`.
5. Without internet access, use an offline bundle instead: see [Air-gapped machines](#air-gapped-machines).

## Air-gapped machines

A bundle holds the Axyvora wheel and every dependency as wheels, each pinned by its SHA-256. Make it on
any machine with internet access and Axyvora ML installed, for the target's Python and platform
(a target other than the machine itself needs `python -m pip install uv`):

```bash
axyvora bundle create axyvora-bundle --python 3.12 --platform linux-x86_64
axyvora bundle verify axyvora-bundle
```

Platforms: `linux-x86_64`, `linux-aarch64`, `macos-arm64`, `macos-x86_64`, `windows-amd64`,
`windows-arm64`. Copy the folder to the target machine, then install it without network access:

```bash
bash axyvora-bundle/install.sh --offline axyvora-bundle
```

```powershell
powershell -ExecutionPolicy Bypass -File axyvora-bundle\install.ps1 -Offline axyvora-bundle
```

The installer checks every file against the bundle's `SHA256SUMS` before installing anything, and
pip accepts only the wheels pinned in `requirements.lock`. `axyvora sbom --bundle axyvora-bundle`
lists what is inside (CycloneDX).

## Optional extras

From 0.3.0, the default install already includes every extra except `[gpu]` (CuPy, for NVIDIA GPUs),
`[cuda]` (the same), `[dev]` and `[docs]`; on Windows, `[compile]` too. Older commands that name an
extra, such as `"axyvora-ml[fast] @ ..."`, still work. Once Axyvora ML is installed,
`python -m pip install "axyvora-ml[gpu]"` adds an extra to it, because pip takes the extra's packages
from PyPI and finds Axyvora ML already installed.
[docs/installation.md](docs/installation.md#optional-extras) lists every extra. It also covers
installing with Homebrew and from a git tag.

## Upgrade and uninstall

- **Upgrade:** run step 2 again with the newer version number, then restart running notebook kernels.
- **Reinstall the same version** (for example after files were deleted): add `--force-reinstall --no-deps`.
  Without `--no-deps`, pip also reinstalls every dependency (0.8 to 0.9 GB).
- **Numba's cache:** if you used the Numba backend of `axyvora.numeric`, Numba's compiled kernels stay in
  `site-packages/axyvora/numeric/__pycache__` after an uninstall. They do no harm; delete the folder
  `site-packages/axyvora` to remove them.
- **Uninstall:** `python -m pip uninstall axyvora-ml` (or `axyvora-runtime`). The dependencies stay: to
  remove them too, remove the whole environment.
- **Remove the whole environment:** `rm -rf ~/venvs/axyvora`. On Windows:
  `Remove-Item -Recurse -Force $HOME\venvs\axyvora`.
- **Outside the environment** there can be two more things: downloaded datasets and compiled kernels in
  `~/.cache/axyvora` (delete the folder), and the notebook kernel of step 4
  (`jupyter kernelspec uninstall axyvora`).

## Troubleshooting

| You see | Cause | Fix |
|---|---|---|
| `No matching distribution found for axyvora-ml` | pip looked on PyPI: you ran `pip install axyvora-ml` before installing it, or set up a project in a new environment | install from step 2 into the environment first |
| `axyvora.nn is not part of the axyvora-runtime package` | the runtime is installed, and it has no training code | `python -m pip uninstall -y axyvora-runtime axyvora-ml`, install the full library (step 2), then restart Python or the notebook kernel |
| `Requirement already satisfied: axyvora-ml`, but `axyvora.nn` is still missing | both wheels are installed: 0.2.0 then keeps the runtime's limits, and pip does not replace an installed package | the same fix as the line above |
| `UserWarning: axyvora-runtime and axyvora-ml are both installed` | both wheels are installed: from 0.3.0 this works as the full library, but uninstalling one breaks the other | the same fix, when convenient |
| a notebook still shows the old error after `%pip install` | the kernel keeps what it imported before | restart the kernel |
| `No matching distribution found for onnxruntime` | Python 3.15 with release 0.2.0, or macOS 13 with Python 3.14: `onnxruntime` has no release there | install 0.3.0 or later (it leaves `onnxruntime` out on 3.15); on macOS 13, update macOS or use the small install (`--no-deps`, step 2) |
| `No matching distribution found for jaxlib` (or `onnxruntime`) on Alpine | musl-based Linux: these packages publish no wheels for it | use the small install (`--no-deps`, step 2), or a Debian-based image such as `python:3.13-slim` |
| `No module named '_common'` | release 0.2.0: a use case pasted into a notebook, or run away from its folder | use 0.3.0 or later: `axyvora.usecases.run(...)` (step 5) |
| `UsageError: option --quick not recognized` | `%run -m` read the module's option as its own | put `--` before the module's options: `%run -m axyvora.usecases.fraud_detection -- --quick` |
| `error: unrecognized arguments: -f ...` | release 0.2.0: an example with options pasted into a notebook | use the examples of 0.3.0 or later, or `%run` the example's file |
| `... (1).whl is not a supported wheel on this platform` | the browser renamed a second download | rename the file without ` (1)` |
| `looks like a filename, but the file does not exist` | the terminal is in another folder, or the name differs | `ls *.whl` (Windows: `dir *.whl`), then use that exact name |
| `command not found: axyvora_ml-0.4.0-py3-none-any.whl` | the file name was typed on its own | put `python -m pip install ./` in front of it |
| `Directory cannot be installed in editable mode` (`editable mode currently requires a setuptools-based build`) | pip is older than 21.3 | `python -m pip install --upgrade pip`, then run the command again |
| `No space left on device` while installing | the full install takes 0.8 to 0.9 GB | free some space, or use the small install (`--no-deps`, step 2) |
| `does not match SHA256SUMS` (installer) | the downloaded file differs from the one the release published | download it again; if it keeps failing, report it (do not install the file) |
| `is not empty and not a Python environment` (installer) | `--venv` names a folder with other files in it | choose a new folder; the installer changed nothing |
| `does not work any more: its Python was removed or upgraded` (installer) | the environment was made with a Python that is gone, for example after a system upgrade | delete the environment (the message has the command) and run the installer again |
| `this bundle is for Python 3.X` (installer) | the bundle was made for another Python version | pass that Python with `--python`, or make a bundle for yours: `axyvora bundle create DIR --python X.Y` |
| `the bundle failed its checksums` | a file of the bundle changed or is missing after it was made | copy the bundle again, or make a new one; `axyvora bundle verify DIR` names the file |
| `Failed building wheel for ...` (for example `grpcio` or `numba`) | a dependency has no ready-made wheel for this platform and Python, so pip tries to compile it | use the small install (`--no-deps`, step 2), or a Python version the package supports |
| `requires a different Python` | Python is older than 3.9 | install a newer Python, then repeat from step 1 |
| `No module named 'axyvora'` | the environment is not active, or the notebook uses another kernel | activate it (step 1), or pick the kernel from step 4 |
| `zsh: no matches found` | zsh treats `[...]` as a file pattern | put the argument in double quotes |
| PowerShell: `running scripts is disabled on this system` | the execution policy blocks `Activate.ps1` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again |
| `[notice] A new release of pip is available` | information only | nothing, or `python -m pip install --upgrade pip` |
