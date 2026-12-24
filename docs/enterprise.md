# Enterprise and government deployment

How to put Axyvora ML on managed machines, including machines without internet access, so that a
security review can answer what was installed, from where, and whether it changed on the way. The
tools are in [Supply chain](supplychain.md); this page is the procedure.

## What a review can rely on

| Control | How |
|---|---|
| Every release file has a published SHA-256 | `SHA256SUMS` on each release; the installers refuse a file that is not listed or does not match |
| Release files are built by CI from the tagged commit | GitHub build provenance attestation on every file: `gh attestation verify FILE --repo Axyvora-Compute-Labs/Axyvora-ML` |
| No compiler runs on the target | the installers and bundles use wheels only (`--only-binary=:all:`); CI resolves the whole dependency tree for Python 3.9 to 3.15 on Linux, macOS 14+ and Windows with wheels only (`tools/check_wheels.py`) |
| Air-gapped installs are pinned file by file | bundles carry `requirements.lock` with a SHA-256 per wheel, installed with `pip --no-index --require-hashes` |
| A bill of materials | `axyvora sbom`: CycloneDX 1.5 with names, versions, purls, licences, authors, hashes and dependencies |
| No root or administrator rights | everything installs into a virtual environment owned by the user |
| No telemetry | Axyvora sends nothing anywhere on its own, and switches ONNX Runtime's telemetry off where it uses it (see [Network connections](#network-connections)) |
| A model file can be rebuilt and compared | with `SOURCE_DATE_EPOCH` set, exported models and firmware bundles are byte-identical for the same weights ([reproducible model files](supplychain.md#reproducible-model-files)) |
| A model's weights can be inspected before it ships | `axyvora audit MODEL --fail-on critical` as a release gate (NaN or infinite weights fail it); `--diff` against the version in production ([Model audit](audit.md)) |
| Each use case documents itself | a model card per run: intended use, out-of-scope uses, data, every quality gate with its evidence, limitations, the SHA-256 of each file shipped, seeds and versions ([Use cases](usecases.md#model-cards-and-audit-trail)) |

## Procedures

### A. A workstation or server with internet access

```bash
base=https://github.com/Axyvora-Compute-Labs/Axyvora-ML/releases/latest/download
curl -fsSLO "$base/install.sh" -O "$base/SHA256SUMS"
shasum -a 256 -c SHA256SUMS --ignore-missing          # the installer itself; Linux: sha256sum
bash install.sh --verify-attestation --check           # wheel checksum, attestation, then the use cases
```

On Windows, download `install.ps1` and `SHA256SUMS` the same way, compare
`(Get-FileHash install.ps1).Hash` with its line, and run
`powershell -ExecutionPolicy Bypass -File install.ps1 -VerifyAttestation -Check`.

### B. An air-gapped machine

On a connected machine (any operating system) with Axyvora ML and [uv](https://docs.astral.sh/uv/)
installed, make a bundle for the target's Python and platform:

```bash
axyvora bundle create axyvora-bundle --python 3.12 --platform linux-x86_64
axyvora bundle verify axyvora-bundle
```

Move the folder through your transfer process (the `SHA256SUMS` file lets the receiving side check
it), then on the target:

```bash
sha256sum -c axyvora-bundle/SHA256SUMS                    # optional: the installer checks again
bash axyvora-bundle/install.sh --offline axyvora-bundle   # Windows: install.ps1 -Offline axyvora-bundle
```

The installer checks every file against `SHA256SUMS` before anything is installed, and pip then
accepts only the wheels pinned in `requirements.lock`. Nothing is downloaded or compiled.

### C. An internal mirror (Artifactory, Nexus, a file share)

Copy a release's files (the wheels, `SHA256SUMS`, the installers) to the mirror and point the
installers at it:

```bash
bash install.sh --base-url https://artifacts.example.internal/axyvora/0.4.0/
bash install.sh --base-url /mnt/software/axyvora/0.4.0/          # a mounted share
```

```powershell
.\install.ps1 -BaseUrl \\fileserver\software\axyvora\0.4.0
```

Set `AXYVORA_BASE_URL` to make the mirror the default for scripted installs. The checksum check is
the same, so keep `SHA256SUMS` from the original release next to the files.

### D. Upgrades and rollback

Install the next release the same way; to go back, run the installer of the earlier release, or
`install.sh --version X.Y.Z --reinstall`. A bundle is a fixed set of files, so keeping the bundle of
each version you deploy keeps every version reinstallable without network access.

## Supported platforms

| Platform | Python | Default install |
|---|---|---|
| Linux x86-64 and ARM64, glibc 2.28+ (RHEL 8+, Debian 10+, Ubuntu 20.04+) | 3.9 to 3.15 | everything, from wheels |
| macOS 14+ on Apple silicon and Intel | 3.9 to 3.15 | everything that has an Intel-Mac wheel on Intel ([INSTALL.md](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/INSTALL.md#what-gets-installed)) |
| Windows 10 and 11, x86-64 and ARM64 | 3.9 to 3.15 (ARM64: 3.11+) | everything but Cython and Pythran (the `[compile]` extra) |
| Alpine and other musl Linux | 3.9 to 3.15 | `--small` or `--runtime` only: JAX and ONNX Runtime have no musl wheels |

Python 3.8 and older are refused by pip. `axyvora suite doctor` lists what is installed and what
is missing for each kind of work.

## Network connections

Axyvora opens a connection only when you ask for one:

| What | Where to | When |
|---|---|---|
| Datasets | the dataset's host (MNIST, Fashion-MNIST, CIFAR-10, IMDB) | you load one of these datasets and it is not in `$AXYVORA_DATA` (default `~/.cache/axyvora/datasets`) yet; `download=False` refuses instead, so copy the files there on air-gapped machines |
| The model-server client | the server URL you give | you use `axyvora.serving` client calls |
| Distributed training | the worker addresses you configure | you start distributed training |
| Bundles | the release (or `--base-url`) and the package index | you run `axyvora bundle create` |

Importing Axyvora, training, exporting, serving and the viewer open no outbound connection. The
model server and the viewer listen on `127.0.0.1` unless you choose another address.

**ONNX Runtime has telemetry of its own.** The default install includes ONNX Runtime, whose official builds
send usage events to Microsoft unless `ORT_DISABLE_TELEMETRY=1` is set before it is imported (its
`Privacy.md`, read in version 1.32.0). Axyvora sets that variable where it uses ONNX Runtime itself: the
`onnxruntime` backend of `axyvora.accel` and the ONNX check of `axyvora.library.opcheck`. It cannot do so for
your own `import onnxruntime`: set the variable for the machine, the container or the service. `--small` and
`--runtime` installs do not include ONNX Runtime.

## Where things are written

| What | Where |
|---|---|
| The installation | the virtual environment (`~/venvs/axyvora` by default; `--venv` chooses) |
| Downloaded datasets | `$AXYVORA_DATA`, default `~/.cache/axyvora/datasets` |
| Compiled kernels (Cython, Pythran, C++ operators) and autotuning results | `$AXYVORA_CACHE_DIR`, default `~/.cache/axyvora` |
| The Jupyter kernel (with `--jupyter`) | the user's Jupyter data folder |
| ONNX Runtime's device ID and telemetry database, once something imports it (seen with 1.32.0 on macOS) | `~/Library/Application Support/Microsoft/DeveloperTools/.onnxruntime`; `--small` and `--runtime` do not install ONNX Runtime |
| Everything else | where your code or the command line says |

## Reporting a vulnerability

See [SECURITY.md](https://github.com/Axyvora-Compute-Labs/Axyvora-ML/blob/main/SECURITY.md): use
GitHub's private vulnerability reporting, not a public issue.
