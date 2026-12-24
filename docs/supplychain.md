# Supply chain: verified and offline installs

`axyvora.supplychain` installs Axyvora ML so that you know exactly what went onto a machine: every
file is checked against a published SHA-256, nothing is compiled, machines without internet access
install from a bundle pinned file by file, and each install can be described by a CycloneDX SBOM. It
uses only the standard library and pip, so it is part of the runtime package too.
[Enterprise and government deployment](enterprise.md) turns these tools into procedures.

| Tool | What it does |
|---|---|
| `install.sh`, `install.ps1` | install a release into a virtual environment, after checking the wheel against the release's `SHA256SUMS` |
| `axyvora bundle create` | collect a release and every dependency as wheels for a given Python and platform, pinned by hash |
| `axyvora bundle verify` | check every file of a bundle before it is installed |
| `install.sh --offline` | install a bundle with no network access (`pip --no-index --require-hashes`) |
| `axyvora sbom` | CycloneDX 1.5 SBOM of an environment or a bundle |
| `SOURCE_DATE_EPOCH` | exported models and firmware bundles that are byte-identical when rebuilt ([below](#reproducible-model-files)) |

## The installers

Every release made with the current release workflow (the next one on) has `install.sh` (macOS and
Linux) and `install.ps1` (Windows) next to the wheels, listed in its `SHA256SUMS`; until then,
`axyvora installers -o DIR` writes them. Download one, read it, check it, run it:

```bash
base=https://github.com/Axyvora-Compute-Labs/Axyvora-ML/releases/latest/download
curl -fsSLO "$base/install.sh" -O "$base/SHA256SUMS"
shasum -a 256 -c SHA256SUMS --ignore-missing      # Linux: sha256sum -c SHA256SUMS --ignore-missing
bash install.sh                                     # the full library, into ~/venvs/axyvora
```

```powershell
$base = "https://github.com/Axyvora-Compute-Labs/Axyvora-ML/releases/latest/download"
Invoke-WebRequest "$base/install.ps1" -OutFile install.ps1 -UseBasicParsing
powershell -ExecutionPolicy Bypass -File install.ps1       # the full library, into $HOME\venvs\axyvora
```

What the installer does, in order:

1. Finds Python 3.9 or newer (`--python` / `-Python` chooses one).
2. Downloads the wheel and `SHA256SUMS`, and stops unless the wheel's SHA-256 is listed and matches.
   With `--verify-attestation` it also checks GitHub's build provenance attestation (needs `gh`).
3. Creates the environment (`--venv` / `-Venv`; `--no-venv` installs into that Python itself), or uses
   the one that is there. `install.ps1` does this before step 2.
4. Removes `axyvora-runtime` before installing `axyvora-ml`, and the other way round: both install
   the `axyvora` folder, so keeping both breaks either one when the other is removed.
5. Installs with `--only-binary=:all:`: no dependency is compiled. Where one has no wheel, pip stops
   with an error instead of running a compiler (`--allow-build` allows it).
6. Runs `pip check` and imports Axyvora; `--check` also runs the use cases (about 30 seconds).

`install.sh` can be run again at any time: to upgrade, to switch between the full library and the
runtime, or after it was interrupted. It repairs an Axyvora ML that lost files and an environment
without pip, removes a half-made environment, and never deletes a folder that holds other files.

| Option (`install.sh` / `install.ps1`) | Effect |
|---|---|
| `--runtime` / `-Runtime` | the inference-only `axyvora-runtime` (NumPy only) |
| `--small` / `-Small` | the full library without its optional dependencies (NumPy only) |
| `--version X.Y.Z` / `-Version` | another release than the one the script came with |
| `--base-url URL\|DIR` / `-BaseUrl` | a mirror of the release files: `https://`, `file://` or a folder (a file share) |
| `--offline DIR` / `-Offline` | install a bundle (below) |
| `--jupyter` / `-Jupyter` | register the environment as the Jupyter kernel "Python (axyvora)" |
| `--reinstall` / `-Reinstall` | reinstall the same version |

The environment variables `AXYVORA_VERSION`, `AXYVORA_BASE_URL` and `AXYVORA_VENV` set the same
defaults, for scripted installs. `axyvora installers -o DIR` writes the installers for the installed
version; `--repo OWNER/NAME --release X.Y.Z` writes them for another.

## Offline bundles

On a machine with internet access and Axyvora ML installed:

```bash
axyvora bundle create bundle/                                   # this machine's Python and platform
axyvora bundle create bundle/ --python 3.12 --platform linux-x86_64   # another machine (needs uv)
axyvora bundle create bundle/ --runtime                         # axyvora-runtime and NumPy only
axyvora bundle verify bundle/
```

Copy the folder to the target machine, then:

```bash
shasum -a 256 -c bundle/SHA256SUMS            # optional: the installer checks every file anyway
bash bundle/install.sh --offline bundle/      # Windows: install.ps1 -Offline bundle
```

| File | Contents |
|---|---|
| `wheels/` | the Axyvora wheel, every dependency and pip, all as wheels |
| `requirements.lock` | `name==version --hash=sha256:...` for every wheel: pip refuses any other file |
| `SHA256SUMS` | the SHA-256 of every file of the bundle |
| `sbom.cdx.json` | CycloneDX 1.5 SBOM of the wheels |
| `bundle.json` | what the bundle is for: package, version, Python, platform, extras, when it was made |
| `install.sh`, `install.ps1`, `README.txt` | the installers and the steps |

The Axyvora wheel in a bundle is either `--wheel PATH` or downloaded from the release and checked
against its `SHA256SUMS` (`--base-url` for a mirror). Targets: `linux-x86_64` and `linux-aarch64`
(glibc 2.28 or newer: RHEL 8, Debian 10, Ubuntu 20.04 and later), `macos-arm64` and `macos-x86_64`
(macOS 14 or newer), `windows-amd64` and `windows-arm64`. A bundle for this machine uses pip; one for
another Python or platform uses [uv](https://docs.astral.sh/uv/) to resolve the dependencies for that
machine, then pip to download exactly those wheels. `--extra gpu` adds an extra, `--jupyter` adds
ipykernel, `--small` leaves the optional dependencies out. If making a bundle fails, nothing is left
behind; `--force` replaces the bundle in a folder that has one.

`axyvora bundle verify` (and the installer) reports a changed, missing or unlisted file, and a wheel
that `requirements.lock` pins with another hash.

## SBOMs

```bash
axyvora sbom -o sbom.cdx.json                   # the packages installed in this environment
axyvora sbom --bundle bundle/ -o sbom.cdx.json  # the wheels of a bundle, with their SHA-256
```

The SBOM is CycloneDX 1.5 JSON (checked against the specification's schema) with, for each
component, its name, version, purl, licence, author and, for a bundle, the wheel's SHA-256, and
which components each one depends on: the minimum elements of the NTIA guidance. A dependency is
listed when the package requires it outside of an extra.

## Reproducible model files

An exported model (`.axm`) or firmware bundle (`.axfw`) records when it was written, so exporting
the same weights twice gives two files with different SHA-256. With the
[`SOURCE_DATE_EPOCH`](https://reproducible-builds.org/specs/source-date-epoch/) environment variable
set (seconds since 1970-01-01 UTC, usually the time of the commit being built), the file records that
time instead (in `graph.json` and in its ZIP entries, in UTC, with fixed permissions), so the same
weights give the same bytes:

```bash
export SOURCE_DATE_EPOCH=$(git log -1 --format=%ct)     # PowerShell: $env:SOURCE_DATE_EPOCH = "1765843200"
python -m axyvora.usecases.fraud_detection --workdir build --card build/card.md
shasum -a 256 build/fraud.axm      # the card's Artifacts table has the same SHA-256; Linux: sha256sum
```

The use cases record the value in their manifest and model card. A rebuild matches when the training
is deterministic too: same seeds, same versions of Axyvora ML and NumPy, same platform. All six use
cases were run twice this way (quick mode, macOS on an Apple M2): every metric except timings, and
every artifact's SHA-256, came out the same. A value that is not a whole number of seconds is an
error rather than ignored, as the specification asks. Unset, nothing changes.

## From Python

```python
from axyvora import supplychain

supplychain.installers("dist/")                              # install.sh, install.ps1
b = supplychain.create_bundle("bundle", python="3.12", target="linux-x86_64")
print(b)                                                     # Bundle(...: 48 wheels, 285 MB)
assert supplychain.verify_bundle("bundle") == []
doc = supplychain.sbom(bundle="bundle")                      # a dict, ready for json.dump
```

## Limits

- Alpine and other musl-based Linux: JAX and ONNX Runtime publish no wheels for musl, so the full
  install and full bundles fail there; use `--small` or `--runtime`, or a Debian-based image.
- A bundle is for one Python version and platform. Make one per target.
- `install.ps1` needs Windows PowerShell 5.1 or PowerShell 7; `install.sh` needs bash 3.2 or newer.
