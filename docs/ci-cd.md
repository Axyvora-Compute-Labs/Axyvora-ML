# CI/CD

Five automations keep `main` releasable and publish releases. All of them live in
`.github/`; none needs a stored secret.

| Workflow | Runs on | Does |
|---|---|---|
| **CI** (`ci.yml`) | every pull request, every push to `main`, manually, and inside Release | lint, the test matrix, reference parity, examples, docs, package build and an install test of the built wheel |
| **Release** (`release.yml`) | a pushed tag `vX.Y.Z`, or manually as a dry run | full CI, build, verify on three OSes, publish to PyPI (or TestPyPI), create the GitHub release |
| **Docs** (`docs.yml`) | pushes to `main` that touch the docs | build the MkDocs site; deploy it to GitHub Pages when Pages is enabled |
| **GPU** (`gpu.yml`) | manually, on a self-hosted runner with an NVIDIA GPU | the CUDA test suite and GPU benchmarks |
| **Dependabot** (`dependabot.yml`) | weekly | one grouped pull request for GitHub Actions updates, one for Python dependencies |

## Pull requests: the CI workflow

```mermaid
flowchart LR
    pr(["pull request<br/>or push to main"]) --> lint["lint<br/>ruff, actionlint,<br/>release metadata"]
    pr --> test["test matrix<br/>Linux, macOS, Windows<br/>Python 3.9 to 3.14<br/>NumPy 1.23, 1.26, 2.x"]
    pr --> parity["ONNX interop +<br/>PyTorch parity"]
    pr --> examples["examples<br/>33 scripts that must learn"]
    pr --> docs["docs<br/>mkdocs --strict"]
    pr --> package["package<br/>build both packages,<br/>twine check, check_dist"]
    package --> install["install the wheel<br/>4 OS / Python pairs,<br/>every template's tests"]
    lint & test & parity & examples & docs & install --> ok{{"CI passed"}}
```

| Job | What fails it |
|---|---|
| `lint` | a ruff finding; an actionlint or shellcheck finding in `.github/`; a version that disagrees between `_version.py`, `CHANGELOG.md` and `CITATION.cff` |
| `test` | any failing test; the matrix covers Python 3.9 (on Ubuntu 24.04, the last image that ships it) to 3.14, the oldest supported NumPy (1.23.5), the last NumPy 1.x and the newest NumPy, on Linux, macOS and Windows; coverage is reported on one leg |
| `onnx-interop`, `pytorch-parity` | a mismatch against `onnx.checker`, ONNX Runtime, PyTorch or `transformers`; these jobs also fail if any of those tests *skip* |
| `examples` | an example that does not reach its learning target |
| `docs` | a broken link, missing page or other warning in `mkdocs build --strict` |
| `package` | a build error, `twine check --strict` (PyPI rendering of the README and metadata), or `tools/check_dist.py` (templates missing from the wheel, training code leaking into `axyvora-runtime`, version mismatch) |
| `install` | the built wheel does not install, its CLI does not run, or a project from `axyvora init` fails its own tests |
| `CI passed` | any job above did not succeed: this is the single check to require in branch protection |

Pull-request runs are cancelled when a newer commit arrives; runs on `main` always complete.

## Releases: the Release workflow

```mermaid
flowchart TB
    tag(["git push origin vX.Y.Z"]) --> ci["CI<br/>the whole workflow above"]
    dispatch(["Actions: Run workflow<br/>(dry run)"]) --> ci
    ci --> build["build<br/>tag must equal the version,<br/>changelog section required"]
    build --> verify["verify the exact files<br/>Linux, macOS, Windows"]
    verify --> which{"tag or<br/>dry run?"}
    which -- "tag" --> pypi["publish to PyPI<br/>environment: pypi"]
    pypi --> ghrel["GitHub release<br/>notes from CHANGELOG.md,<br/>files attached"]
    which -- "dry run" --> testpypi["publish X.Y.Z.devN<br/>to TestPyPI"]
    testpypi --> back["pip install it back<br/>from TestPyPI"]
```

- **Trusted publishing.** The publish jobs get a short-lived OpenID Connect token from GitHub and
  exchange it with PyPI; no API token exists to leak. PyPI only accepts it from `release.yml` running
  in the matching environment (`pypi` or `testpypi`).
- **Same files everywhere.** The files that pass `verify` are the files uploaded, and the files
  attached to the GitHub release.
- **Dry runs** build a unique `X.Y.Z.devN` (`N` = the run number), so TestPyPI accepts every run and
  nothing is tagged.
- **axyvora-runtime** is published next to `axyvora-ml` when the repository variable
  `PUBLISH_RUNTIME` is `true`.
- **Provenance.** For public repositories, the build is attested (`gh attestation verify`) and PyPI
  receives PEP 740 attestations. Both are skipped for private repositories, because Sigstore's
  transparency log is public.

The step-by-step release guide, including the one-time PyPI setup, is
[RELEASING.md](https://github.com/vishwas1234567/Axyvora-ML/blob/main/RELEASING.md).

## Documentation: the Docs workflow

```mermaid
flowchart LR
    push(["push to main<br/>touching docs/"]) --> build["mkdocs build --strict"]
    build --> check{"GitHub Pages<br/>enabled?"}
    check -- yes --> deploy["deploy to Pages"]
    check -- no --> notice["skip, with a notice<br/>explaining how to enable it"]
```

GitHub Pages must be enabled once under **Settings → Pages → Source: GitHub Actions**. For private
repositories, Pages needs a paid GitHub plan; until it is enabled, the workflow still builds the site
and skips the deployment instead of failing.

## Repository settings the workflows expect

| Setting | Where | Value |
|---|---|---|
| Branch protection for `main` | Settings → Rules → Rulesets (or Branches) | require a pull request; require the status check **CI passed**; block force pushes |
| Environment `pypi` | Settings → Environments | required reviewer: a maintainer; deployment tags: `v*` |
| Environment `testpypi` | Settings → Environments | optional reviewer; any branch |
| Variable `PUBLISH_RUNTIME` | Settings → Secrets and variables → Actions → Variables | `true` to publish `axyvora-runtime` too |
| GitHub Pages | Settings → Pages | Source: GitHub Actions |
| Private vulnerability reporting | Settings → Code security | enabled (see SECURITY.md) |

No repository secrets are needed.

## Running the checks locally

```bash
make install     # editable install with the dev tools
make ci          # lint + tests + docs + build and check both distributions
make help        # every target
```

| CI job | Local equivalent |
|---|---|
| lint | `make lint` (`ruff check ...` and `python tools/release.py check`) |
| test | `make test` (`pytest -q`) |
| examples | `make examples` |
| docs | `make docs` (needs `pip install -e ".[docs]"`) |
| package | `make check-dist` |
| a release dry run | `make release-check` |

## Maintaining the pipeline

- **Action versions** are updated by Dependabot's grouped weekly pull request; CI must pass on it
  like on any other change.
- **A new Python version**: add it to the `test` matrix (and an `install` leg) in `ci.yml`, to the
  classifiers in `pyproject.toml` and to the README badge, once the test suite passes on it.
- **Dropping a Python version**: raise `requires-python` in `pyproject.toml`, remove it from the
  matrix and classifiers, and record it under **Removed** in the changelog.
- **Tool versions** that are pinned on purpose: actionlint in `ci.yml`, ruff in
  `.pre-commit-config.yaml`. Update them together with any new findings they report.
- **The docs toolchain**: Material for MkDocs announces its end of life on 5 May 2027, naming Zensical
  (by the same team, able to read `mkdocs.yml`) as its successor. Plan the switch before then.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `The version '3.9' ... was not found for Ubuntu 26.04` | Python 3.9 is end-of-life and missing from the newest runner image; keep its legs on `ubuntu-24.04` |
| A test passes locally and fails in CI | CI installs only `.[dev]`: SciPy, PyTorch and ONNX are absent, so tests gated on them skip and random-number streams shared between tests shift. Give such tests their own seeded generator |
| `install` fails on Windows only | path separators (use `/`-joined paths when comparing archive members) or pipes that raise `BrokenPipeError` instead of `EOFError` |
| Docs job: "Doc file ... contains a link ... not found" | a relative link to a file outside `docs/`; link to the GitHub URL instead |
| Release `build`: tag does not match | the tag must be exactly `v` + `src/axyvora/_version.py`; bump with `tools/release.py bump` before tagging |
| Release waits at `publish to PyPI` | the `pypi` environment requires a reviewer: approve the deployment in the workflow run |
