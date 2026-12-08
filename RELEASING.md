# Releasing Axyvora ML to PyPI

This guide takes Axyvora ML from a repository to `pip install axyvora-ml`, and then through every
release after that. The automation does the building, checking and uploading; you prepare the
version, push a tag and approve the upload.

```mermaid
flowchart LR
    setup["1. one-time setup<br/>PyPI publishers,<br/>GitHub environments"] --> dry["2. dry run<br/>TestPyPI"]
    dry --> prep["3. prepare<br/>tools/release.py bump"]
    prep --> tag["4. tag<br/>git push origin vX.Y.Z"]
    tag --> auto["5. Release workflow<br/>CI, build, verify, publish"]
    auto --> check["6. verify<br/>pip install axyvora-ml"]
```

| What | Where |
|---|---|
| Distribution names | `axyvora-ml` (full package) and, optionally, `axyvora-runtime` (inference only); both install the import package `axyvora` |
| The version | `src/axyvora/_version.py`, the only place it is written |
| Release notes | the version's section in `CHANGELOG.md` |
| Automation | `.github/workflows/release.yml`, explained in [docs/ci-cd.md](docs/ci-cd.md) |
| Helper | `tools/release.py`: `version`, `bump`, `check`, `notes`, `dev-version` |

## Where things stand (checked 2026-12-07)

| Item | State | What to do |
|---|---|---|
| Version | `0.1.0` in `src/axyvora/_version.py`, no git tags | release **0.2.0** first ([§3](#3-prepare-the-release)) |
| PyPI / TestPyPI names | `axyvora-ml` and `axyvora-runtime` unused on both (HTTP 404) | register them by publishing ([§1.1](#11-check-the-names-are-free)) |
| GitHub repository | private | make it public before the release ([§1.2](#12-make-the-project-presentable)) |
| Trusted publishers, environments | not configured | [§1.3](#13-create-the-pypi-and-testpypi-accounts)–[§1.5](#15-create-the-github-environments) |
| Local build | both distributions build; `twine check --strict` and `tools/check_dist.py` pass; the wheel installs into a fresh virtual environment and imports | repeat with the local dry run below before tagging |

The short path for the first release:

1. One-time setup: §1.1–1.6 (accounts, trusted publishers, the `testpypi` and `pypi` environments).
2. Local dry run (below), then the TestPyPI dry run (§2).
3. `python tools/release.py bump 0.2.0`, review, merge (§3).
4. `git tag -a v0.2.0 -m "Axyvora ML 0.2.0" && git push origin v0.2.0`, approve the `pypi` deployment (§4).
5. `pip install axyvora-ml==0.2.0` in a clean environment (§5).

### Local dry run (nothing is uploaded)

```bash
python -m pip install build twine          # or: uv pip install build twine
make check-dist                            # builds dist/ (both packages), twine check --strict, contents check
python -m venv /tmp/axwheel                # a clean environment, outside the checkout
/tmp/axwheel/bin/pip install dist/axyvora_ml-*.whl
cd /tmp && /tmp/axwheel/bin/axyvora info   # the installed package, not the source tree
/tmp/axwheel/bin/python -c "import axyvora as ax; print(ax.__version__, ax.accel.backends())"
```

Without pip in the build environment, `python -m build --installer uv` builds the same files.

## 1. One-time setup

Do these once, in this order. Allow about an hour, most of it waiting for emails and approvals.

### 1.1 Check the names are free

PyPI names are first-come, first-served, and names too similar to an existing project are refused.

```bash
pip index versions axyvora-ml        # "No matching distribution found" means the name is unused
pip index versions axyvora-runtime
```

or open `https://pypi.org/project/axyvora-ml/`: a 404 page means the name is free. If a name is
taken, change `[project].name` in `pyproject.toml` (and `name` in the `PYPROJECT` template of
`tools/build_runtime.py` for the runtime package); the import name `axyvora` can stay.

### 1.2 Make the project presentable

| Item | Why |
|---|---|
| **Make the GitHub repository public** | The PyPI page links to the repository (Homepage, Source, Issues, Changelog) and the README links to the docs on GitHub; for a private repository all of those links return 404 to everyone else. Build attestations are also only produced for public repositories. |
| Replace `[INSERT CONTACT EMAIL]` in `CODE_OF_CONDUCT.md` | `tools/release.py check` warns until you do (`--strict` turns it into an error) |
| Review `authors` in `pyproject.toml` and `CITATION.cff` | shown on PyPI and used for citations |
| Enable private vulnerability reporting | Settings → Code security; SECURITY.md tells reporters to use it |

### 1.3 Create the PyPI and TestPyPI accounts

1. Register at <https://pypi.org/account/register/> and, separately, at
   <https://test.pypi.org/account/register/>. They are independent services with separate accounts.
2. Turn on two-factor authentication on both (PyPI requires it for uploads).

### 1.4 Register the trusted publishers

Trusted publishing lets the `release.yml` workflow upload without any API token: GitHub issues the
workflow a short-lived OpenID Connect token, and PyPI accepts it only from the repository, workflow
and environment you register here.

```mermaid
sequenceDiagram
    participant W as release.yml (environment: pypi)
    participant G as GitHub OIDC provider
    participant P as PyPI
    W->>G: request an ID token (permission id-token: write)
    G-->>W: signed token: repository, workflow, environment, ref
    W->>P: exchange the token for an upload credential
    P->>P: does a trusted publisher match all of these claims?
    P-->>W: credential valid for about 15 minutes, for this project only
    W->>P: upload the wheel and sdist
```

On **PyPI**: *Your account → Publishing → Add a new pending publisher* (the project does not exist
yet; the first upload creates it). Fill in:

| Field | Value |
|---|---|
| PyPI project name | `axyvora-ml` |
| Owner | `vishwas1234567` |
| Repository name | `Axyvora-ML` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

On **TestPyPI**, add the same pending publisher with environment name `testpypi`.

To publish `axyvora-runtime` as well, add a second pending publisher on each site with the project
name `axyvora-runtime` (same owner, repository, workflow and environments).

A pending publisher does not reserve the name: do the first release soon after registering it.

### 1.5 Create the GitHub environments

*Settings → Environments → New environment*:

| Environment | Protection rules |
|---|---|
| `pypi` | **Required reviewers**: yourself (every upload to PyPI then waits for your approval). **Deployment branches and tags**: selected tags, pattern `v*`. |
| `testpypi` | none needed |

If you publish the runtime package, add the repository **variable** (not secret) `PUBLISH_RUNTIME` =
`true` under *Settings → Secrets and variables → Actions → Variables*.

### 1.6 Protect `main`

*Settings → Rules → Rulesets → New branch ruleset* for `main`: require a pull request before
merging, require the status check **CI passed**, and block force pushes. Every release is then a
commit that passed the full CI.

### 1.7 Optional: the documentation site

*Settings → Pages → Source: GitHub Actions*. The Docs workflow then publishes the MkDocs site on each
push to `main` (private repositories need a paid plan for Pages). Afterwards, point
`Documentation` in `[project.urls]` of `pyproject.toml` at the site.

## 2. Dry run on TestPyPI

Before the first real release, and whenever the packaging changes, rehearse the whole pipeline:

1. *Actions → Release → Run workflow*, on `main`.
2. The workflow runs the complete CI, builds `X.Y.Z.devN` (a fresh number every run), verifies the
   files on Linux, macOS and Windows, uploads them to TestPyPI and installs them back from there.
3. Check the project page `https://test.pypi.org/project/axyvora-ml/` and, if you like, install it:

```bash
python -m venv /tmp/axtest && /tmp/axtest/bin/pip install \
  --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ axyvora-ml
/tmp/axtest/bin/axyvora info
```

The `--extra-index-url` is there because NumPy comes from the real PyPI.

## 3. Prepare the release

The first PyPI release: `0.1.0` is described in the changelog but was never tagged or uploaded, and
`main` has changed a lot since then. Release what is on `main` as **0.2.0**, so that every
version on PyPI matches its changelog entry.

```bash
git switch main && git pull
git switch -c release-0.2.0
python tools/release.py bump 0.2.0      # _version.py, CHANGELOG.md, CITATION.cff, SECURITY.md
git diff                                # review: the Unreleased notes now sit under [0.2.0]
make ci                                 # optional: what CI is about to check
git commit -am "Release 0.2.0"
git push -u origin release-0.2.0        # open a pull request and merge it once CI passed
```

`bump` refuses a version that is not newer than the current one or an empty Unreleased section,
and `python tools/release.py check --tag v0.2.0` (which the workflow runs too) confirms the version,
changelog and citation agree.

```mermaid
gitGraph
    commit id: "features"
    commit id: "more features"
    branch release-0.2.0
    checkout release-0.2.0
    commit id: "Release 0.2.0"
    checkout main
    merge release-0.2.0 tag: "v0.2.0"
    commit id: "next work"
```

## 4. Tag and publish

Tag the merge commit on `main` and push the tag:

```bash
git switch main && git pull
git tag -a v0.2.0 -m "Axyvora ML 0.2.0"
git push origin v0.2.0
```

Then watch *Actions → Release*:

| Job | What happens | Typical time |
|---|---|---|
| CI | the full CI workflow on the tagged commit | 15–25 min |
| build distributions | `tools/release.py check --tag v0.2.0`, builds both packages, `twine check --strict`, `tools/check_dist.py`, release notes from the changelog | 1–2 min |
| verify the files | installs the exact wheel on Linux, macOS and Windows and runs every project template's tests | 3–5 min |
| publish to PyPI | **waits for your approval** (the `pypi` environment), then uploads with trusted publishing | 1 min |
| GitHub release | creates the release `v0.2.0` with the notes and the four files attached | under 1 min |

If any job fails, nothing has been uploaded unless *publish to PyPI* already succeeded. Fix the
problem on `main`, delete the tag (`git push --delete origin v0.2.0 && git tag -d v0.2.0`) and tag
the fixed commit.

## 5. Verify

```bash
python -m venv /tmp/ax && /tmp/ax/bin/pip install axyvora-ml==0.2.0
/tmp/ax/bin/axyvora info
/tmp/ax/bin/python -c "import axyvora as ax; print(ax.__version__, ax.grad(lambda x: x ** 3)(2.0))"
/tmp/ax/bin/axyvora init /tmp/demo && cd /tmp/demo && /tmp/ax/bin/pip install pytest && /tmp/ax/bin/python -m pytest -q
```

Check the project page `https://pypi.org/project/axyvora-ml/`: the README renders, the links work
(once the repository is public), and the classifiers and license are right. After the first release,
add a PyPI badge to the README:

```markdown
[![PyPI](https://img.shields.io/pypi/v/axyvora-ml)](https://pypi.org/project/axyvora-ml/)
```

## Every later release

1. Keep `CHANGELOG.md` current: every user-facing change goes under `## [Unreleased]` in its pull
   request (Added, Changed, Deprecated, Removed, Fixed, Security).
2. `python tools/release.py bump X.Y.Z` on a branch, pull request, merge.
3. `git tag -a vX.Y.Z -m "Axyvora ML X.Y.Z" && git push origin vX.Y.Z`, then approve the upload.

### Choosing the version

Axyvora follows [Semantic Versioning](https://semver.org). Before 1.0:

| Change | Bump | Example |
|---|---|---|
| bug fixes only | patch | 0.2.0 → 0.2.1 |
| new features, or a breaking change (listed under **Changed** / **Removed**) | minor | 0.2.1 → 0.3.0 |
| a release candidate to try first | pre-release | `0.3.0rc1`, tag `v0.3.0rc1` |

Pre-releases go to PyPI as pre-releases (`pip install` ignores them unless asked with `--pre` or an
exact version) and become GitHub pre-releases. The final version needs its own changelog section;
when nothing changed since the candidate, write "No changes since 0.3.0rc1." under `[Unreleased]`
before running `bump`.

## When something goes wrong

| Problem | What to do |
|---|---|
| `invalid-publisher: valid token, but no corresponding publisher` | the trusted publisher does not match: compare owner, repository, workflow file name (`release.yml`) and environment name (`pypi` / `testpypi`) exactly |
| `400 File already exists` | PyPI never accepts the same file twice, even after deleting a release: release the next version (`0.2.1`) |
| `The user ... isn't allowed to upload to project` | the name belongs to someone else: choose another distribution name |
| `tag 'v0.2.0' does not match the package version` | the tag must be `v` + `src/axyvora/_version.py`; bump first, then tag the bump commit |
| `CHANGELOG.md has no '## [0.2.0] - YYYY-MM-DD' section` | run `tools/release.py bump 0.2.0` instead of editing the version by hand |
| the workflow waits at *publish to PyPI* | approve the deployment: open the run, *Review deployments*, select `pypi` |
| TestPyPI install fails right after upload | the index can lag a minute or two; the workflow retries for five minutes |
| a released version is broken | **yank** it on PyPI (*Manage → Releases → Options → Yank*): pip then skips it unless pinned exactly. Fix, and release the next patch version; a yanked version can never be re-uploaded |

### Manual upload (emergencies only)

If GitHub Actions is unavailable, you can upload from your machine with a project-scoped API token
(*PyPI → Account settings → API tokens*), never an account-wide one:

```bash
make check-dist                                  # builds dist/ and checks it
TWINE_USERNAME=__token__ TWINE_PASSWORD=<project-scoped token> twine upload dist/axyvora_ml-*
```

Delete the token afterwards. Prefer the workflow: it runs the full CI first, and nothing secret ever
leaves GitHub.

## Security of the pipeline

- No long-lived credentials: uploads use trusted publishing, scoped to one repository, workflow and
  environment, with tokens that expire in minutes.
- The `pypi` environment makes every upload wait for a maintainer and accepts only `v*` tags.
- Every workflow declares least-privilege permissions; only the publish jobs can request an ID token
  and only the GitHub-release job can write to the repository.
- For public repositories, build provenance is attested (`gh attestation verify <file> --repo
  vishwas1234567/Axyvora-ML`) and PyPI receives PEP 740 attestations for the uploaded files.
