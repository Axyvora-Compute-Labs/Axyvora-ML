# Releasing Axyvora ML

Axyvora ML is released on GitHub: a tag `vX.Y.Z` makes the release workflow build the wheel and the
source archive, test them, and publish a GitHub release with the files, their `SHA256SUMS` and a
Homebrew formula attached. Users install with `pip` from the repository or the release files, or
with Homebrew from the tap. PyPI publishing still exists but is off unless you turn it on
([appendix](#appendix-publishing-to-pypi-optional)).

```mermaid
flowchart LR
    prep["1. prepare<br/>tools/release.py bump"] --> tag["2. tag<br/>git push origin vX.Y.Z"]
    tag --> auto["3. Release workflow<br/>CI, build, verify,<br/>Homebrew test, release"]
    auto --> tap["4. Homebrew tap<br/>formula updated"]
    tap --> check["5. verify<br/>pip and brew installs"]
```

| What | Where |
|---|---|
| Distribution names | `axyvora-ml` (full package) and `axyvora-runtime` (inference only); both install the import package `axyvora` |
| The version | `src/axyvora/_version.py`, the only place it is written |
| Release notes | the version's section in `CHANGELOG.md` |
| Automation | `.github/workflows/release.yml`, explained in [docs/ci-cd.md](docs/ci-cd.md) |
| Helpers | `tools/release.py` (`version`, `bump`, `check`, `notes`, `dev-version`); `tools/homebrew_formula.py` (the formula, from a release's checksum) |
| Homebrew tap | the repository `OWNER/homebrew-tap`; its contents are prepared in `packaging/homebrew-tap/` |

## Where things stand (checked 2026-12-28)

| Item | State | What to do |
|---|---|---|
| Version | `v0.3.0` is the latest release (2026-12-15); 0.4.0 is prepared: version, changelog, docs, packages checked | merge, then tag `v0.4.0`: [Every later release](#every-later-release) |
| GitHub repository | public (`Axyvora-Compute-Labs/Axyvora-ML`; moved from `vishwas1234567/Axyvora-ML`, whose links redirect) | nothing |
| Local build | wheel and sdist build; `twine check --strict` and `tools/check_dist.py` pass; both install into clean environments | repeat the local dry run before tagging |
| Homebrew tap repository | `vishwas1234567/homebrew-tap`, public; it still holds the 0.2.0 formula, so `brew install` gives 0.2.0 | copy `axyvora-ml.rb` from the newest release into `Formula/` ([step 4](#every-later-release)) |
| `HOMEBREW_TAP_REPO` variable | not set: the workflow then assumes `Axyvora-Compute-Labs/homebrew-tap`, which does not exist | `gh variable set HOMEBREW_TAP_REPO --body vishwas1234567/homebrew-tap --repo Axyvora-Compute-Labs/Axyvora-ML` |
| `HOMEBREW_TAP_TOKEN` secret | not set | optional: lets the workflow update the tap (step 5) |
| `PUBLISH_TO_PYPI` variable | not set: nothing goes to PyPI | leave it, or follow the appendix |

### Local dry run (nothing is uploaded)

```bash
python -m pip install build twine
python -m build                                   # dist/axyvora_ml-X.Y.Z.tar.gz and the wheel
twine check --strict dist/axyvora_ml-*
python tools/check_dist.py dist
python -m venv /tmp/axwheel && /tmp/axwheel/bin/pip install dist/axyvora_ml-*.whl
cd /tmp && /tmp/axwheel/bin/axyvora --version && /tmp/axwheel/bin/axyvora info
python tools/homebrew_formula.py --sdist dist/axyvora_ml-X.Y.Z.tar.gz     # the formula, to read
```

## The first release (0.2.0): exact commands

The repository, the tag name and the tap name below are the real ones for this project; the
release workflow and `tools/homebrew_formula.py` read them from git, never from a hard-coded value.

### 1. Commit the release and merge it

```bash
git switch -c release-0.2.0                      # from the branch that holds the work
git add -A && git status                         # review what is staged
git commit -m "Release 0.2.0"
git push -u origin release-0.2.0
gh pr create --base main --title "Release 0.2.0" --body "Release 0.2.0: see CHANGELOG.md"
# wait for CI to pass, then merge:
gh pr merge --merge
```

### 2. Tag the merge commit

```bash
git switch main && git pull
python tools/release.py check --tag v0.2.0       # version, changelog and citation agree
git tag -a v0.2.0 -m "Axyvora ML 0.2.0"
git push origin v0.2.0
```

### 3. Watch the release workflow

`gh run watch` (or *Actions → Release*):

| Job | What happens |
|---|---|
| CI | the full CI workflow on the tagged commit |
| build distributions | `release.py check --tag`, both packages built, `twine check --strict`, `check_dist.py`, `SHA256SUMS`, release notes |
| verify the files | on Linux, macOS and Windows: checksums, the wheel with every project template's tests, the sdist in a fresh environment |
| Homebrew formula | on macOS: writes the formula from the sdist and `SHA256SUMS`, then `brew style`, `brew install --build-from-source` and `brew test` from a local tap |
| GitHub release | a draft release with the files, `SHA256SUMS` and `axyvora-ml.rb`; downloads them back and compares checksums; then publishes it |
| update the Homebrew tap | pushes the formula to the tap when `HOMEBREW_TAP_TOKEN` is set; otherwise prints what to do |

If any job before *GitHub release* fails, nothing is published: fix `main`, delete the tag
(`git push --delete origin v0.2.0 && git tag -d v0.2.0`) and tag the fixed commit.

### 4. Create the Homebrew tap

Homebrew finds `brew tap vishwas1234567/tap` at `github.com/vishwas1234567/homebrew-tap`:

```bash
gh repo create vishwas1234567/homebrew-tap --public --description "Homebrew tap for Axyvora ML"
git clone https://github.com/vishwas1234567/homebrew-tap.git /tmp/homebrew-tap
cp -R packaging/homebrew-tap/. /tmp/homebrew-tap/
mkdir -p /tmp/homebrew-tap/Formula
gh release download v0.2.0 --pattern axyvora-ml.rb --dir /tmp/homebrew-tap/Formula
cd /tmp/homebrew-tap
git add -A && git commit -m "axyvora-ml 0.2.0" && git push
```

The formula downloaded from the release points at the release's source archive and carries its
SHA-256. To check it independently:

```bash
python tools/homebrew_formula.py --version 0.2.0 --download     # downloads the archive and hashes it
```

### 5. Optional: let releases update the tap

Create a fine-grained personal access token with access to `vishwas1234567/homebrew-tap` only and
the permission *Contents: read and write*, then:

```bash
gh secret set HOMEBREW_TAP_TOKEN --repo Axyvora-Compute-Labs/Axyvora-ML     # paste the token
```

Each later final release then commits `Formula/axyvora-ml.rb` to the tap. Pre-releases never touch
the tap.

### 6. Verify

```bash
python -m venv /tmp/ax && /tmp/ax/bin/pip install "axyvora-ml @ git+https://github.com/Axyvora-Compute-Labs/Axyvora-ML.git@v0.2.0"
/tmp/ax/bin/axyvora --version                                   # 0.2.0
brew tap vishwas1234567/tap && brew trust --formula vishwas1234567/tap/axyvora-ml
brew install axyvora-ml && brew test axyvora-ml
```

## Every later release

1. Keep `CHANGELOG.md` current: every user-facing change goes under `## [Unreleased]` in its pull
   request (Added, Changed, Deprecated, Removed, Fixed, Security).
2. `python tools/release.py bump X.Y.Z` on a branch, pull request, merge. For a final release it also moves the
   install commands in `README.md`, `INSTALL.md` and the docs to the new version, and `release.py check` fails if one
   of them names another release. Text such as "from 0.3.0" stays.
3. `git tag -a vX.Y.Z -m "Axyvora ML X.Y.Z" && git push origin vX.Y.Z`.
4. Without `HOMEBREW_TAP_TOKEN`: copy `axyvora-ml.rb` from the release into the tap's `Formula/`.
5. Record the release, so later releases are tested against it: its reference models
   (`tests/test_compat_models.py`) and its public API (`tests/test_api_compat.py`). Install the
   published wheel into an empty environment, run both tools with it, and commit
   `tests/data/compat/X.Y.Z/` and `tests/data/api/X.Y.Z.json` in a pull request.

   ```bash
   uv venv /tmp/axrel && uv pip install --python /tmp/axrel \
       "https://github.com/OWNER/REPO/releases/download/vX.Y.Z/axyvora_ml-X.Y.Z-py3-none-any.whl"
   /tmp/axrel/bin/python tools/make_compat_fixtures.py
   /tmp/axrel/bin/python tools/api_snapshot.py
   ```

### Choosing the version

Axyvora follows [Semantic Versioning](https://semver.org). Before 1.0:

| Change | Bump | Example |
|---|---|---|
| bug fixes only | patch | 0.2.0 → 0.2.1 |
| new features, or a breaking change (listed under **Changed** / **Removed**) | minor | 0.2.1 → 0.3.0 |
| a release candidate to try first | pre-release | `0.3.0rc1`, tag `v0.3.0rc1` |

Pre-releases become GitHub pre-releases, and the tap keeps the last final release. The final
version needs its own changelog section; when nothing changed since the candidate, write
"No changes since 0.3.0rc1." under `[Unreleased]` before running `bump`.

## When something goes wrong (GitHub and Homebrew)

| Problem | What to do |
|---|---|
| `tag 'v0.2.0' does not match the package version` | the tag must be `v` + `src/axyvora/_version.py`; bump first, then tag the bump commit |
| `CHANGELOG.md has no '## [0.2.0] - YYYY-MM-DD' section` | run `tools/release.py bump 0.2.0` instead of editing the version by hand |
| the Homebrew job fails at `brew install` | the log shows pip's output; the release was not published. Reproduce locally with the commands in that job |
| `sha256sum: WARNING: computed checksum did NOT match` in *GitHub release* | the uploaded files differ from the built ones; the release stays a draft. Delete the draft (`gh release delete v0.2.0`) and re-run the job |
| `brew install` reports a SHA-256 mismatch for users | the release file was replaced after the formula was written: never re-upload a file under the same tag; release a new version |
| a released version is broken | mark the GitHub release as a pre-release or delete it, point the tap back at the previous formula, and release the next patch version |

## Security of the pipeline

- The release uses only the repository's own `GITHUB_TOKEN`; the tap token, when set, is scoped to
  the tap repository.
- Files are checked at every hop: `SHA256SUMS` is written once at build time, checked before the
  release, checked again on the files downloaded back from the release, and used by the formula.
- For public repositories, build provenance is attested (`gh attestation verify <file> --repo
  Axyvora-Compute-Labs/Axyvora-ML`).

## Appendix: publishing to PyPI (optional)

Off by default. To publish to PyPI as well, set the repository variable `PUBLISH_TO_PYPI` to `true`
(`gh variable set PUBLISH_TO_PYPI --body true`) after the one-time setup below. With it set, a tag
also uploads to PyPI (after your approval), and *Run workflow* runs the TestPyPI dry run. The GitHub
release does not wait for PyPI either way.

### 1. One-time setup

Do these once, in this order. Allow about an hour, most of it waiting for emails and approvals.

#### 1.1 Check the names are free

PyPI names are first-come, first-served, and names too similar to an existing project are refused.

```bash
pip index versions axyvora-ml        # "No matching distribution found" means the name is unused
pip index versions axyvora-runtime
```

or open `https://pypi.org/project/axyvora-ml/`: a 404 page means the name is free. If a name is
taken, change `[project].name` in `pyproject.toml` (and `name` in the `PYPROJECT` template of
`tools/build_runtime.py` for the runtime package); the import name `axyvora` can stay.

#### 1.2 Make the project presentable

| Item | Why |
|---|---|
| **Make the GitHub repository public** (done: it is public) | The PyPI page links to the repository (Homepage, Source, Issues, Changelog) and the README links to the docs on GitHub; for a private repository all of those links return 404 to everyone else. Build attestations are also only produced for public repositories. |
| Replace `[INSERT CONTACT EMAIL]` in `CODE_OF_CONDUCT.md` | `tools/release.py check` warns until you do (`--strict` turns it into an error) |
| Review `authors` in `pyproject.toml` and `CITATION.cff` | shown on PyPI and used for citations |
| Enable private vulnerability reporting | Settings → Code security; SECURITY.md tells reporters to use it |

#### 1.3 Create the PyPI and TestPyPI accounts

1. Register at <https://pypi.org/account/register/> and, separately, at
   <https://test.pypi.org/account/register/>. They are independent services with separate accounts.
2. Turn on two-factor authentication on both (PyPI requires it for uploads).

#### 1.4 Register the trusted publishers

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
| Owner | `Axyvora-Compute-Labs` |
| Repository name | `Axyvora-ML` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

On **TestPyPI**, add the same pending publisher with environment name `testpypi`.

To publish `axyvora-runtime` as well, add a second pending publisher on each site with the project
name `axyvora-runtime` (same owner, repository, workflow and environments).

A pending publisher does not reserve the name: do the first release soon after registering it.

#### 1.5 Create the GitHub environments

*Settings → Environments → New environment*:

| Environment | Protection rules |
|---|---|
| `pypi` | **Required reviewers**: yourself (every upload to PyPI then waits for your approval). **Deployment branches and tags**: selected tags, pattern `v*`. |
| `testpypi` | none needed |

If you publish the runtime package, add the repository **variable** (not secret) `PUBLISH_RUNTIME` =
`true` under *Settings → Secrets and variables → Actions → Variables*.

#### 1.6 Protect `main`

*Settings → Rules → Rulesets → New branch ruleset* for `main`: require a pull request before
merging, require the status check **CI passed**, and block force pushes. Every release is then a
commit that passed the full CI.

#### 1.7 Optional: the documentation site

*Settings → Pages → Source: GitHub Actions*. The Docs workflow then publishes the MkDocs site on each
push to `main` (private repositories need a paid plan for Pages). Afterwards, point
`Documentation` in `[project.urls]` of `pyproject.toml` at the site.

### 2. Dry run on TestPyPI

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

### When something goes wrong with PyPI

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

#### Manual upload (emergencies only)

If GitHub Actions is unavailable, you can upload from your machine with a project-scoped API token
(*PyPI → Account settings → API tokens*), never an account-wide one:

```bash
make check-dist                                  # builds dist/ and checks it
TWINE_USERNAME=__token__ TWINE_PASSWORD=<project-scoped token> twine upload dist/axyvora_ml-*
```

Delete the token afterwards. Prefer the workflow: it runs the full CI first, and nothing secret ever
leaves GitHub.

### Security of PyPI publishing

- No long-lived credentials: uploads use trusted publishing, scoped to one repository, workflow and
  environment, with tokens that expire in minutes.
- The `pypi` environment makes every upload wait for a maintainer and accepts only `v*` tags.
- Every workflow declares least-privilege permissions; only the publish jobs can request an ID token
  and only the GitHub-release job can write to the repository.
- For public repositories, build provenance is attested (`gh attestation verify <file> --repo
  Axyvora-Compute-Labs/Axyvora-ML`) and PyPI receives PEP 740 attestations for the uploaded files.
