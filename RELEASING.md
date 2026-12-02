# Releasing Axyvora ML

## Launch checklist (first public release)

### Before publishing (≈ day 1)

1. **GitHub location** — the project lives at https://github.com/vishwas1234567/Axyvora-ML and all links
   point there. If you ever move it, replace the location everywhere:
   ```bash
   grep -rl "vishwas1234567/Axyvora-ML" --include="*.md" --include="*.toml" --include="*.yml" --include="*.cff" . \
     | xargs sed -i 's#vishwas1234567/Axyvora-ML#NEW_OWNER/NEW_REPO#g'
   ```
2. **Check the package name** `axyvora-ml` is free on PyPI (https://pypi.org/project/axyvora-ml/) and the
   project name does not conflict with an existing trademark. If you rename, update `[project].name` in
   `pyproject.toml` (the import name `axyvora` can stay).
3. **Fill in the placeholders**: the enforcement contact in `CODE_OF_CONDUCT.md` (`[INSERT CONTACT EMAIL]`),
   and authors/maintainers in `pyproject.toml` and `CITATION.cff`.
4. **Repository** — the initial commit has been pushed to `main`; push further work as usual.
5. **Repository settings**: enable *Private vulnerability reporting* (Settings → Code security), protect
   `main` (require the CI checks), optionally enable Discussions and GitHub Pages (source: GitHub Actions).
6. **Watch the first CI run.** The test matrix covers Linux, macOS and Windows on Python 3.9–3.13; the
   package was developed and verified on Linux (Python 3.11–3.13, NumPy 1.23–2.x), so fix any
   platform-specific failures before tagging.

### Publishing (≈ day 2)

1. **Configure PyPI trusted publishing** (no API tokens needed): on https://pypi.org → *Your account* →
   *Publishing* → *Add a pending publisher*: owner `vishwas1234567`, repository `Axyvora-ML`, workflow
   `release.yml`, environment `pypi`. In GitHub, create the environment `pypi` (Settings → Environments).
2. **Tag and push** — the `release` workflow builds the sdist/wheel, checks them and publishes to PyPI:
   ```bash
   git tag -a v0.1.0 -m "Axyvora ML 0.1.0"
   git push origin v0.1.0
   ```
3. **Verify** in a clean environment:
   ```bash
   python -m venv /tmp/ax && /tmp/ax/bin/pip install axyvora-ml
   /tmp/ax/bin/axyvora info
   ```
4. **Create the GitHub release** from the tag, pasting the `CHANGELOG.md` entry.
5. **Docs**: the `docs` workflow publishes the MkDocs site to GitHub Pages on every push to `main`.

## Regular releases

1. Update `src/axyvora/_version.py` and `CHANGELOG.md` (move *Unreleased* entries under the new version).
2. `make lint test examples` locally; open a release PR; merge when CI is green.
3. Tag `vX.Y.Z` on `main` and push the tag.

Versioning follows SemVer. Before 1.0, minor versions may contain breaking changes, which must be listed in
the changelog under **Changed** / **Removed**.
