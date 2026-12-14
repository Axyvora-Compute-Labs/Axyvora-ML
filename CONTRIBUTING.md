# Contributing to Axyvora ML

Thanks for your interest in improving Axyvora ML. Bug reports, documentation, examples, new
operators, performance work and reviews are all valuable contributions.

## Ground rules

* Be kind and constructive: see the [Code of Conduct](CODE_OF_CONDUCT.md).
* Open an issue before large changes (new subsystems, API changes) so we can agree on the design first.
* Report security problems privately, as [SECURITY.md](SECURITY.md) describes.

## How a change flows

```mermaid
flowchart LR
    issue(["issue or idea"]) --> branch["branch from main"]
    branch --> code["code + tests + docs<br/>+ CHANGELOG entry"]
    code --> local["make ci<br/>(or make lint test)"]
    local --> pr["pull request"]
    pr --> ci{"CI passed?"}
    ci -- no --> code
    ci -- yes --> review["review"]
    review -- changes requested --> code
    review -- approved --> merge["merge to main"]
    merge --> release(["released with the next tag<br/>see RELEASING.md"])
```

## Development setup

```bash
git clone https://github.com/Axyvora-Compute-Labs/Axyvora-ML.git
cd Axyvora-ML
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip   # pip install -e needs pip 21.3 or newer
make install                  # pip install -e ".[dev]"
pip install -e ".[onnx]"      # optional: ONNX tests against onnx.checker and ONNX Runtime
pip install -e ".[docs]"      # optional: build the documentation site
pip install pre-commit && pre-commit install   # optional: ruff and file checks on every commit
```

`make help` lists every target. The ones you will use most:

| Command | Runs | CI job |
|---|---|---|
| `make lint` | ruff, and the release-metadata check | `lint` |
| `make test` | the test suite (a few minutes) | `test` |
| `make examples` | every example; each asserts it learned something | `examples` |
| `make docs` | `mkdocs build --strict` | `docs` |
| `make check-dist` | builds both packages, `twine check`, contents check | `package` |
| `make ci` | all of the above except examples | (the whole CI) |

PyTorch parity tests run automatically when `torch` is installed; network tests run with
`AXYVORA_TEST_DOWNLOADS=1`. Long tests carry `@pytest.mark.slow` (`pytest -m "not slow"` skips them
locally; CI runs everything). [docs/ci-cd.md](docs/ci-cd.md) describes every CI job.

## Adding things

| You want to add | Start here |
|---|---|
| a differentiable primitive | a `Function` in `src/axyvora/ops/`: see [Adding a new primitive](docs/architecture.md#adding-a-new-primitive) |
| a custom op outside the core | `ax.library.custom_op` + `opcheck`: see [Extending](docs/extending.md#custom-operators) |
| a new subpackage (facet) | `python tools/new_facet.py NAME --area AREA --summary "..."`: see [Adding a facet](docs/extending.md#adding-a-facet-to-axyvora) |
| a project template for `axyvora init` | `src/axyvora/_templates/<name>/`: see [Project templates](docs/project-templates.md#writing-a-template) |
| a plugin in your own package | `axyvora init my-ext --template extension`: see [Plugins](docs/extending.md#plugins) |
| an example | `examples/NN_name.py` that asserts it learned something, plus a row in the README |

`tests/test_facets.py` checks every subpackage is complete (manifest entry, docstring, `__all__`,
tests, a guide, the API reference, the README), and tells you what is missing.

## Pull request checklist

* [ ] Tests added or updated. New differentiable ops need `gradcheck` (and `gradgradcheck` if twice
      differentiable) tests in `tests/test_autograd_ops.py`, and a PyTorch parity test if PyTorch has the op.
* [ ] `make lint test` passes.
* [ ] Public APIs have docstrings and are in `__all__`; `python tools/gen_api_reference.py` if the
      public API changed.
* [ ] User-facing changes are described in `docs/` and under `## [Unreleased]` in `CHANGELOG.md`.
* [ ] The code imports nothing but NumPy and the standard library at startup; every other package is
      imported when first used. A new default dependency or extra needs a good reason, and goes into
      both `dependencies` and its extra in `pyproject.toml` (a test keeps them in step), with an
      environment marker wherever it has no wheel: `python tools/check_wheels.py` must pass.
* [ ] Performance claims come with before/after numbers from `benchmarks/` or the profiler
      (`ax.utils.profile()`), including when the result is "no faster".

## Design principles

1. **Correctness first.** Every backward rule is verified numerically; second-order behaviour matters.
2. **Readable code.** One primitive = one small `Function` class. Prefer clarity over cleverness unless a
   profile shows the clever version is needed.
3. **NumPy semantics, PyTorch ergonomics, JAX transforms.** When conventions conflict, follow NumPy/JAX for
   functions and document the difference.
4. **Fail loudly.** Tracing, export and plugin loading report problems instead of silently producing
   something different.
5. **Measure honestly.** Benchmarks record what did not help as well as what did.

[ARCHITECTURE.md](ARCHITECTURE.md) is the map of the code base.

## Commit messages and releases

Use clear, imperative commit messages ("Add GroupNorm parity test"). Maintainers cut releases as
[RELEASING.md](RELEASING.md) describes; versions follow [Semantic Versioning](https://semver.org).

By contributing you agree that your contributions are licensed under the Apache License 2.0.
