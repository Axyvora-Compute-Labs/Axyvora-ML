# Contributing to Axyvora ML

Thanks for your interest in improving Axyvora ML! Bug reports, documentation, examples, new operators,
performance work and reviews are all valuable contributions.

## Ground rules

* Be kind and constructive — see the [Code of Conduct](CODE_OF_CONDUCT.md).
* Open an issue before large changes (new subsystems, API changes) so we can agree on the design first.
* Security problems: please report privately, see [SECURITY.md](SECURITY.md).

## Development setup

```bash
git clone https://github.com/vishwas1234567/Axyvora-ML.git
cd Axyvora-ML
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pip install -e ".[onnx]"      # optional: run the ONNX tests against onnx.checker and ONNX Runtime
pre-commit install            # optional: run ruff automatically on commit
```

Useful commands (see the `Makefile`):

```bash
make test          # unit tests (~10 s)
make lint          # ruff
make examples      # run every example; each asserts that it learned something
make bench         # micro-benchmarks
make docs          # build the documentation site (needs ".[docs]")
```

PyTorch parity tests run automatically when `torch` is installed (`pip install torch`); network tests run with
`AXYVORA_TEST_DOWNLOADS=1`.

## Pull request checklist

* [ ] Tests added or updated. New differentiable ops need `gradcheck` (and `gradgradcheck` if twice
      differentiable) tests in `tests/test_autograd_ops.py`; a PyTorch parity test if PyTorch has the op.
* [ ] `make lint test` passes.
* [ ] Public APIs have docstrings; user-facing changes are reflected in `docs/` and `CHANGELOG.md`.
* [ ] No new required dependencies (NumPy is the only one). Optional extras need a good reason.
* [ ] Performance-sensitive changes include before/after numbers from `benchmarks/run_benchmarks.py` or the
      profiler (`ax.utils.profile()`).

## Design principles

1. **Correctness first.** Every backward rule is verified numerically; second-order behaviour matters.
2. **Readable code.** One primitive = one small `Function` class. Prefer clarity over cleverness unless a
   profile shows the clever version is needed.
3. **NumPy semantics, PyTorch ergonomics, JAX transforms.** When conventions conflict, follow NumPy/JAX for
   functions and document the difference.
4. **Production paths are explicit.** Tracing and export must fail loudly rather than silently produce a
   different computation.

See [docs/architecture.md](docs/architecture.md) for how the engine works and how to add an operator.

## Commit messages and releases

Use clear, imperative commit messages ("Add GroupNorm parity test"). Maintainers follow
[RELEASING.md](RELEASING.md) to cut releases; versions follow [Semantic Versioning](https://semver.org).

By contributing you agree that your contributions are licensed under the Apache License 2.0.
