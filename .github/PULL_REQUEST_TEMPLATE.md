## Summary

<!-- What does this change and why? Link related issues. -->

## Checklist

- [ ] Tests added or updated (`gradcheck` / `gradgradcheck` for new differentiable ops; PyTorch parity where applicable)
- [ ] `make lint test` passes (`make ci` also builds the docs and both packages)
- [ ] User-facing changes are in `docs/` and under `## [Unreleased]` in `CHANGELOG.md`
- [ ] Public API changes: docstrings, `__all__`, and `python tools/gen_api_reference.py`
- [ ] A new subpackage was added with `tools/new_facet.py` (and `tests/test_facets.py` passes)
- [ ] No new required dependencies
