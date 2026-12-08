PY ?= python

.DEFAULT_GOAL := help
.PHONY: help install test test-all lint format examples usecases bench bench-accel docs docs-serve dist check-dist release-check ci clean

help:               ## list the targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  make %-14s %s\n", $$1, $$2}'

install:            ## editable install with the dev tools
	$(PY) -m pip install -e ".[dev]"

test:               ## the test suite (what CI runs on every OS and Python version)
	$(PY) -m pytest -q

test-all:           ## + network tests (and PyTorch parity tests if torch is installed)
	AXYVORA_TEST_DOWNLOADS=1 $(PY) -m pytest -q

lint:               ## ruff and the release-metadata check
	ruff check src tests examples benchmarks tools usecases
	$(PY) tools/release.py check

format:             ## apply ruff's automatic fixes
	ruff check --fix src tests examples benchmarks tools usecases

examples:           ## run every example (each asserts that it learned something)
	$(PY) examples/run_all.py

usecases:           ## run the production use cases (each checks its own quality gates)
	$(PY) usecases/run_all.py

bench:              ## micro-benchmarks
	$(PY) benchmarks/run_benchmarks.py

bench-accel:        ## backend sweep: eager, compile, ONNX Runtime, torch.compile, ... (docs/accel.md)
	$(PY) benchmarks/bench.py --model mlp,cnn,transformer --backends eager,compile,onnxruntime,torch-eager,torch-compile --out results/accel

docs:               ## build the documentation site strictly (needs ".[docs]")
	mkdocs build --strict

docs-serve:         ## preview the documentation site at http://127.0.0.1:8000
	mkdocs serve

dist:               ## build axyvora-ml and axyvora-runtime (wheels + sdists) into dist/
	rm -rf dist
	$(PY) -m build
	$(PY) tools/build_runtime.py --sdist --outdir dist

check-dist: dist    ## twine check + contents check of everything in dist/
	twine check --strict dist/*
	$(PY) tools/check_dist.py dist

release-check:      ## is the repository ready to tag v<version>?
	$(PY) tools/release.py check --tag v$$($(PY) tools/release.py version)

ci: lint test docs check-dist  ## what the CI workflow checks, run locally

clean:              ## remove build and cache files
	rm -rf build dist site .pytest_cache .ruff_cache src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
