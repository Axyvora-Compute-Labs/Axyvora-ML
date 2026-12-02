PY ?= python

.PHONY: install test test-all lint format examples bench docs build clean

install:            ## editable install with dev tools
	$(PY) -m pip install -e ".[dev]"

test:               ## fast unit tests
	$(PY) -m pytest -q

test-all:           ## unit tests + network tests (+ PyTorch parity if torch is installed)
	AXYVORA_TEST_DOWNLOADS=1 $(PY) -m pytest -q

lint:
	ruff check src tests examples benchmarks

format:
	ruff check --fix src tests examples benchmarks

examples:           ## run every example (each asserts it learned something)
	$(PY) examples/run_all.py

bench:
	$(PY) benchmarks/run_benchmarks.py

docs:
	mkdocs build --strict

build:
	$(PY) -m build
	twine check --strict dist/*

clean:
	rm -rf build dist site .pytest_cache .ruff_cache src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
