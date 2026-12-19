"""Shared helpers for the axyvora.numeric tests.

Optional backends are skipped when they are not installed, except where the environment variable
``AXYVORA_REQUIRE_NUMERIC`` names them (comma-separated backend or module names, or ``all``): CI
jobs that install an extra set it, so a broken installation fails instead of silently skipping.
"""

import importlib
import os

import pytest


def _required(name: str) -> bool:
    wanted = {s.strip() for s in os.environ.get("AXYVORA_REQUIRE_NUMERIC", "").split(",") if s.strip()}
    return name in wanted or "all" in wanted


# Backends that compile their kernels with an external C or C++ compiler on first use: installed is
# not enough (a slim container has Cython and Pythran from the default install, and no compiler).
_NEED_A_COMPILER = ("cython", "pythran")


def require(*backends: str) -> None:
    """Skip the test unless every named backend is available (fail if it is required).

    For the compiled backends, available means that their kernels build here (or are already built
    and cached); without a compiler the backend itself reports unavailable and falls back to NumPy."""
    import axyvora.numeric as nx
    from axyvora.numeric import BackendUnavailable

    for name in backends:
        backend = nx.get_backend(name)
        reason = backend.unavailable_reason()
        if reason is None and name in _NEED_A_COMPILER:
            try:
                backend.kernels()  # built once per process and cached on disk
            except BackendUnavailable as e:
                reason = str(e)
        if reason is not None:
            if _required(name):
                pytest.fail(f"{name} is required in this environment: {reason}")
            pytest.skip(reason)


def require_module(*modules: str):
    """Skip unless the modules import (fail if required); returns the last one imported."""
    mod = None
    for name in modules:
        try:
            mod = importlib.import_module(name)
        except ImportError as e:
            if _required(name.partition(".")[0]):
                pytest.fail(f"{name} is required in this environment: {e}")
            pytest.skip(f"{name} is not installed")
    return mod
