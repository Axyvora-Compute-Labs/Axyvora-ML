"""Axyvora's own process pools never fork by default (forking a process with threads can deadlock)."""

import multiprocessing as mp
import subprocess
import sys

import pytest

from axyvora._multiprocessing import get_context

_DEFAULT_CHECK = """
import multiprocessing as mp
from axyvora._multiprocessing import get_context
methods = [get_context().get_start_method() for _ in range(3)]  # asking must not pin the process to fork
print(mp.get_all_start_methods()[0], *methods, mp.get_start_method(allow_none=True))
"""


def test_the_default_is_never_fork_and_asking_does_not_change_it():
    out = subprocess.run([sys.executable, "-c", _DEFAULT_CHECK], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    platform, *methods, fixed = out.stdout.split()
    assert fixed == "None"  # the process's start method is still unset
    want = "forkserver" if platform == "fork" else platform  # Linux before 3.14 / everything else
    assert methods == [want] * 3


@pytest.mark.parametrize("method", sorted(set(mp.get_all_start_methods())))
def test_an_explicit_method_is_used_as_given(method):
    assert get_context(method).get_start_method() == method


def test_a_method_set_for_the_process_is_respected():
    method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    code = ("import multiprocessing as mp; from axyvora._multiprocessing import get_context; "
            f"mp.set_start_method({method!r}); print(get_context().get_start_method())")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == method


def test_data_workers_use_it():
    from axyvora.data import workers

    assert workers._context(None).get_start_method() == get_context().get_start_method()
    assert workers._context("spawn").get_start_method() == "spawn"


@pytest.mark.parametrize("start_method", [None, "spawn"])
def test_launch_asks_it_for_the_context(monkeypatch, start_method):
    import axyvora._multiprocessing as amp
    from axyvora import distributed

    seen = []

    def spy(method=None):
        seen.append(method)
        raise RuntimeError("stop before starting processes")

    monkeypatch.setattr(amp, "get_context", spy)
    with pytest.raises(RuntimeError, match="stop before"):
        distributed.launch(print, 1, start_method=start_method)
    assert seen == [start_method]
