"""The multiprocessing context Axyvora's own process pools use (data workers, ``distributed.launch``)."""

from __future__ import annotations

import multiprocessing as mp
from typing import Any, Optional


def get_context(method: Optional[str] = None) -> Any:
    """``method``'s context; by default the platform's, except that ``fork`` becomes ``forkserver``.

    Forking a process that already runs threads can deadlock the child, and NumPy's BLAS starts a
    thread pool when it is imported. Python 3.12 and later warn about it, and Python 3.14 made
    ``forkserver`` the default on Linux for that reason; choosing it on every version keeps the
    behaviour the same everywhere. A method passed here, or set with
    :func:`multiprocessing.set_start_method` (or already in use in this process), is used as given:
    pass ``"fork"`` to keep fork's copy-on-write sharing (and its risk).
    """
    if method:
        return mp.get_context(method)
    chosen = mp.get_start_method(allow_none=True)  # set (or already in use) in this process
    if chosen is not None:
        return mp.get_context(chosen)
    # Read the platform default without fixing it: get_start_method() on the default context would
    # pin the whole process to it, so later calls here would see "fork" as the process's choice.
    methods = mp.get_all_start_methods()  # "the first of which is the default"
    if methods[0] == "fork" and "forkserver" in methods:
        return mp.get_context("forkserver")
    return mp.get_context(methods[0])
