"""``cython``: the loop kernels compiled to C by Cython (typed memoryviews, GIL released).

``_kernels.pyx`` is built on first use into ``$AXYVORA_CACHE_DIR/numeric/cython`` (default
``~/.cache/axyvora``), which takes some seconds and needs Cython, setuptools and a C compiler
(``pip install "axyvora-ml[compile]"``; Xcode command line tools on macOS, build-essential on Linux,
MSVC Build Tools on Windows). Later processes load the cached module. Without a compiler the backend
reports itself unavailable with the compiler's message, and selections of it fall back to NumPy.

The Cython kernels run serially (see ``_kernels.pyx``); Numba's run on all cores.
"""

from __future__ import annotations

import os
from typing import Any

from ._compiled import (
    KernelBackend,
    atomic_directory,
    build_in_subprocess,
    built_file,
    cache_dir,
    load_extension,
    publish,
    source_key,
)

__all__ = ["CythonBackend", "backend", "SOURCE"]

#: the Cython source of the kernels
SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_kernels.pyx")
MODULE = "_axyvora_cython_kernels"

_BUILD = r"""
import os, shutil, sys
src, out_dir, name = sys.argv[1:4]
from Cython.Build import cythonize
from setuptools import Extension
from setuptools.dist import Distribution
work = os.path.join(out_dir, "work")
os.makedirs(work)
pyx = os.path.join(work, name + ".pyx")
shutil.copyfile(src, pyx)
flags = [] if sys.platform == "win32" else ["-O3"]
modules = cythonize([Extension(name, [pyx], extra_compile_args=flags)], quiet=True, language_level=3)
command = Distribution({"name": name, "ext_modules": modules}).get_command_obj("build_ext")
command.build_lib = out_dir
command.build_temp = os.path.join(work, "tmp")
command.ensure_finalized()
command.run()
shutil.rmtree(work, ignore_errors=True)
"""


class CythonBackend(KernelBackend):
    name = "cython"
    requires = ("Cython", "setuptools")
    extra = "compile"
    parallel = False
    summary = "kernels compiled to C (typed memoryviews), built once and cached"

    def __init__(self) -> None:
        super().__init__()
        self._module: Any = None

    def kernels(self) -> Any:
        if self._module is None:
            mods = self.load()
            with self._lock:
                if self._module is None:
                    with open(SOURCE, encoding="utf-8") as f:
                        text = f.read()
                    final = cache_dir("cython", source_key(text, mods["Cython"].__version__))
                    path = built_file(final, MODULE)
                    if path is None:
                        tmp = atomic_directory(final)
                        build_in_subprocess(_BUILD, [SOURCE, tmp, MODULE], "Cython kernels")
                        publish(tmp, final)
                        path = built_file(final, MODULE)
                    self._module = load_extension(MODULE, path)
        return self._module


backend = CythonBackend()
