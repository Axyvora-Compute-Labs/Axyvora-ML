"""``pythran``: ahead-of-time compilation of numerical Python to C++ extension modules.

* The backend compiles ``_kernels.py`` (the same source Numba compiles) on first use, with
  ``#pythran export`` signatures for float32 and float64, into ``$AXYVORA_CACHE_DIR/numeric/pythran``.
  Building takes some seconds and needs a C++ compiler (``pip install "axyvora-ml[compile]"``);
  later processes load the cached module. The Pythran kernels run serially.
* :func:`compile_module` compiles your own functions the same way::

      mod = compile_module('''
      #pythran export rms(float64[:])
      import numpy as np
      def rms(x):
          return np.sqrt(np.mean(x * x))
      ''')
      mod.rms(np.arange(4.0))

Pythran on Windows needs clang-cl and has not been tested here.
"""

from __future__ import annotations

import hashlib
import os
import re
import textwrap
import threading
from typing import Any, Optional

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

__all__ = ["PythranBackend", "backend", "compile_module", "kernel_source"]

_HERE = os.path.dirname(os.path.abspath(__file__))
MODULE = "_axyvora_pythran_kernels"
_FLOATS = ("float64", "float32")
_EXPORTS = (
    "sum_partials({f}[:,:], int, bool, float64[:,:], float64[:,:])",
    "moment_partials({f}[:,:], int, bool, float64[:,:], float64[:,:], float64[:,:])",
    "minmax_partials({f}[:,:], int, bool, bool, float64[:,:], float64[:,:])",
    "move_sum({f}[:,:], int, int, int, {f}[:,:], bool)",
    "move_var({f}[:,:], int, int, int, int, {f}[:,:], bool)",
    "move_minmax({f}[:,:], int, int, int, {f}[:,:], bool)",
)

_BUILD = r"""
import os, sys
src, out_dir, name = sys.argv[1:4]
from importlib.machinery import EXTENSION_SUFFIXES
import pythran
pythran.compile_pythranfile(src, output_file=os.path.join(out_dir, name + EXTENSION_SUFFIXES[0]), module_name=name)
"""


def kernel_source() -> str:
    """``_kernels.py`` as Pythran compiles it: exports added, the Numba import block removed and
    ``prange`` loops made serial."""
    with open(os.path.join(_HERE, "_kernels.py"), encoding="utf-8") as f:
        text = f.read()
    text = re.sub(r"# -- numba prange.*?# -- end numba prange --\n", "", text, flags=re.S)
    text = re.sub(r"\bprange\(", "range(", text)
    exports = [f"#pythran export {e.format(f=f)}" for e in _EXPORTS for f in _FLOATS]
    return "\n".join(exports) + "\n" + text


def _build(source: str, name: str, what: str, version: str) -> Any:
    final = cache_dir("pythran", source_key(source, version, name))
    path = built_file(final, name)
    if path is None:
        tmp = atomic_directory(final)
        src = os.path.join(tmp, name + ".py")
        with open(src, "w", encoding="utf-8") as f:
            f.write(source)
        build_in_subprocess(_BUILD, [src, tmp, name], what)
        os.remove(src)
        publish(tmp, final)
        path = built_file(final, name)
    return load_extension(name, path)


class PythranBackend(KernelBackend):
    name = "pythran"
    requires = ("pythran",)
    extra = "compile"
    parallel = False
    summary = "kernels compiled ahead of time to C++, built once and cached"

    def __init__(self) -> None:
        super().__init__()
        self._module: Any = None

    def kernels(self) -> Any:
        if self._module is None:
            version = self.load()["pythran"].__version__
            with self._lock:
                if self._module is None:
                    self._module = _build(kernel_source(), MODULE, "Pythran kernels", version)
        return self._module


_user_lock = threading.Lock()


def compile_module(source: str, name: Optional[str] = None) -> Any:
    """Compile Python source with ``#pythran export`` comments into an extension module and import it.

    Results are cached by content in ``$AXYVORA_CACHE_DIR/numeric/pythran``, so the second call (and
    later processes) only import. Raises :class:`~axyvora.numeric.BackendUnavailable` with the
    compiler's message when the build fails.
    """
    source = textwrap.dedent(source).strip() + "\n"
    if "#pythran export" not in source:
        raise ValueError("the source exports nothing: add '#pythran export f(float64[:])' lines")
    if name is None:
        name = "axyvora_pythran_" + hashlib.sha256(source.encode()).hexdigest()[:12]
    if not name.isidentifier():
        raise ValueError(f"module name {name!r} is not a Python identifier")
    version = backend.load()["pythran"].__version__
    with _user_lock:
        return _build(source, name, f"Pythran module {name}", version)


backend = PythranBackend()
