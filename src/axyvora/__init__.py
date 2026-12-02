"""Axyvora ML: a NumPy-native deep learning framework.

PyTorch-style eager tensors and modules, JAX-style composable function
transforms (``grad``, ``vmap``, ``jit``, ``hessian``...), a graph exporter and
production inference runtime, an HTTP model server and classical ML — with
NumPy as the only required dependency.

Quick start::

    import axyvora as ax

    x = ax.randn(64, 3)
    model = ax.nn.Sequential(ax.nn.Linear(3, 32), ax.nn.ReLU(), ax.nn.Linear(32, 1))
    opt = ax.optim.Adam(model.parameters(), lr=1e-3)
    loss = ((model(x) - 1.0) ** 2).mean()
    loss.backward()
    opt.step()
"""

# core ---------------------------------------------------------------------- #
# subpackages ----------------------------------------------------------------- #
from . import (
    autograd,
    backend,
    deploy,
    dtypes,
    func,
    linalg,
    random,
    serialization,
    tree,
)
from . import jit as _jit_pkg
from ._state import enable_grad, inference_mode, is_grad_enabled, no_grad, set_grad_enabled
from ._tensor import Parameter, Tensor, as_tensor, tensor
from ._version import __version__
from .backend import Device, device, is_cuda_available

# I/O, export & deployment ---------------------------------------------------- #
from .deploy import ExportedProgram, InferenceSession, export, load_model
from .dtypes import (
    bool_,
    complex64,
    complex128,
    double,
    float16,
    float32,
    float64,
    get_default_dtype,
    half,
    int8,
    int16,
    int32,
    int64,
    long,
    set_default_dtype,
    uint8,
)

# function transforms (JAX style) ------------------------------------------- #
from .func import checkpoint, functional_call, grad, hessian, jacfwd, jacobian, jacrev, jvp, value_and_grad, vjp, vmap
from .jit import jit
from .ops import *  # noqa: F401,F403  (functional tensor API: ax.exp, ax.matmul, ...)
from .random import manual_seed, seed_everything
from .serialization import load, load_safetensors, save, save_safetensors

_LAZY_SUBPACKAGES = ("nn", "optim", "data", "train", "ml", "metrics", "quantization", "utils", "serving", "onnx",
                     "llm", "finetune", "amp", "compiler", "gpu", "tracking", "distributions", "ode", "explain",
                     "privacy", "distributed", "recommender", "viewer")
_TRAIN_NAMES = ("Trainer", "Callback", "EarlyStopping", "ModelCheckpoint", "CSVLogger", "History", "LambdaCallback",
                "TerminateOnNaN")


try:  # the runtime-only wheel (tools/build_runtime.py) ships an `_flavor` module; the full package does not
    from ._flavor import FLAVOR
except ImportError:
    FLAVOR = "full"

#: training / research subpackages left out of the runtime-only package
RUNTIME_EXCLUDED = ("nn", "optim", "data", "train", "ml", "metrics", "quantization", "utils", "llm", "finetune",
                    "amp", "tracking", "distributions", "ode", "explain", "privacy", "distributed", "recommender",
                    "onnx.importer")


class _RuntimeOnlyFinder:
    """In the runtime package, turn imports of omitted training modules into a clear error."""

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname.startswith(__name__ + ".") and fullname[len(__name__) + 1:] in RUNTIME_EXCLUDED:
            raise ModuleNotFoundError(
                f"{fullname} is not part of the axyvora-runtime package (inference only: load_model, "
                "InferenceSession, serving, CLI). Install the full package with `pip install axyvora-ml` "
                "for training APIs.", name=fullname)
        return None


if FLAVOR == "runtime":
    import sys as _sys

    _sys.meta_path.insert(0, _RuntimeOnlyFinder())


def __getattr__(name: str):  # lazy: the HTTP server and ONNX tools are only imported when used
    if name in _LAZY_SUBPACKAGES:  # imported on first use (and absent from the runtime-only package)
        import importlib

        return importlib.import_module("." + name, __name__)
    if name == "compile":
        from .compiler import compile as _compile

        return _compile
    if name in _TRAIN_NAMES:
        from . import train as _train

        return getattr(_train, name)
    if name[:1].isupper():  # nn layers / losses / containers at the top level: ax.Linear, ax.Sequential, ...
        from . import nn as _nn

        if name in _nn.__all__:
            return getattr(_nn, name)
    raise AttributeError(f"module 'axyvora' has no attribute {name!r}")
