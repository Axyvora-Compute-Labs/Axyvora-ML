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
    data,
    deploy,
    dtypes,
    func,
    linalg,
    metrics,
    ml,
    nn,
    optim,
    quantization,
    random,
    serialization,
    train,
    tree,
    utils,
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


def __getattr__(name: str):  # lazy: the HTTP server is only imported when used
    if name == "serving":
        import importlib

        return importlib.import_module(".serving", __name__)
    raise AttributeError(f"module 'axyvora' has no attribute {name!r}")
