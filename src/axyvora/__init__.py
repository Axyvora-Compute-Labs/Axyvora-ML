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

from typing import TYPE_CHECKING

# core ---------------------------------------------------------------------- #
# subpackages ----------------------------------------------------------------- #
from . import (
    _facets,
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
from .autograd import GradientTape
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

#: subpackages imported on first use; the facet manifest (``_facets.py``) is the source of truth
_LAZY_SUBPACKAGES = _facets.lazy_names()
_TRAIN_NAMES = ("Trainer", "Callback", "EarlyStopping", "ModelCheckpoint", "CSVLogger", "History", "LambdaCallback",
                "TerminateOnNaN", "TrainingCheckpoint", "WeightAveraging")


#: ``nn`` layers, losses and containers also available at the top level (``ax.Linear``, ``ax.Sequential``)
_NN_NAMES = (
    "Module", "ModuleDict", "ModuleList", "ParameterDict", "ParameterList", "Sequential", "RNN", "LSTM", "GRU",
    "RNNCell", "LSTMCell", "GRUCell", "MLP", "MultiheadAttention", "PositionalEncoding", "Transformer",
    "TransformerDecoder", "TransformerDecoderLayer", "TransformerEncoder", "TransformerEncoderLayer", "MoE",
    "Identity", "Linear", "Bilinear", "Flatten", "Unflatten", "Conv1d", "Conv2d", "ConvTranspose1d",
    "ConvTranspose2d", "MaxPool1d", "MaxPool2d", "AvgPool1d", "AvgPool2d", "AdaptiveAvgPool1d", "AdaptiveAvgPool2d",
    "GlobalAvgPool2d", "Upsample", "PixelShuffle", "BatchNorm1d", "BatchNorm2d", "LayerNorm", "GroupNorm",
    "RMSNorm", "InstanceNorm2d", "Dropout", "Dropout2d", "Embedding", "ReLU", "ReLU6", "LeakyReLU", "ELU", "SELU",
    "CELU", "GELU", "SiLU", "Swish", "Mish", "Softplus", "Softsign", "Sigmoid", "Tanh", "Hardtanh", "Hardsigmoid",
    "Hardswish", "LogSigmoid", "Softmax", "LogSoftmax", "Softmin", "GLU", "PReLU", "Threshold", "MSELoss", "L1Loss",
    "SmoothL1Loss", "HuberLoss", "CrossEntropyLoss", "NLLLoss", "BCELoss", "BCEWithLogitsLoss", "KLDivLoss",
    "CosineEmbeddingLoss", "MarginRankingLoss", "TripletMarginLoss", "HingeEmbeddingLoss", "GaussianNLLLoss",
    "PoissonNLLLoss", "FocalLoss",
    "Input", "Model", "SymbolicTensor", "Add", "Concatenate", "Lambda",  # the functional API
)

if TYPE_CHECKING:  # editors and type checkers: make the lazily imported names visible for autocompletion
    from . import (
        accel,
        amp,
        audit,
        compiler,
        data,
        distill,
        distributed,
        distributions,
        energy,
        explain,
        federated,
        finetune,
        firmware,
        gnn,
        gpu,
        hardware,
        hft,
        library,
        llm,
        memory,
        metrics,
        ml,
        multimodal,
        nas,
        nn,
        numeric,
        ode,
        online,
        onnx,
        optim,
        plugins,
        privacy,
        prune,
        quantization,
        quantum,
        rag,
        ragged,
        recommender,
        rl,
        scaffold,
        serving,
        sparse,
        suite,
        supplychain,
        synthetic,
        timeseries,
        tracking,
        train,
        tune,
        usecases,
        utils,
        vectordb,
        viewer,
        watermark,
    )
    from .compiler import compile  # noqa: A004
    from .nn import (
        CELU,
        ELU,
        GELU,
        GLU,
        GRU,
        LSTM,
        MLP,
        RNN,
        SELU,
        AdaptiveAvgPool1d,
        AdaptiveAvgPool2d,
        Add,
        AvgPool1d,
        AvgPool2d,
        BatchNorm1d,
        BatchNorm2d,
        BCELoss,
        BCEWithLogitsLoss,
        Bilinear,
        Concatenate,
        Conv1d,
        Conv2d,
        ConvTranspose1d,
        ConvTranspose2d,
        CosineEmbeddingLoss,
        CrossEntropyLoss,
        Dropout,
        Dropout2d,
        Embedding,
        Flatten,
        FocalLoss,
        GaussianNLLLoss,
        GlobalAvgPool2d,
        GroupNorm,
        GRUCell,
        Hardsigmoid,
        Hardswish,
        Hardtanh,
        HingeEmbeddingLoss,
        HuberLoss,
        Identity,
        Input,
        InstanceNorm2d,
        KLDivLoss,
        L1Loss,
        Lambda,
        LayerNorm,
        LeakyReLU,
        Linear,
        LogSigmoid,
        LogSoftmax,
        LSTMCell,
        MarginRankingLoss,
        MaxPool1d,
        MaxPool2d,
        Mish,
        Model,
        Module,
        ModuleDict,
        ModuleList,
        MoE,
        MSELoss,
        MultiheadAttention,
        NLLLoss,
        ParameterDict,
        ParameterList,
        PixelShuffle,
        PoissonNLLLoss,
        PositionalEncoding,
        PReLU,
        ReLU,
        ReLU6,
        RMSNorm,
        RNNCell,
        Sequential,
        Sigmoid,
        SiLU,
        SmoothL1Loss,
        Softmax,
        Softmin,
        Softplus,
        Softsign,
        Swish,
        SymbolicTensor,
        Tanh,
        Threshold,
        Transformer,
        TransformerDecoder,
        TransformerDecoderLayer,
        TransformerEncoder,
        TransformerEncoderLayer,
        TripletMarginLoss,
        Unflatten,
        Upsample,
    )
    from .train import (
        Callback,
        CSVLogger,
        EarlyStopping,
        History,
        LambdaCallback,
        ModelCheckpoint,
        TerminateOnNaN,
        Trainer,
        TrainingCheckpoint,
        WeightAveraging,
    )


try:  # the runtime-only wheel (tools/build_runtime.py) ships an `_flavor` module; the full package does not
    from ._flavor import FLAVOR
except ImportError:
    FLAVOR = "full"

#: training / research modules left out of the runtime-only package (from the facet manifest)
RUNTIME_EXCLUDED = _facets.runtime_excluded()


def _both_installed() -> bool:
    """Whether the full package's training modules sit beside the runtime's ``_flavor`` module: what
    installing both the axyvora-runtime and the axyvora-ml wheel into one environment leaves behind."""
    import os
    from importlib.machinery import PathFinder

    here = [os.path.dirname(__file__)]
    for name in RUNTIME_EXCLUDED:  # a loop, not any(): `from .ops import *` puts the tensor `any` in this module
        if "." not in name and PathFinder.find_spec(f"{__name__}.{name}", here) is not None:
            return True
    return False


def _releases_url():
    """The Releases link in the installed package's metadata (pyproject's ``[project.urls]``), or None.

    Metadata written before that link existed still has the GitHub ``Source`` or ``Homepage`` link,
    whose ``/releases`` page it is."""
    from importlib import metadata

    for dist in ("axyvora-ml", "axyvora-runtime"):
        try:
            entries = metadata.metadata(dist).get_all("Project-URL") or ()
        except Exception:  # not installed (PackageNotFoundError), or unreadable metadata
            continue
        urls = {}
        for entry in entries:
            label, _, url = entry.partition(",")
            urls[label.strip().lower()] = url.strip().rstrip("/")
        if urls.get("releases"):
            return urls["releases"]
        for label in ("source", "homepage"):
            if urls.get(label, "").startswith("https://github.com/") and urls[label].count("/") == 4:
                return urls[label] + "/releases"
    return None


def _full_wheel_hint() -> str:
    url = _releases_url()
    return "the axyvora-ml wheel" + (f" from {url}" if url else "")


def _warn_both_installed() -> None:
    import os
    import warnings

    warnings.warn(
        f"axyvora-runtime and axyvora-ml are both installed in {os.path.dirname(os.path.dirname(__file__))}. "
        "They share the axyvora folder: it works as the full package, but uninstalling either one deletes "
        "files the other needs. Keep one: `python -m pip uninstall -y axyvora-runtime axyvora-ml`, then install "
        f"{_full_wheel_hint()} again", UserWarning, stacklevel=3)


#: both wheels are installed in one environment. All of the full package's files are there, so it works
#: as the full package (it used to keep the runtime's limits on), and says once how to clean up.
try:
    _BOTH_INSTALLED = FLAVOR == "runtime" and _both_installed()
except Exception:  # an unusual install (zipped, frozen): keep the runtime's behaviour, never fail the import
    _BOTH_INSTALLED = False
if _BOTH_INSTALLED:
    FLAVOR = "full"
    _warn_both_installed()


def _runtime_only_message(fullname: str) -> str:
    """What to do about importing a training module in the runtime package. No PyPI advice: the wheels
    are published on the project's releases page. No closing period: Python 3.15 appends a suggestion."""
    try:
        wheel = _full_wheel_hint()
    except Exception:  # the advice must never hide the error itself
        wheel = "the axyvora-ml wheel"
    return (f"{fullname} is not part of the axyvora-runtime package (inference only: load_model, "
            "InferenceSession, serving, CLI). For training APIs, replace it with the full package: "
            f"`python -m pip uninstall -y axyvora-runtime`, install {wheel}, then restart Python (in a "
            "notebook, use %pip instead of python -m pip, then restart the kernel)")


class _RuntimeOnlyFinder:
    """In the runtime package, turn imports of omitted training modules into a clear error."""

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname.startswith(__name__ + ".") and fullname[len(__name__) + 1:] in RUNTIME_EXCLUDED:
            raise ModuleNotFoundError(_runtime_only_message(fullname), name=fullname)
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
    if name in _NN_NAMES:  # nn layers / losses / containers at the top level: ax.Linear, ax.Sequential, ...
        from . import nn as _nn

        return getattr(_nn, name)
    raise AttributeError(f"module 'axyvora' has no attribute {name!r}")


def __dir__() -> list:  # tab completion in REPLs / Jupyter includes the lazily imported names
    lazy = set(_LAZY_SUBPACKAGES) | set(_TRAIN_NAMES) | {"compile"}
    if FLAVOR == "runtime":
        lazy -= set(RUNTIME_EXCLUDED) | set(_TRAIN_NAMES)
    else:
        lazy |= set(_NN_NAMES)
    return sorted(set(globals()) | lazy)
