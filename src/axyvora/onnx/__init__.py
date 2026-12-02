"""ONNX interoperability: export Axyvora models to ONNX and import ONNX models.

Export (no third-party dependency — the protobuf encoder is built in)::

    import axyvora as ax

    ax.onnx.export(model, x[:1], "model.onnx", dynamic_batch=True)   # Module or function
    ax.onnx.export("model.axm", path="model.onnx")                   # existing .axm file

Import::

    net = ax.onnx.load("model.onnx")            # nn.Module: run, differentiate, fine-tune
    sess = ax.onnx.load_session("model.onnx")   # InferenceSession (also: ax.load_model("model.onnx"))

The exporter targets ONNX opset 17 (IR version 8), supported by ONNX Runtime
1.13+ and most other runtimes.  See ``docs/onnx.md`` for the operator coverage
and limitations.
"""

from .export import IR_VERSION, OPSET, OnnxExportError, export, register_op, supported_ops, to_model_proto

_IMPORTER_NAMES = ("OnnxImportError", "OnnxModel", "load", "load_program", "load_session", "supported_onnx_ops")


def __getattr__(name: str):  # the importer builds nn.Modules: load it only when used (not in the runtime package)
    if name in _IMPORTER_NAMES:
        from . import importer

        return getattr(importer, name)
    raise AttributeError(f"module 'axyvora.onnx' has no attribute {name!r}")

__all__ = [
    "export", "to_model_proto", "register_op", "supported_ops", "OnnxExportError", "OPSET", "IR_VERSION",
    "load", "load_session", "load_program", "OnnxModel", "OnnxImportError", "supported_onnx_ops",
]
