"""Optional backends for PyTorch and TensorFlow models (reference points and deployment paths).

=================  =========================================================================
``torch-eager``    ``model(x)`` under ``torch.inference_mode()``
``torch-compile``  ``torch.compile`` (TorchDynamo graph capture + TorchInductor code generation:
                   C++/OpenMP on CPUs, Triton on GPUs). Modes ``default``, ``reduce-overhead``
                   (CUDA graphs on GPUs), ``max-autotune``, ``max-autotune-no-cudagraphs``.
                   ``dynamic=True`` marks the batch dimension dynamic (``mark_dynamic``), ``False``
                   compiles one graph per shape until ``torch._dynamo.config.recompile_limit``.
``torchscript``    ``torch.jit.trace`` + ``torch.jit.freeze`` + ``optimize_for_inference``
``torch-onnxrt``   ``torch.onnx.export`` (TorchScript-based exporter) + ONNX Runtime
``tensorrt``       ``torch_tensorrt.compile`` (NVIDIA GPUs only)
``tf-eager``       a Keras / ``tf.Module`` model called eagerly
``tf-xla``         ``tf.function(model, jit_compile=True)`` (XLA)
=================  =========================================================================

None of these packages is a dependency of Axyvora: a backend whose package is missing reports
"needs the optional package(s) ..." and is skipped by the benchmark harness.
"""

from __future__ import annotations

import copy
import io
import warnings
from typing import Any, Callable, Optional

import numpy as np

from .. import _onnxruntime
from .base import Backend, Runner, flat_outputs, register_backend, to_numpy

__all__ = ["TorchEagerBackend", "TorchCompileBackend", "TorchScriptBackend", "TorchOnnxRuntimeBackend",
           "TensorRTBackend", "TFEagerBackend", "TFXlaBackend"]


def _torch() -> Any:
    import torch

    return torch


def _torch_dtype(precision: str) -> Any:
    torch = _torch()
    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]


def _torch_model(model: Any, precision: str, device: str) -> Any:
    """``model`` in eval mode, or an eval-mode copy when it is not already in the requested
    precision and device (the caller's weights are never converted in place)."""
    torch = _torch()
    dtype, dev = _torch_dtype(precision), torch.device(device)
    tensors = list(model.parameters()) + list(model.buffers())
    same_dtype = all(t.dtype == dtype for t in tensors if t.is_floating_point())
    if same_dtype and all(t.device.type == dev.type for t in tensors):
        return model.eval()
    return copy.deepcopy(model).to(device=dev, dtype=dtype).eval()


class _TorchRunner(Runner):
    def __init__(self, fn: Callable[..., Any], device: str, precision: str, *, mark_dynamic: bool = False,
                 stats: Optional[Callable[[], dict]] = None, lazy: bool = False) -> None:
        torch = _torch()
        self.fn, self.device, self.dtype = fn, torch.device(device), _torch_dtype(precision)
        self.mark_dynamic, self._stats, self.lazy = mark_dynamic, stats, lazy
        self._cuda = self.device.type == "cuda"

    def prepare(self, args: Any) -> tuple:
        torch = _torch()
        out = []
        for a in args:
            t = a if torch.is_tensor(a) else torch.from_numpy(np.ascontiguousarray(to_numpy(a)))
            if t.is_floating_point() and t.dtype != self.dtype:
                t = t.to(self.dtype)
            t = t.to(self.device)
            if self.mark_dynamic and t.ndim and t.shape[0] >= 2:  # sizes 0/1 are always specialised
                torch._dynamo.mark_dynamic(t, 0)
            out.append(t)
        return tuple(out)

    def __call__(self, *args: Any) -> Any:
        with _torch().inference_mode():
            return self.fn(*args)

    def to_numpy(self, out: Any) -> list:
        return [to_numpy(o) for o in flat_outputs(out)]

    def sync(self) -> None:
        if self._cuda:
            _torch().cuda.synchronize()

    def timer(self, args: tuple) -> Optional[Callable[[], float]]:
        """CUDA-event timing of one call (``None`` on the CPU: the harness uses its wall clock)."""
        if not self._cuda:
            return None
        torch = _torch()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

        def once() -> float:
            start.record()
            self(*args)
            end.record()
            end.synchronize()
            return start.elapsed_time(end) * 1e-3

        return once

    def stats(self) -> dict:
        return self._stats() if self._stats else {}


class _TorchBackend(Backend):
    framework = "torch"
    requires = ("torch",)
    precisions = ("fp32", "fp16", "bf16")

    def availability(self, device: str = "cpu") -> Optional[str]:
        reason = super().availability(device)
        if reason or device == "cpu":
            return reason
        if device == "cuda" and not _torch().cuda.is_available():
            return "torch reports no CUDA device"
        return None if device in ("cuda", "mps") else f"unknown device {device!r}"


@register_backend
class TorchEagerBackend(_TorchBackend):
    name = "torch-eager"
    description = "PyTorch eager under inference_mode (baseline for the torch backends)"

    def build(self, model: Any, example: Optional[tuple], *, mode: str, dynamic: bool, precision: str,
              device: str) -> Runner:
        return _TorchRunner(_torch_model(model, precision, device), device, precision)


@register_backend
class TorchCompileBackend(_TorchBackend):
    name = "torch-compile"
    modes = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")
    captures_graph = True
    description = "torch.compile (TorchDynamo + TorchInductor: C++ on CPUs, Triton on GPUs)"

    #: set ``torch._dynamo.config.recompile_limit`` when not ``None`` (a global setting)
    recompile_limit: Optional[int] = None

    def build(self, model: Any, example: Optional[tuple], *, mode: str, dynamic: bool, precision: str,
              device: str) -> Runner:
        torch = _torch()
        from torch._dynamo.utils import counters

        if self.recompile_limit is not None:
            for key in ("recompile_limit", "cache_size_limit"):
                if hasattr(torch._dynamo.config, key):
                    setattr(torch._dynamo.config, key, int(self.recompile_limit))
                    break
        graphs0 = counters["stats"]["unique_graphs"]
        compiled = torch.compile(_torch_model(model, precision, device), mode=None if mode == "default" else mode,
                                 dynamic=None if dynamic else False)

        def stats() -> dict:  # counts every model compiled in this process since build (an upper bound)
            return {"graphs": counters["stats"]["unique_graphs"] - graphs0}

        runner = _TorchRunner(compiled, device, precision, mark_dynamic=dynamic, stats=stats, lazy=True)
        if example is not None:  # compile now: Inductor's first-call compilation is compile time
            runner(*runner.prepare(example))
            runner.sync()
        return runner


@register_backend
class TorchScriptBackend(_TorchBackend):
    name = "torchscript"
    needs_example = True
    captures_graph = True
    description = "torch.jit.trace + freeze + optimize_for_inference"

    def availability(self, device: str = "cpu") -> Optional[str]:
        reason = super().availability(device)
        if reason is None and not all(hasattr(_torch().jit, f) for f in ("trace", "freeze")):
            # TorchScript was deprecated, and recent releases (2.16) no longer have torch.jit.trace
            reason = (f"PyTorch {_torch().__version__} has no torch.jit.trace (TorchScript); "
                      "use torch-compile or torch-onnxrt")
        return reason

    def build(self, model: Any, example: Optional[tuple], *, mode: str, dynamic: bool, precision: str,
              device: str) -> Runner:
        torch = _torch()
        m = _torch_model(model, precision, device)
        probe = _TorchRunner(m, device, precision)
        with warnings.catch_warnings():  # recent torch versions deprecate TorchScript; it still works
            warnings.simplefilter("ignore", FutureWarning)
            warnings.simplefilter("ignore", DeprecationWarning)
            with torch.no_grad():  # not inference_mode: its tensors cannot be baked into a traced graph
                traced = torch.jit.trace(m, probe.prepare(example or ()), check_trace=False)
            frozen = torch.jit.freeze(traced.eval())
            try:
                frozen = torch.jit.optimize_for_inference(frozen)
            except Exception:  # noqa: BLE001 - optional extra pass (not available for every model/platform)
                pass
        return _TorchRunner(frozen, device, precision)


@register_backend
class TorchOnnxRuntimeBackend(_TorchBackend):
    name = "torch-onnxrt"
    requires = ("torch", "onnxruntime", "onnx")
    precisions = ("fp32",)
    needs_example = True
    captures_graph = True
    description = "torch.onnx.export (TorchScript exporter) + ONNX Runtime"

    def build(self, model: Any, example: Optional[tuple], *, mode: str, dynamic: bool, precision: str,
              device: str) -> Runner:
        ort = _onnxruntime.load()
        torch = _torch()
        m = _torch_model(model, precision, device)
        args = _TorchRunner(m, device, precision).prepare(example or ())
        names = [f"input_{i}" for i in range(len(args))]
        with torch.no_grad():
            ref = m(*args)
        n_out = len(flat_outputs(ref))
        outs = [f"output_{i}" for i in range(n_out)]
        axes = {n: {0: "batch"} for n in names + outs} if dynamic else None
        buf = io.BytesIO()
        kw = dict(input_names=names, output_names=outs, dynamic_axes=axes, opset_version=17)
        try:
            torch.onnx.export(m, args, buf, dynamo=False, **kw)
        except TypeError:  # torch versions without the `dynamo` switch
            torch.onnx.export(m, args, buf, **kw)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        sess = ort.InferenceSession(buf.getvalue(), so, providers=["CPUExecutionProvider"])
        return _OrtArrays(sess)


class _OrtArrays(Runner):
    def __init__(self, sess: Any) -> None:
        self.sess = sess
        self.names = [i.name for i in sess.get_inputs()]
        kinds = {"tensor(float)": np.float32, "tensor(int64)": np.int64, "tensor(int32)": np.int32}
        self.dtypes = [kinds.get(i.type) for i in sess.get_inputs()]

    def prepare(self, args: Any) -> tuple:
        return tuple(np.ascontiguousarray(to_numpy(a), dtype=dt) for a, dt in zip(args, self.dtypes))

    def __call__(self, *arrays: Any) -> Any:
        outs = [_torch().from_numpy(o) for o in self.sess.run(None, dict(zip(self.names, arrays)))]
        return outs[0] if len(outs) == 1 else tuple(outs)


@register_backend
class TensorRTBackend(_TorchBackend):
    name = "tensorrt"
    requires = ("torch", "torch_tensorrt")
    precisions = ("fp32", "fp16")
    needs_example = True
    captures_graph = True
    description = "Torch-TensorRT (NVIDIA GPUs)"

    def availability(self, device: str = "cpu") -> Optional[str]:
        reason = Backend.availability(self, device)
        if reason:
            return reason
        if device != "cuda":
            return "TensorRT runs on NVIDIA GPUs only (device='cuda')"
        return None if _torch().cuda.is_available() else "torch reports no CUDA device"

    def build(self, model: Any, example: Optional[tuple], *, mode: str, dynamic: bool, precision: str,
              device: str) -> Runner:  # pragma: no cover - needs an NVIDIA GPU
        import torch_tensorrt

        m = _torch_model(model, precision, device)
        inputs = []
        for a in example or ():
            shape = tuple(a.shape)
            if dynamic and len(shape):
                inputs.append(torch_tensorrt.Input(min_shape=(1,) + shape[1:], opt_shape=shape,
                                                   max_shape=(max(shape[0], 128),) + shape[1:],
                                                   dtype=_torch_dtype(precision) if a.dtype.kind == "f" else None))
            else:
                inputs.append(torch_tensorrt.Input(shape))
        trt = torch_tensorrt.compile(m, inputs=inputs, enabled_precisions={_torch_dtype(precision)})
        return _TorchRunner(trt, device, precision)


class _TFRunner(Runner):
    def __init__(self, fn: Callable[..., Any], lazy: bool = False) -> None:
        self.fn, self.lazy = fn, lazy

    def prepare(self, args: Any) -> tuple:
        import tensorflow as tf

        return tuple(a if hasattr(a, "numpy") and not isinstance(a, np.ndarray) else tf.constant(to_numpy(a))
                     for a in args)

    def __call__(self, *args: Any) -> Any:
        return self.fn(*args)


@register_backend
class TFEagerBackend(Backend):
    name = "tf-eager"
    framework = "tensorflow"
    requires = ("tensorflow",)
    description = "TensorFlow / Keras eager execution"

    def build(self, model: Any, example: Optional[tuple], *, mode: str, dynamic: bool, precision: str,
              device: str) -> Runner:  # pragma: no cover - needs tensorflow
        return _TFRunner(model)


@register_backend
class TFXlaBackend(Backend):
    name = "tf-xla"
    framework = "tensorflow"
    requires = ("tensorflow",)
    captures_graph = True
    description = "tf.function(jit_compile=True): XLA compilation"

    def build(self, model: Any, example: Optional[tuple], *, mode: str, dynamic: bool, precision: str,
              device: str) -> Runner:  # pragma: no cover - needs tensorflow
        import tensorflow as tf

        runner = _TFRunner(tf.function(model, jit_compile=True, reduce_retracing=dynamic), lazy=True)
        if example is not None:
            runner(*runner.prepare(example))
        return runner
