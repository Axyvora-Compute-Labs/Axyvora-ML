"""Graph-break reports: what keeps a model from being captured as one graph, where, and how to fix it.

``explain(model, *example_inputs)`` returns an :class:`ExplainReport`.

* **Axyvora models** are traced with a recording tracer. Every place where Python reads a
  traced value (``bool()``, ``if``, ``.item()``, ``float()``, ``.numpy()``), updates a tensor in
  place or calls ``.backward()`` is reported with the user's source line. Then the export paths
  are tried: strict export (what ``export`` / serving need), export with a dynamic batch
  dimension, and translation to ONNX (what the ``onnxruntime`` backend needs); their failures
  are reported too.
* **PyTorch models** go through ``torch._dynamo.explain``: graph count, graph breaks with their
  reasons and user stack, each mapped to a suggested fix.

Each :class:`GraphBreak` names the backends it affects: ``ax.jit`` survives data-dependent
branches by tracing one specialisation per distinct value (guards), while ``compile`` /
``export`` / ``onnxruntime`` need a single static graph.
"""

from __future__ import annotations

import logging
import os
import re
import traceback
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .base import framework_of, to_numpy

__all__ = ["GraphBreak", "ExplainReport", "explain"]

_STATIC = ("compile", "export", "onnxruntime")

_FIXES = {
    "data-dependent": (
        "Python reads a tensor value here (if/bool(), .item(), float(), int(), .numpy()). ax.jit traces one "
        "specialisation per distinct value (up to max_specializations, then runs eagerly); compile, export and "
        "ONNX cannot capture it. Fix: select with ax.where(cond, a, b) instead of `if`, take loop bounds from "
        "shapes (x.shape[0]), and move logging / .item() reads out of forward()."),
    "in-place": (
        "In-place update during capture (x[...] = v, x += y, .add_(), BatchNorm running statistics in training "
        "mode). Fix: use out-of-place ops (x = x + y, x = x.at[idx].set(v)) and call model.eval() before "
        "optimizing."),
    "backward": "`.backward()` inside the captured function: use ax.value_and_grad and axyvora.optim.functional.",
    "side-effect": "A stateful call (e.g. optimizer.step()) inside the captured function: use the functional "
                   "updates in axyvora.optim.functional.",
    "export": "The export paths (export, onnxruntime, serving) need one static graph; fix the reported "
              "problem, or use the jit/compile backends.",
    "dynamic-batch": (
        "The graph changes with the batch size (a batch dimension baked into the code, e.g. x.reshape(32, -1) "
        "or a Python loop over the batch). Use x.reshape(x.shape[0], -1) or -1 and batched ops; meanwhile pass "
        "dynamic=False (one graph per input shape)."),
    "onnx": "Ops without an ONNX translator: register one with ax.onnx.register_op (docs/onnx.md), or use the "
            "export / compile backends.",
    "training-mode": "The model is in training mode: dropout is random and BatchNorm uses batch statistics. "
                     "Call model.eval() before optimizing for inference.",
    "error": "Tracing failed; the message says why.",
}

_TORCH_FIXES = [
    (r"data.dependent|generic_jump|jump|__bool__|item\(\)|tensor\.item|unbacked|guard on data",
     "Data-dependent Python control flow: replace `if tensor:` with torch.where(...) or torch.cond(...); for "
     ".item() set torch._dynamo.config.capture_scalar_outputs = True or read the value outside the compiled "
     "region."),
    (r"print|logging|logger", "Remove print/logging from forward(), or guard it with "
                              "`if not torch.compiler.is_compiling():`."),
    (r"numpy", "Use torch ops instead of NumPy inside forward() (or set torch._dynamo.config.trace_numpy = True)."),
    (r"tolist|\.cpu\(\)|host", "Avoid host transfers (.tolist(), .numpy(), .cpu()) inside forward()."),
    (r"skip|inline|allow_in_graph|third.party",
     "Dynamo does not inline this function (it lives in a skipped module). If it is pure tensor code, mark it "
     "with torch.compiler.allow_in_graph."),
    (r"unsupported|not supported|call_function|graph break",
     "Dynamo cannot trace this call: rewrite it with torch ops, or wrap the helper in @torch.compiler.disable so "
     "only it runs eagerly."),
]
_TORCH_DEFAULT = "See https://pytorch.org/docs/stable/torch.compiler_troubleshooting.html"


@dataclass
class GraphBreak:
    """One reason the model is not a single static graph."""

    kind: str
    message: str
    location: str = ""
    suggestion: str = ""
    affects: tuple = ()
    severity: str = "break"  # "break" or "warning"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message, "location": self.location,
                "suggestion": self.suggestion, "affects": list(self.affects), "severity": self.severity}


@dataclass
class ExplainReport:
    """Result of :func:`explain`."""

    framework: str
    graph_count: int
    breaks: list = field(default_factory=list)
    ops: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    @property
    def num_breaks(self) -> int:
        return sum(1 for b in self.breaks if b.severity == "break")

    @property
    def ok(self) -> bool:
        """``True`` when nothing prevents capturing the model as one static graph."""
        return self.num_breaks == 0

    def format(self) -> str:
        lines = [f"{self.framework} model: {self.graph_count} graph(s), {self.num_breaks} break(s)"
                 + (f", {len(self.breaks) - self.num_breaks} warning(s)" if len(self.breaks) > self.num_breaks
                    else "")]
        for b in self.breaks:
            lines.append(f"  [{b.kind}] {b.location or '(location unknown)'}")
            lines.append(f"      {b.message.strip().splitlines()[0][:200]}")
            if b.affects:
                lines.append(f"      affects: {', '.join(b.affects)}")
            lines.append(f"      fix: {b.suggestion}")
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)

    __str__ = format

    def to_dict(self) -> dict:
        return {"framework": self.framework, "graph_count": self.graph_count, "num_breaks": self.num_breaks,
                "breaks": [b.to_dict() for b in self.breaks], "ops": self.ops, "notes": self.notes}


def explain(model: Any, *example_inputs: Any) -> ExplainReport:
    """Report what prevents ``model`` from being captured as one graph (see the module docstring)."""
    example = tuple(to_numpy(a) for a in example_inputs)
    fw = framework_of(model)
    if fw == "torch":
        return _explain_torch(model, example)
    if fw == "tensorflow":
        return ExplainReport("tensorflow", 1, notes=["graph-break analysis is not available for TensorFlow models: "
                                                      "tf.function(jit_compile=True) compiles the whole function "
                                                      "or raises"])
    return _explain_axyvora(model, example)


# --------------------------------------------------------------------------- #
# Axyvora
# --------------------------------------------------------------------------- #
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MACHINERY = tuple(os.path.join(_PKG, p) for p in ("_tensor.py", "_state.py", "jit", "accel", "ops", "autograd",
                                                    "_chain.py", "tree.py", "deploy.py"))


def _user_location() -> str:
    """The innermost stack frame in user code (else in Axyvora modules other than the tracing machinery)."""
    frames = traceback.extract_stack()[:-2]
    outside = [f for f in frames if not os.path.abspath(f.filename).startswith(_PKG)]
    candidates = outside or [f for f in frames if not os.path.abspath(f.filename).startswith(_MACHINERY)]
    if not candidates:
        return ""
    f = candidates[-1]
    return f"{f.filename}:{f.lineno}: {(f.line or '').strip()}"


class _Stop(Exception):
    pass


def _recording_tracer(events: list) -> Any:
    from ..jit.tracer import Tracer

    class RecordingTracer(Tracer):
        def __init__(self) -> None:
            super().__init__()
            self.allow_guards = True  # keep tracing after a value read (as ax.jit does)

        def concretize(self, t: Any) -> None:
            if self.is_traced(t):
                events.append(("data-dependent", _user_location(), "a traced value was converted to Python"))
            super().concretize(t)

        def inplace(self, t: Any) -> None:
            events.append(("in-place", _user_location(), "in-place update of a tensor"))
            raise _Stop

        def stateful_backward(self) -> None:
            events.append(("backward", _user_location(), ".backward() called"))
            raise _Stop

        def side_effect(self, what: str) -> None:
            events.append(("side-effect", _user_location(), f"{what} has side effects"))
            raise _Stop

    return RecordingTracer()


def _explain_axyvora(model: Any, example: tuple) -> ExplainReport:
    from .._state import no_grad
    from .._tensor import _make
    from ..jit.tracer import RANDOM_OPS, trace_scope
    from ..nn.modules.module import Module

    events: list = []
    tracer = _recording_tracer(events)
    inputs = []
    for a in example:
        t = _make(np.array(a, copy=True))  # tracing must not touch the caller's arrays
        tracer.add_input(t)
        inputs.append(t)
    completed = False
    try:
        with trace_scope(tracer), no_grad():
            model(*inputs)
        completed = True
    except _Stop:
        pass
    except Exception as e:  # noqa: BLE001 - reported
        events.append(("error", _user_location(), f"{type(e).__name__}: {e}"))
    report = ExplainReport("axyvora", 1 if completed else 0)
    counts: dict = {}
    for n in tracer.nodes:
        counts[n.op] = counts.get(n.op, 0) + 1
    report.ops = dict(sorted(counts.items(), key=lambda kv: -kv[1]))
    seen = set()
    for kind, loc, msg in events:
        if (kind, loc) in seen:
            continue
        seen.add((kind, loc))
        affects = ("jit (one specialisation per value)",) + _STATIC if kind == "data-dependent" else \
            ("jit",) + _STATIC
        report.breaks.append(GraphBreak(kind, msg, loc, _FIXES[kind], affects))
    if isinstance(model, Module) and model.training:
        report.breaks.append(GraphBreak("training-mode", "model.training is True", "", _FIXES["training-mode"],
                                        severity="warning"))
    if any(op in RANDOM_OPS for op in counts):
        report.notes.append("the graph contains random ops (e.g. dropout): outputs differ between calls")
    if completed and not events:
        _check_export_paths(model, example, report)
    elif events:
        report.notes.append("export paths not checked: fix the breaks above first")
    return report


def _check_export_paths(model: Any, example: tuple, report: ExplainReport) -> None:
    from .._tensor import _make
    from ..deploy import export

    def tensors() -> tuple:
        return tuple(_make(np.array(a, copy=True)) for a in example)

    try:
        prog = export(model, tensors())
    except Exception as e:  # noqa: BLE001
        report.breaks.append(GraphBreak("export", f"{type(e).__name__}: {e}", "", _FIXES["export"],
                                        ("export", "onnxruntime")))
        return
    if all(a.ndim for a in example):
        try:
            prog = export(model, tensors(), dynamic_batch=True)
        except Exception as e:  # noqa: BLE001
            report.breaks.append(GraphBreak("dynamic-batch", f"{type(e).__name__}: {e}", "", _FIXES["dynamic-batch"],
                                            ("compile (dynamic=True)", "export (dynamic=True)",
                                             "onnxruntime (dynamic=True)"), severity="warning"))
    try:
        from ..onnx import to_model_proto

        to_model_proto(prog)
    except Exception as e:  # noqa: BLE001
        report.breaks.append(GraphBreak("onnx", f"{type(e).__name__}: {e}", "", _FIXES["onnx"], ("onnxruntime",)))


# --------------------------------------------------------------------------- #
# PyTorch
# --------------------------------------------------------------------------- #
def _torch_fix(reason: str) -> str:
    low = reason.lower()
    for pattern, fix in _TORCH_FIXES:
        if re.search(pattern, low):
            return fix
    return _TORCH_DEFAULT


def _explain_torch(model: Any, example: tuple) -> ExplainReport:
    import torch
    import torch._dynamo as dynamo

    dev = next((p.device for p in model.parameters()), torch.device("cpu"))
    args = tuple(torch.from_numpy(np.ascontiguousarray(a)).to(dev) for a in example)
    quiet = logging.getLogger("torch._dynamo")
    level = quiet.level
    quiet.setLevel(logging.ERROR)  # the breaks are in the report; do not also print dynamo's warnings
    try:
        with torch.no_grad():
            out = dynamo.explain(model)(*args)
    finally:
        quiet.setLevel(level)
    report = ExplainReport("torch", int(out.graph_count))
    for br in out.break_reasons:
        reason = str(getattr(br, "reason", br))
        stack = list(getattr(br, "user_stack", []) or [])
        loc = ""
        if stack:
            f = stack[-1]
            loc = f"{f.filename}:{f.lineno}: {(f.line or '').strip()}"
        report.breaks.append(GraphBreak("graph-break", reason, loc, _torch_fix(reason), ("torch-compile",)))
    report.ops = {"ops_per_graph": [len(o) for o in getattr(out, "ops_per_graph", []) or []]}
    return report

