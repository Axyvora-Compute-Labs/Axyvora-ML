"""Decompile exported models (``.axm``, ``.onnx``) into readable, trainable Python, and compile it back."""

from __future__ import annotations

import datetime as _dt
import hashlib
import importlib.util
import json
import keyword
import os
import re
import sys
from typing import Any, Optional

import numpy as np

from .._version import __version__

__all__ = ["op", "place", "tensors", "outputs", "Decompiled", "decompile", "compile_model", "check_decompiled"]


# --------------------------------------------------------------------------- #
# helpers used by the generated code
# --------------------------------------------------------------------------- #
def op(name: str, *inputs: Any, **attrs: Any) -> Any:
    """Apply the Axyvora operator ``name`` (as recorded in exported graphs) to tensors. It is the same
    function the ``.axm`` file runs, and it is differentiable, so decompiled models can be trained."""
    from .._tensor import Tensor
    from ..jit.graph import resolve_function

    return resolve_function(name).apply(*[x if isinstance(x, Tensor) else Tensor(x) for x in inputs], **attrs)


def place(module: Any, dotted: str, array: np.ndarray, trainable: bool = True) -> None:
    """Register ``array`` on ``module`` under the dotted name ``dotted`` (``"encoder.0.weight"``), creating
    plain container modules on the way, so ``state_dict()`` keeps the exported names."""
    from .._tensor import Parameter, Tensor
    from ..nn.modules.module import Module

    *path, leaf = dotted.split(".")
    for part in path:
        child = module._modules.get(part) if hasattr(module, "_modules") else None
        if child is None:
            child = Module()
            module.add_module(part, child) if hasattr(module, "add_module") else setattr(module, part, child)
        module = child
    if trainable:
        module.register_parameter(leaf, Parameter(np.array(array)))
    else:
        module.register_buffer(leaf, Tensor(np.array(array)))


def tensors(module: Any) -> dict:
    """``{dotted name: tensor}`` of a module's parameters and buffers (what the generated code reads)."""
    out = dict(module.named_buffers())
    out.update(module.named_parameters())
    return out


def outputs(tree_json: Any, values: list) -> Any:
    """Arrange flat outputs in the structure the model returned when it was exported."""
    from ..jit.graph import decode_tree
    from ..tree import tree_unflatten

    return tree_unflatten(decode_tree(tree_json), values)


# --------------------------------------------------------------------------- #
# code generation
# --------------------------------------------------------------------------- #
def _program(source: Any, example_inputs: Any) -> tuple:
    """``(ExportedProgram, description, sha256 or None)`` for a path, a program or a module."""
    from ..deploy import ExportedProgram, export

    if isinstance(source, ExportedProgram):
        return source, "an ExportedProgram", None
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        ext = os.path.splitext(path)[1].lower()
        if ext not in (".axm", ".onnx"):
            raise ValueError(f"can decompile .axm and .onnx files, not {path!r}")
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        if ext == ".axm":
            return ExportedProgram.load(path), os.path.basename(path), digest
        if ext == ".onnx":
            from ..onnx import load_program

            return load_program(path), os.path.basename(path), digest
        raise ValueError(f"can decompile .axm and .onnx files, not {path!r}")
    if example_inputs is None:
        raise ValueError("decompiling a module needs example_inputs (it is exported first)")
    return export(source, example_inputs), type(source).__name__, None


def _identifier(text: str, taken: set) -> str:
    import builtins

    name = re.sub(r"\W+", "_", text).strip("_").lower() or "value"
    if name[0].isdigit() or keyword.iskeyword(name):
        name = f"v_{name}"
    if hasattr(builtins, name):  # `input`, `max`, ...: keep the builtins usable
        name += "_"
    base, k = name, 2
    while name in taken:
        name, k = f"{base}_{k}", k + 1
    taken.add(name)
    return name


def _name(dim: Any) -> str:
    """A dimension's name as a double-quoted Python literal."""
    return json.dumps(dim, ensure_ascii=False)


def _sym_expr(sym: Any) -> str:
    parts = []
    for coef, names in sym.terms:
        factors = [f"dims[{_name(n)}]" for n in names]
        if coef != 1 or not factors:
            factors.insert(0, str(coef))
        parts.append(" * ".join(factors))
    return " + ".join(parts) if parts else "0"


def _literal(v: Any) -> str:
    """Python source for an attribute value (``Sym`` sizes become expressions over ``dims``)."""
    from ..jit.graph import Sym

    if isinstance(v, Sym):
        return _sym_expr(v)
    if isinstance(v, bool) or v is None:
        return repr(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return repr(f) if np.isfinite(f) else f'float("{f!r}")'
    if isinstance(v, str):
        return repr(v)
    if isinstance(v, tuple):
        inner = ", ".join(_literal(x) for x in v)
        return f"({inner},)" if len(v) == 1 else f"({inner})"
    if isinstance(v, list):
        return "[" + ", ".join(_literal(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{_literal(k)}: {_literal(x)}" for k, x in v.items()) + "}"
    if isinstance(v, np.dtype) or (isinstance(v, type) and issubclass(v, np.generic)):
        return f'np.dtype("{np.dtype(v).name}")'
    return repr(str(v))  # devices


def _example_arrays(prog: Any, dims: dict) -> list:
    rng = np.random.default_rng(0)
    arrays = []
    for spec in prog.inputs:
        shape = tuple(dims.get(s, 2) if isinstance(s, str) else int(s) for s in spec.shape)
        if spec.dtype.kind == "f":
            arrays.append(rng.standard_normal(shape).astype(spec.dtype))
        else:  # token ids, masks: zeros are valid for every embedding and index
            arrays.append(np.zeros(shape, dtype=spec.dtype))
    return arrays


def _probe(prog: Any, arrays: list, dims: dict) -> dict:
    """``{value id: (dtype, shape)}`` from one run of the graph on ``arrays``."""
    from ..jit.graph import NULL_CTX, resolve, resolve_function

    env = dict(zip(prog.graph.inputs, arrays))
    env.update(prog.graph.constants)
    meta = {v: (np.asarray(a).dtype.name, tuple(np.shape(a))) for v, a in env.items()}
    for n in prog.graph.nodes:
        fn = n.fn if n.fn is not None else resolve_function(n.op)
        r = np.asarray(fn.forward(NULL_CTX, *[env[i] for i in n.inputs], **resolve(n.attrs, dims)))
        env[n.output] = r
        meta[n.output] = (r.dtype.name, tuple(r.shape))
    return meta


def _shape_note(meta: tuple) -> str:
    dtype, shape = meta
    return f"{dtype}[{', '.join(str(d) for d in shape)}]"


def _is_leaf(tree: Any) -> bool:
    from ..tree import tree_unflatten

    marker = object()
    try:
        return tree_unflatten(tree, [marker]) is marker
    except Exception:  # noqa: BLE001 - a structure of more than one leaf
        return False


def _text(value: Any) -> str:
    """``value`` as part of a comment or docstring. Names in a model file are untrusted: a quote or a line
    break in one would end the comment, and the rest of the name would run as code."""
    return "".join(c if c.isprintable() else "?" for c in str(value)).replace("\\", "/").replace('"', "'")


_HEADER = '''"""{title}

Decompiled by Axyvora ML {version} from {source}{digest} on {date}.
Producer: {producer}.  Graph: {nodes} operations, {params:,} parameters in {weights} tensors.

Inputs:  {inputs}
Outputs: {outputs}

Each line of ``forward`` is one operation of the exported graph, in order, with the shape it produced
for the example inputs ({example}). ``python model.py`` checks that this file computes what the
exported model computes; ``axyvora compile model.py -o model.axm`` exports it again. It is an ordinary
Axyvora ``nn.Module``: every floating-point weight is a trainable parameter. It is the exported
(inference) graph: dropout is gone and normalisation layers use their stored statistics.
"""

import os

import numpy as np

import axyvora as ax
from axyvora.audit import op, outputs, place, tensors

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "{weights_file}")

#: how `axyvora compile` exports this model again (the original file's input and output specification)
EXPORT = {export}
#: the structure of the outputs
OUT_TREE = {out_tree}
'''


def _render(prog: Any, title: str, source: str, digest: Optional[str], weights_file: str) -> tuple:
    from ..jit.graph import encode_tree

    dims = dict(prog.example_dims)
    for spec in prog.inputs:
        for s in spec.shape:
            if isinstance(s, str):
                dims.setdefault(s, 2)
    arrays = _example_arrays(prog, dims)
    meta = _probe(prog, arrays, dims)

    taken = {"self", "t", "dims", "np", "ax", "op", "outputs", "place", "tensors"}
    names: dict = {}
    args = []
    for v, spec in zip(prog.graph.inputs, prog.inputs):
        names[v] = _identifier(spec.name, taken)
        args.append(names[v])
    for v, wname in prog.const_names.items():
        names[v] = f"t[{wname!r}]"

    dyn = {}
    for spec in prog.inputs:
        for axis, s in enumerate(spec.shape):
            if isinstance(s, str):
                dyn.setdefault(spec.name, {})[axis] = s
    export_kwargs = {"input_names": [s.name for s in prog.inputs], "output_names": [s.name for s in prog.outputs]}
    if dyn:
        export_kwargs["dynamic_axes"] = dyn
    if prog.metadata:
        export_kwargs["metadata"] = prog.metadata

    weights = prog.weights
    trainable = {n for n, a in weights.items() if a.dtype.kind == "f" and not re.fullmatch(r"const_\d+(_\d+)?", n)}
    created = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d")
    title = _text(title)
    digest = f" (sha256 {digest[:16]}...)" if digest else ""
    producer = prog.metadata.get("producer", "axyvora-ml") if isinstance(prog.metadata, dict) else "axyvora-ml"
    example = _text(", ".join(f"{k}={v}" for k, v in sorted(dims.items())) or "fixed shapes")
    head = _HEADER.format(
        title=title, version=__version__, source=_text(source), digest=digest, date=created, producer=_text(producer),
        nodes=len(prog.graph.nodes), params=int(sum(a.size for a in weights.values())), weights=len(weights),
        inputs=_text("; ".join(repr(s) for s in prog.inputs)),
        outputs=_text("; ".join(repr(s) for s in prog.outputs)), example=example, weights_file=weights_file,
        export=repr(export_kwargs), out_tree=repr(encode_tree(prog.out_tree)))

    lines = ["", "", "class Model(ax.nn.Module):",
             f'    """{title}"""',
             "",
             "    def __init__(self, weights: str = WEIGHTS) -> None:",
             "        super().__init__()",
             "        loaded = ax.load_safetensors(weights)",
             f"        trainable = {sorted(trainable)!r}" if len(trainable) < 40 else
             "        trainable = {n for n, a in loaded.items() if a.dtype.kind == 'f' and not n.startswith('const_')}",
             "        for name, array in loaded.items():",
             "            place(self, name, np.asarray(getattr(array, 'data', array)), trainable=name in trainable)",
             "",
             f"    def forward(self, {', '.join(args)}):",
             "        t = tensors(self)"]
    from ..jit.graph import has_sym

    if any(has_sym(n.attrs) for n in prog.graph.nodes):
        found = {}
        for spec, arg in zip(prog.inputs, args):
            for axis, s in enumerate(spec.shape):
                if isinstance(s, str) and s not in found:
                    found[s] = f"{arg}.shape[{axis}]"
        if found:
            lines.append("        dims = {" + ", ".join(f"{_name(k)}: {v}" for k, v in found.items()) + "}")
    scope = None
    for n in prog.graph.nodes:
        if n.scope != scope:
            scope = n.scope
            if scope:
                cls = prog.modules.get(scope, "")
                lines.append(f"        # {_text(scope)}" + (f" ({_text(cls)})" if cls else ""))
        out = _identifier(f"{n.op}_{n.output}", taken)
        names[n.output] = out
        call = ", ".join([repr(n.op)] + [names[i] for i in n.inputs] +
                         [f"{k}={_literal(v)}" if k.isidentifier() and not keyword.iskeyword(k)
                          else f"**{{{k!r}: {_literal(v)}}}" for k, v in n.attrs.items()])
        lines.append(f"        {out} = op({call})  # {_shape_note(meta[n.output])}")
    results = [names[v] for v in prog.graph.outputs]
    if _is_leaf(prog.out_tree):
        lines.append(f"        return {results[0]}")
    else:
        lines.append(f"        return outputs(OUT_TREE, [{', '.join(results)}])")

    lines += ["", "", "def example_inputs():",
              '    """Inputs of the right shapes and types (the ones used for the shape comments above)."""',
              "    rng = np.random.default_rng(0)",
              "    return ("]
    for spec in prog.inputs:
        shape = tuple(dims.get(s, 2) if isinstance(s, str) else int(s) for s in spec.shape)
        if spec.dtype.kind == "f":
            lines.append(f'        ax.tensor(rng.standard_normal({shape!r}).astype("{spec.dtype.name}")),')
        else:
            lines.append(f'        ax.tensor(np.zeros({shape!r}, dtype="{spec.dtype.name}")),')
    lines += ["    )", "", "", "def build():",
              '    """The model and example inputs: what `axyvora compile` exports."""',
              "    return Model(), example_inputs()",
              "", "", 'if __name__ == "__main__":',
              "    from axyvora.audit import check_decompiled",
              "",
              "    print(check_decompiled(__file__))", ""]
    return head + "\n".join(lines), arrays, dims


class Decompiled:
    """A decompiled model on disk: ``path`` (the Python file), ``weights`` (its safetensors file) and the
    ``source`` text. :meth:`check` compares it with the exported model."""

    def __init__(self, path: str, weights: str, program: Any, example_inputs: list, dims: dict) -> None:
        self.path, self.weights, self.program = path, weights, program
        self._inputs, self._dims = example_inputs, dims
        with open(path, encoding="utf-8") as f:
            self.source = f.read()

    def load(self) -> Any:
        """Import the generated file and return its ``Model()``."""
        return _import(self.path).Model()

    def check(self, inputs: Optional[list] = None) -> dict:
        """Run the decompiled model and the exported program on the same inputs; returns
        ``{"max_abs_diff": float, "outputs": int, "exact": bool}``."""
        return _check(self.path, self.program, inputs or self._inputs)

    def __repr__(self) -> str:
        return f"Decompiled({self.path!r}, {len(self.program.graph.nodes)} operations)"


def _import(path: str) -> Any:
    name = f"_axyvora_decompiled_{hashlib.sha256(os.path.abspath(path).encode()).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _flat(x: Any) -> list:
    from ..tree import tree_flatten

    leaves, _ = tree_flatten(x)
    return [np.asarray(getattr(v, "data", v)) for v in leaves]


def _check(path: str, program: Any, arrays: list) -> dict:
    from .. import no_grad
    from ..deploy import InferenceSession

    model = _import(path).Model()
    model.eval()
    with no_grad():
        got = _flat(model(*[__import__("axyvora").tensor(a) for a in arrays]))
    want = _flat(InferenceSession(program).run(*arrays))
    diffs = [float(np.max(np.abs(np.asarray(g, np.float64) - np.asarray(w, np.float64)))) if np.size(g) else 0.0
             for g, w in zip(got, want)]
    worst = max(diffs) if diffs else 0.0
    return {"max_abs_diff": worst, "outputs": len(want), "exact": worst == 0.0 and len(got) == len(want)}


def check_decompiled(path: str) -> str:
    """What ``python model.py`` prints: the file runs, and exports again to an equivalent program."""
    import tempfile

    from .. import no_grad

    module = _import(path)
    model, example = module.build()
    model.eval()
    with no_grad():
        got = _flat(model(*example))
    with tempfile.TemporaryDirectory() as tmp:
        prog = compile_model(path, os.path.join(tmp, "model.axm"))
    want = _flat(prog.session().run(*[np.asarray(getattr(x, "data", x)) for x in example]))
    worst = max((float(np.max(np.abs(np.asarray(g, np.float64) - np.asarray(w, np.float64)))) for g, w in
                 zip(got, want)), default=0.0)
    shapes = ", ".join(f"{g.dtype}{list(g.shape)}" for g in got)
    return (f"{os.path.basename(path)}: runs ({shapes}); compiled again it computes the same "
            f"(largest difference {worst:.3g}): axyvora compile {os.path.basename(path)} -o model.axm")


def decompile(source: Any, outdir: str, *, example_inputs: Any = None, check: bool = True,
              title: Optional[str] = None) -> Decompiled:
    """Write ``outdir/model.py`` (an ``nn.Module`` whose ``forward`` is the exported graph, one operation
    per line with its shape) and ``outdir/weights.safetensors``.

    ``source`` is an ``.axm`` or ``.onnx`` file, an ``ExportedProgram``, or a module (with
    ``example_inputs``). With ``check`` the generated model is run against the exported program on example
    inputs and must agree exactly, or :class:`RuntimeError` is raised.
    """
    from ..serialization import save_safetensors

    prog, desc, digest = _program(source, example_inputs)
    os.makedirs(outdir, exist_ok=True)
    weights_file = "weights.safetensors"
    text, arrays, dims = _render(prog, title or f"Model decompiled from {desc}", desc, digest, weights_file)
    save_safetensors({k: np.asarray(v, order="C") for k, v in prog.weights.items()},  # (ascontiguousarray: 0-d -> 1-d)
                     os.path.join(outdir, weights_file))
    path = os.path.join(outdir, "model.py")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    result = Decompiled(path, os.path.join(outdir, weights_file), prog, arrays, dims)
    if check:
        report = result.check()
        if not report["exact"]:
            raise RuntimeError(f"the decompiled model differs from {desc} by up to {report['max_abs_diff']:.3g}")
    return result


def compile_model(source: Any, out: str, *, example_inputs: Any = None, onnx: Optional[str] = None,
                  **export_kwargs: Any) -> Any:
    """Export a model to ``out`` (``.axm``), and to ``onnx`` too if given. ``source`` is a Python file
    defining ``build() -> (model, example_inputs)`` (and optionally ``EXPORT``, keyword arguments for
    :func:`axyvora.export`), as :func:`decompile` writes, or a module with ``example_inputs``. Returns the
    :class:`~axyvora.deploy.ExportedProgram`. Compiling a file runs its code."""
    from ..deploy import export

    if isinstance(source, (str, os.PathLike)):
        module = _import(os.fspath(source))
        if not hasattr(module, "build"):
            raise ValueError(f"{source} has no build() returning (model, example_inputs)")
        model, example_inputs = module.build()
        export_kwargs = {**getattr(module, "EXPORT", {}), **export_kwargs}
    else:
        model = source
        if example_inputs is None:
            raise ValueError("compiling a module needs example_inputs")
    if "dynamic_axes" in export_kwargs:  # JSON turned the axis numbers into strings
        export_kwargs["dynamic_axes"] = {k: {int(a): n for a, n in v.items()}
                                         for k, v in export_kwargs["dynamic_axes"].items()}
    prog = export(model, example_inputs, out, **export_kwargs)
    if onnx:
        from ..onnx import export as onnx_export

        onnx_export(prog, path=onnx)
    return prog
