"""Model audit: what is inside a model, what changed between versions, and exactly what it computes.

For reviews of models before they go to production, and for regulated settings that must explain a
deployed artifact::

    axyvora audit model.axm                         # parameter statistics and findings (NaN, dead units, ...)
    axyvora audit model.axm --html report.html      # the same as an interactive page (histograms, heatmaps)
    axyvora audit v1.axm --diff v2.axm              # what changed, tensor by tensor
    axyvora decompile model.axm -o src/             # src/model.py: the exported graph as readable Python
    axyvora compile src/model.py -o model2.axm      # and back, after reading or editing it

    from axyvora import audit
    rep = audit.stats("model.axm")                  # also .onnx, .safetensors, .npz, an nn.Module or a dict
    print(rep.summary()); rep.findings              # [Finding('critical', 'fc1.weight', '3 NaN ...'), ...]
    d = audit.diff("v1.axm", "v2.axm"); d["fc1.weight"].rel_l2
    src = audit.decompile("model.axm", "src/")     # checks the generated model agrees exactly
    audit.to_html(rep, "report.html", diff=d)

Statistics are exact (float64, streamed over the tensor in chunks), so they scale to large models;
histograms use at most a million values at a fixed stride. The decompiled ``model.py`` is an
``nn.Module`` whose ``forward`` lists every operation of the exported graph with the shape it
produces, and whose parameters keep their exported names, so ``axyvora compile`` gives back an
equivalent file and :func:`diff` can compare the two.
"""

from __future__ import annotations

from .decompile import Decompiled, check_decompiled, compile_model, decompile, op, outputs, place, tensors
from .params import Finding, ParameterDiff, ParameterReport, TensorChange, TensorStats, diff, load_parameters, stats
from .report import to_html

__all__ = ["load_parameters", "stats", "diff", "TensorStats", "Finding", "ParameterReport", "TensorChange",
           "ParameterDiff", "decompile", "compile_model", "Decompiled", "check_decompiled", "op", "place",
           "tensors", "outputs", "to_html"]
