"""The HTML parameter explorer of :mod:`axyvora.audit`."""

from __future__ import annotations

import datetime as _dt
import json
import math
from typing import Any, Optional

from .._version import __version__
from ._page import PAGE
from .params import ParameterDiff, ParameterReport, stats

__all__ = ["to_html"]


def _clean(v: Any) -> Any:
    """JSON-ready: non-finite floats become null (JSON has no NaN)."""
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def to_html(report: Any, path: Optional[str] = None, *, diff: Optional[ParameterDiff] = None) -> str:
    """A self-contained HTML page for a :class:`ParameterReport` (or anything :func:`stats` reads): summary
    tiles, findings, parameters per module, a sortable and filterable table of every tensor, and for the
    selected tensor its statistics, a histogram of its values and a heatmap of its weights. With ``diff``
    (a :class:`ParameterDiff`) it also shows what changed. Written to ``path`` if given; returns the text.
    The page has no external assets (it works offline), and names from the model are only ever inserted
    as text."""
    rep = report if isinstance(report, ParameterReport) else stats(report)
    doc = rep.to_dict()
    payload = {"source": rep.source, "version": __version__,
               "created": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
               "parameters": doc["parameters"], "bytes": doc["bytes"], "by_dtype": doc["by_dtype"],
               "groups": doc["groups"], "findings": doc["findings"], "tensors": doc["tensors"],
               "diff": diff.to_dict() if diff is not None else None}
    # <, > and & as JSON escapes: model names can never be read as markup by the HTML parser
    data = json.dumps(_clean(payload), separators=(",", ":"), allow_nan=False)
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    text = PAGE.replace("__DATA__", data)
    if path:
        with open(path, "w", encoding="utf-8", newline="\n") as f:  # the same bytes on every platform
            f.write(text)
    return text
