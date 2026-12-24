"""ONNX Runtime, for the few places where Axyvora uses it itself: loaded with its telemetry switched off."""

from __future__ import annotations

import os
from types import ModuleType

__all__ = ["load"]


def load() -> ModuleType:
    """``import onnxruntime``, without the telemetry.

    ONNX Runtime's official builds send usage events to Microsoft unless ``ORT_DISABLE_TELEMETRY=1`` is set
    before the first import (its ``Privacy.md``). A value that is already set is kept, and nothing changes
    when the program has imported ONNX Runtime before.
    """
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    import onnxruntime

    return onnxruntime
