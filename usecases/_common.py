"""Compatibility shim: the shared pieces of the use cases live in ``axyvora.usecases`` (installed with the
package). Scripts that do ``from _common import Report, main, ...`` keep working; from a checkout of
the repository, its ``src/`` comes first on ``sys.path``, so they use the code next to them.
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path and os.path.isdir(os.path.join(ROOT, "src")):
    sys.path.insert(0, os.path.join(ROOT, "src"))

from axyvora.usecases._common import (  # noqa: E402
    Report,
    batch_latency,
    expected_calibration_error,
    fit_temperature,
    load_test,
    main,
    parity,
    workdir_for,
)

__all__ = ["Report", "batch_latency", "expected_calibration_error", "fit_temperature", "load_test", "main",
           "parity", "workdir_for"]
