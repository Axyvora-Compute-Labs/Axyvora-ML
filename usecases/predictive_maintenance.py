"""Predictive maintenance on the edge: diagnose machine faults from vibration, on a microcontroller.

The code is in ``axyvora.usecases.predictive_maintenance``, installed with the package: ``python -m
axyvora.usecases.predictive_maintenance [--quick]``. This script runs it from a checkout of the repository.
"""

import _common  # noqa: F401  (from a checkout, puts the repository's src/ first on sys.path)

from axyvora.usecases.predictive_maintenance import *  # noqa: F401,F403
from axyvora.usecases.predictive_maintenance import run

if __name__ == "__main__":
    _common.main(run)
