"""Card-fraud scoring: an imbalanced, cost-sensitive classifier shipped behind an HTTP endpoint.

The code is in ``axyvora.usecases.fraud_detection``, installed with the package: ``python -m
axyvora.usecases.fraud_detection [--quick]``. This script runs it from a checkout of the repository.
"""

import _common  # noqa: F401  (from a checkout, puts the repository's src/ first on sys.path)

from axyvora.usecases.fraud_detection import *  # noqa: F401,F403
from axyvora.usecases.fraud_detection import run

if __name__ == "__main__":
    _common.main(run)
