"""Multi-agency federated learning: a shared readmission model without sharing patient records.

The code is in ``axyvora.usecases.federated_agencies``, installed with the package: ``python -m
axyvora.usecases.federated_agencies [--quick]``. This script runs it from a checkout of the repository.
"""

import _common  # noqa: F401  (from a checkout, puts the repository's src/ first on sys.path)

from axyvora.usecases.federated_agencies import *  # noqa: F401,F403
from axyvora.usecases.federated_agencies import run

if __name__ == "__main__":
    _common.main(run)
