"""Public-benefits claims triage: fair, explained routing of claims to human review.

The code is in ``axyvora.usecases.benefits_triage``, installed with the package: ``python -m
axyvora.usecases.benefits_triage [--quick]``. This script runs it from a checkout of the repository.
"""

import _common  # noqa: F401  (from a checkout, puts the repository's src/ first on sys.path)

from axyvora.usecases.benefits_triage import *  # noqa: F401,F403
from axyvora.usecases.benefits_triage import run

if __name__ == "__main__":
    _common.main(run)
