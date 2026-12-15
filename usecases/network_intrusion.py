"""Network intrusion detection: known attacks, a held-out "zero-day", and explained alerts.

The code is in ``axyvora.usecases.network_intrusion``, installed with the package: ``python -m
axyvora.usecases.network_intrusion [--quick]``. This script runs it from a checkout of the repository.
"""

import _common  # noqa: F401  (from a checkout, puts the repository's src/ first on sys.path)

from axyvora.usecases.network_intrusion import *  # noqa: F401,F403
from axyvora.usecases.network_intrusion import run

if __name__ == "__main__":
    _common.main(run)
