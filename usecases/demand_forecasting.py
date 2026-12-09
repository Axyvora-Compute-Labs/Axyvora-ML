"""Retail demand forecasting for replenishment: a global forecaster that has to earn its place.

The code is in ``axyvora.usecases.demand_forecasting``, installed with the package: ``python -m
axyvora.usecases.demand_forecasting [--quick]``. This script runs it from a checkout of the repository.
"""

import _common  # noqa: F401  (from a checkout, puts the repository's src/ first on sys.path)

from axyvora.usecases.demand_forecasting import *  # noqa: F401,F403
from axyvora.usecases.demand_forecasting import run

if __name__ == "__main__":
    _common.main(run)
