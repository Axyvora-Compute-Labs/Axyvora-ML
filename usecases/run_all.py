"""Run every use case and collect their reports (the code is ``python -m axyvora.usecases``).

    python usecases/run_all.py --quick                 # small data and fewer steps (about a minute)
    python usecases/run_all.py --out results/usecases  # full runs; one JSON per use case + REPORT.md
    python usecases/run_all.py --only fraud_detection,demand_forecasting

From a checkout of the repository this uses its ``src/``; anywhere else, the installed package.
"""

from __future__ import annotations

import sys

import _common  # noqa: F401  (from a checkout, puts the repository's src/ first on sys.path)

from axyvora.usecases import names
from axyvora.usecases.__main__ import main


def discover() -> list:
    """Use-case names (kept for scripts written against the old runner)."""
    return names()


if __name__ == "__main__":
    sys.exit(main())
