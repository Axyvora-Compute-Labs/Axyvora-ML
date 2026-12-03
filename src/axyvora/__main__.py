"""``python -m axyvora``: the ``axyvora`` command (useful where the scripts directory is not on PATH)."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
