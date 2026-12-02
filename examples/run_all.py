"""Run every example as a smoke test: ``python examples/run_all.py [--skip-slow]``.

Each example asserts that it actually learned something, so a non-zero exit
code means a regression.
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import time

SLOW = {"04_transformer_arithmetic.py", "05_char_lstm_textgen.py", "08_time_series_forecasting.py",
        "18_llm_generation.py"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-slow", action="store_true", help=f"skip {sorted(SLOW)}")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    scripts = sorted(glob.glob(os.path.join(here, "[0-9][0-9]_*.py")))
    failures = []
    skipped = 0
    for path in scripts:
        name = os.path.basename(path)
        if args.skip_slow and name in SLOW:
            print(f"SKIP  {name}")
            skipped += 1
            continue
        t0 = time.time()
        proc = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=args.timeout)
        status = "PASS" if proc.returncode == 0 else "FAIL"
        print(f"{status}  {name:<45} {time.time() - t0:6.1f}s")
        if proc.returncode != 0:
            failures.append(name)
            print(proc.stdout[-2000:])
            print(proc.stderr[-4000:])
    print(f"\n{len(scripts) - len(failures) - skipped} passed, {len(failures)} failed, {skipped} skipped")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
