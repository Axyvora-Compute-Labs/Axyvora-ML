"""Run every production use case and collect their reports.

    python usecases/run_all.py --quick                 # CI smoke run: smaller data, fewer steps
    python usecases/run_all.py --out results/usecases  # full runs; one JSON per use case + REPORT.md
    python usecases/run_all.py --only fraud_detection,demand_forecasting

Each use case runs in its own process and exits non-zero when one of its quality gates fails, so
the exit code of this script is non-zero when any gate fails anywhere.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def discover() -> list[str]:
    """Use-case names: every ``usecases/<name>.py`` except helpers (``_*.py``) and this runner."""
    names = [os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(HERE, "*.py"))]
    return sorted(n for n in names if not n.startswith("_") and n != "run_all")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="smaller data and fewer steps (CI smoke run)")
    parser.add_argument("--only", help="comma-separated use-case names (default: all)")
    parser.add_argument("--out", help="directory for <name>.json reports and REPORT.md (default: a temp dir)")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per use case")
    args = parser.parse_args(argv)
    names = discover()
    if args.only:
        wanted = [n.strip() for n in args.only.split(",") if n.strip()]
        unknown = sorted(set(wanted) - set(names))
        if unknown:
            parser.error(f"unknown use case(s) {unknown}; available: {names}")
        names = [n for n in names if n in wanted]
    out = args.out or tempfile.mkdtemp(prefix="axyvora-usecases-")
    os.makedirs(out, exist_ok=True)
    failures, sections = [], []
    for name in names:
        report_path = os.path.join(out, f"{name}.json")
        cmd = [sys.executable, os.path.join(HERE, f"{name}.py"), "--json", report_path,
               "--workdir", os.path.join(out, name)] + (["--quick"] if args.quick else [])
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
            code, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as e:
            code, stdout, stderr = -1, e.stdout or "", f"timed out after {args.timeout}s"
        status = "PASS" if code == 0 else "FAIL"
        print(f"{status}  {name:<28} {time.time() - t0:7.1f}s")
        if code != 0:
            failures.append(name)
            print(stdout[-3000:] if isinstance(stdout, str) else stdout)
            print(stderr[-3000:] if isinstance(stderr, str) else stderr)
        if os.path.isfile(report_path):
            with open(report_path, encoding="utf-8") as f:
                sections.append(_markdown(json.load(f)))
    with open(os.path.join(out, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write(f"# Use-case reports ({'quick' if args.quick else 'full'} runs)\n\n" + "\n\n".join(sections) + "\n")
    print(f"\n{len(names) - len(failures)} passed, {len(failures)} failed; reports in {out}")
    return 1 if failures else 0


def _markdown(rep: dict) -> str:
    def fmt(v: object) -> str:
        return f"{v:.4g}" if isinstance(v, float) else str(v)

    lines = [f"## {rep['title']}", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {k} | {fmt(v)} |" for k, v in rep["metrics"].items()]
    lines += ["", "| Gate | Result | Detail |", "|---|---|---|"]
    lines += [f"| {g['gate']} | {'pass' if g['passed'] else '**FAIL**'} | {g['detail']} |" for g in rep["gates"]]
    lines += [""] + [f"* {n}" for n in rep.get("notes", [])]
    return "\n".join(lines).rstrip()


if __name__ == "__main__":
    sys.exit(main())
