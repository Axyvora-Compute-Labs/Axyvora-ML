"""Run every use case and collect their reports.

    python -m axyvora.usecases --quick                 # small data and fewer steps (about 30 s)
    python -m axyvora.usecases --out results/usecases  # full runs: per use case a JSON report and a model card,
                                                       # and REPORT.md
    python -m axyvora.usecases --only fraud_detection,demand_forecasting
    python -m axyvora.usecases --list

Each use case runs in its own process and exits non-zero when one of its quality gates fails, so
the exit code is non-zero when any gate fails anywhere.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Optional

import axyvora
from axyvora.usecases import names


def _child_env() -> dict:
    """The environment for the use-case processes: they import the same axyvora as this one."""
    env = dict(os.environ)
    package_parent = os.path.dirname(os.path.dirname(os.path.abspath(axyvora.__file__)))
    env["PYTHONPATH"] = os.pathsep.join(p for p in (package_parent, env.get("PYTHONPATH")) if p)
    env["PYTHONIOENCODING"] = "utf-8"  # what main() decodes; Windows pipes default to the ANSI code page
    return env


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m axyvora.usecases", description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="smaller data and fewer steps (CI smoke run)")
    parser.add_argument("--only", help="comma-separated use-case names (default: all)")
    parser.add_argument("--out", help="directory for <name>.json reports, <name>.card.md model cards and REPORT.md "
                                      "(default: a temp dir)")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per use case")
    parser.add_argument("--list", action="store_true", help="print the use-case names and exit")
    args = parser.parse_args(argv)
    available = names()
    if args.list:
        print("\n".join(available))
        return 0
    selected = available
    if args.only:
        wanted = [n.strip() for n in args.only.split(",") if n.strip()]
        unknown = sorted(set(wanted) - set(available))
        if unknown:
            parser.error(f"unknown use case(s) {unknown}; available: {available}")
        selected = [n for n in available if n in wanted]
    out = args.out or tempfile.mkdtemp(prefix="axyvora-usecases-")
    os.makedirs(out, exist_ok=True)
    env = _child_env()
    failures, sections = [], []
    for name in selected:
        report_path = os.path.join(out, f"{name}.json")
        cmd = [sys.executable, "-m", f"axyvora.usecases.{name}", "--json", report_path,
               "--card", os.path.join(out, f"{name}.card.md"),
               "--workdir", os.path.join(out, name)] + (["--quick"] if args.quick else [])
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                  timeout=args.timeout, env=env)
            code, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as e:
            code, stdout, stderr = -1, e.stdout or "", f"timed out after {args.timeout}s"
        print(f"{'PASS' if code == 0 else 'FAIL'}  {name:<28} {time.time() - t0:7.1f}s", flush=True)
        if code != 0:
            failures.append(name)
            print(stdout[-3000:] if isinstance(stdout, str) else stdout)
            print(stderr[-3000:] if isinstance(stderr, str) else stderr)
        if os.path.isfile(report_path):
            with open(report_path, encoding="utf-8") as f:
                sections.append(_markdown(json.load(f)))
    with open(os.path.join(out, "REPORT.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# Use-case reports ({'quick' if args.quick else 'full'} runs)\n\n" + "\n\n".join(sections) + "\n")
    print(f"\n{len(selected) - len(failures)} passed, {len(failures)} failed; reports in {out}")
    return 1 if failures else 0


def _markdown(rep: dict) -> str:
    def cell(v: object) -> str:  # a table cell: ``|`` escaped so it stays in its column
        return (f"{v:.4g}" if isinstance(v, float) else str(v)).replace("|", "\\|")

    lines = [f"## {rep['title']}", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {cell(k)} | {cell(v)} |" for k, v in rep["metrics"].items()]
    lines += ["", "| Gate | Result | Detail |", "|---|---|---|"]
    lines += [f"| {cell(g['gate'])} | {'pass' if g['passed'] else '**FAIL**'} | {cell(g['detail'])} |"
              for g in rep["gates"]]
    lines += [""] + [f"* {n}" for n in rep.get("notes", [])]
    if rep.get("artifacts"):
        lines += ["", "| Artifact | SHA-256 |", "|---|---|"]
        lines += [f"| {cell(a['file'])} | `{a['sha256']}` |" for a in rep["artifacts"]]
    lines += ["", f"Model card: [{rep['name']}.card.md]({rep['name']}.card.md)"]
    return "\n".join(lines).rstrip()


if __name__ == "__main__":
    sys.exit(main())
