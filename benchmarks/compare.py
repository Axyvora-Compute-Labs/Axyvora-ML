"""Compare benchmark results, or time two versions of the code against each other.

Two saved runs (for CI: fail when something got slower than a threshold)::

    python benchmarks/compare.py base.json new.json --threshold 0.15 --fail-on-regression

This checkout against another git ref, *interleaved* (the reliable way on a busy laptop)::

    python benchmarks/compare.py --ab origin/main --only train,kernel --rounds 6

``--ab`` extracts ``src/`` of the ref into a temporary directory and alternates subprocess runs of
``run_benchmarks.py`` on the two trees (A B B A A B ...), so both see the same background load and
thermal state. It reports the median over rounds of each side, the speed-up, and the range of the
per-round paired ratios: a change is only called faster or slower when every round agrees and the
median moved by more than ``--threshold``. The workload definitions come from this checkout for
both sides, so they must use APIs that exist in both versions.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from harness import better_direction, dump_json, environment, fmt  # noqa: E402


def _metrics(entry: dict) -> dict:
    """Flatten one workload's result into ``{metric: value}`` (timed workloads -> ``median_ms``)."""
    if "error" in entry:
        return {}
    if "median_ms" in entry:
        out = {"median_ms": entry["median_ms"]}
        return out
    return {k: v for k, v in entry.get("metrics", {}).items() if better_direction(k) != 0}


def _noise(entry: dict) -> float:
    """Relative half-spread of a timed measurement (0 when unknown)."""
    if entry.get("median_ms"):
        return 0.5 * entry.get("iqr_ms", 0.0) / entry["median_ms"]
    return 0.0


def speedup(metric: str, base: float, new: float) -> float:
    """> 1 means the new value is better (faster, or higher throughput)."""
    if base is None or new is None or base != base or new != new or base <= 0 or new <= 0:
        return float("nan")
    return base / new if better_direction(metric) < 0 else new / base


def compare_reports(base: dict, new: dict, threshold: float) -> list:
    rows = []
    for name in sorted(set(base["results"]) & set(new["results"])):
        b, n = base["results"][name], new["results"][name]
        bm, nm = _metrics(b), _metrics(n)
        for metric in sorted(set(bm) & set(nm)):
            s = speedup(metric, bm[metric], nm[metric])
            noise = max(_noise(b), _noise(n))
            margin = max(threshold, 2 * noise)
            verdict = "faster" if s > 1 + margin else "slower" if s < 1 / (1 + margin) else "same"
            rows.append({"workload": name, "metric": metric, "base": bm[metric], "new": nm[metric], "speedup": s,
                         "verdict": verdict})
    return rows


# --------------------------------------------------------------------------- #
# interleaved A/B
# --------------------------------------------------------------------------- #
def extract_ref(ref: str, dest: str) -> str:
    """``git archive REF src`` unpacked into ``dest``; returns the path of its ``src``."""
    data = subprocess.run(["git", "archive", "--format=tar", ref, "src"], cwd=ROOT, capture_output=True, check=True)
    with tarfile.open(fileobj=io.BytesIO(data.stdout)) as tar:
        try:
            tar.extractall(dest, filter="data")
        except TypeError:  # Python < 3.12 without the extraction filter argument
            tar.extractall(dest)  # noqa: S202 - our own repository's archive
    return os.path.join(dest, "src")


def _run_side(src: str, only: str, quick: bool, min_time: float, out: str) -> dict:
    cmd = [sys.executable, os.path.join(HERE, "run_benchmarks.py"), "--src", src, "--only", only, "--json", out,
           "--quiet", "--min-time", str(min_time)]
    if quick:
        cmd.append("--quick")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if not os.path.exists(out):
        raise RuntimeError(f"benchmark run failed for {src}:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}")
    with open(out, encoding="utf-8") as f:
        return json.load(f)


def ab(ref: str, only: str, rounds: int, quick: bool, min_time: float, threshold: float) -> dict:
    tmp = tempfile.mkdtemp(prefix="axyvora-ab-")
    base_src = extract_ref(ref, os.path.join(tmp, "base"))
    # snapshot the working tree too, so edits made while a long comparison runs cannot leak into later rounds
    new_src = os.path.join(tmp, "new", "src")
    shutil.copytree(os.path.join(ROOT, "src"), new_src, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    runs: dict = {"base": [], "new": []}
    for r in range(rounds):
        order = ("base", "new") if r % 2 == 0 else ("new", "base")
        for side in order:
            src = base_src if side == "base" else new_src
            rep = _run_side(src, only, quick, min_time, os.path.join(tmp, f"{side}-{r}.json"))
            runs[side].append(rep)
            print(f"  round {r + 1}/{rounds} {side:<4} done", flush=True)
    rows = []
    names = sorted(set().union(*[set(rep["results"]) for rep in runs["base"] + runs["new"]]))
    for name in names:
        per_metric: dict = {}
        for side in ("base", "new"):
            for rep in runs[side]:
                for metric, v in _metrics(rep["results"].get(name, {})).items():
                    per_metric.setdefault(metric, {"base": [], "new": []})[side].append(v)
        for metric, vals in sorted(per_metric.items()):
            if not vals["base"] or not vals["new"]:
                missing = "base" if not vals["base"] else "new"
                rows.append({"workload": name, "metric": metric, "verdict": f"fails on {missing}"})
                continue
            b, n = statistics.median(vals["base"]), statistics.median(vals["new"])
            paired = [speedup(metric, x, y) for x, y in zip(vals["base"], vals["new"])]
            s = speedup(metric, b, n)
            lo, hi = min(paired), max(paired)
            if s > 1 + threshold and lo > 1:
                verdict = "faster"
            elif s < 1 / (1 + threshold) and hi < 1:
                verdict = "slower"
            else:
                verdict = "same (within noise)"
            rows.append({"workload": name, "metric": metric, "base": b, "new": n, "speedup": s, "paired_min": lo,
                         "paired_max": hi, "rounds": len(paired), "verdict": verdict})
    return {"ref": ref, "rounds": rounds, "quick": quick, "env": environment(repo=ROOT), "rows": rows}


def rows_markdown(rows: list, base_label: str = "base", new_label: str = "new") -> str:
    lines = [f"| Workload | Metric | {base_label} | {new_label} | Speed-up | Per-round range | Verdict |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        rng = f"{r['paired_min']:.2f}–{r['paired_max']:.2f}×" if "paired_min" in r else ""
        sp = f"{r['speedup']:.2f}×" if r.get("speedup") == r.get("speedup") and "speedup" in r else "—"
        lines.append(f"| {r['workload']} | {r['metric']} | {fmt(r.get('base'))} | {fmt(r.get('new'))} | {sp} | "
                     f"{rng} | {r['verdict']} |")
    return "\n".join(lines)


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="BASE.json NEW.json (from run_benchmarks.py --json)")
    parser.add_argument("--ab", metavar="REF", help="time this checkout against git REF, interleaved")
    parser.add_argument("--only", default="core", help="workloads for --ab (groups, names, globs; default: the "
                                                       "'core' tag)")
    parser.add_argument("--rounds", type=int, default=4, help="--ab rounds per side (default 4)")
    parser.add_argument("--quick", action="store_true", help="--ab: smaller sizes")
    parser.add_argument("--min-time", type=float, default=0.5, help="--ab: seconds per workload per round")
    parser.add_argument("--threshold", type=float, default=0.10, help="relative change treated as real (0.10)")
    parser.add_argument("--fail-on-regression", action="store_true", help="exit 1 if anything got slower")
    parser.add_argument("--json", help="write the comparison to this JSON file")
    parser.add_argument("--markdown", help="write the comparison table to this Markdown file")
    args = parser.parse_args(argv)

    if args.ab:
        only = args.only
        if only == "core":  # the tag, expanded to names so both trees run exactly the same list
            from workloads import WORKLOADS  # noqa: F401 - imports axyvora from this checkout

            only = ",".join(n for n, w in WORKLOADS.items() if "core" in w.tags and w.available()[0])
        result = ab(args.ab, only, args.rounds, args.quick, args.min_time, args.threshold)
        rows = result["rows"]
        labels = (args.ab, "working tree")
        for w in result["env"]["warnings"]:
            print(f"note: {w}")
    elif len(args.files) == 2:
        with open(args.files[0], encoding="utf-8") as f:
            base = json.load(f)
        with open(args.files[1], encoding="utf-8") as f:
            new = json.load(f)
        rows = compare_reports(base, new, args.threshold)
        result = {"base": args.files[0], "new": args.files[1], "rows": rows}
        labels = (os.path.basename(args.files[0]), os.path.basename(args.files[1]))
    else:
        parser.error("give two JSON files, or --ab REF")
        return 2
    table = rows_markdown(rows, *labels)
    print(table)
    if args.json:
        dump_json(result, args.json)
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as f:
            f.write(table + "\n")
    slower = [r for r in rows if r["verdict"] == "slower"]
    if slower:
        print(f"\n{len(slower)} metric(s) slower than {labels[0]}: "
              + ", ".join(f"{r['workload']}:{r['metric']}" for r in slower))
    return 1 if slower and args.fail_on_regression else 0


if __name__ == "__main__":
    sys.exit(main())
