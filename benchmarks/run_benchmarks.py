"""Benchmarks for Axyvora ML (and PyTorch / ONNX Runtime reference points when installed).

    python benchmarks/run_benchmarks.py                      # everything (several minutes)
    python benchmarks/run_benchmarks.py --quick              # smaller sizes: a smoke test of every workload
    python benchmarks/run_benchmarks.py --only train,kernel  # groups, names or glob patterns
    python benchmarks/run_benchmarks.py --list
    python benchmarks/run_benchmarks.py --json out.json --markdown out.md

Timed workloads report the median of many calls and the interquartile spread; scenario workloads
(serving, decoding, data loading) report their own metrics. Numbers depend on the CPU, the BLAS
NumPy links against and on what else the machine is doing: the report records the load average
(and macOS Low Power Mode) and warns when they make absolute numbers unreliable. To compare two
versions of the code on a busy machine, use ``compare.py --ab`` (interleaved runs).

A workload that raises is reported as failed and the exit code is 1, so CI notices broken
benchmarks. ``--src DIR`` times the ``axyvora`` package found in ``DIR`` instead of this checkout.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _select(names: list, only: str, exclude: str, tags: str) -> list:
    def match(name: str, patterns: str) -> bool:
        for p in (s.strip() for s in patterns.split(",") if s.strip()):
            if name == p or name.split("/")[0] == p or fnmatch.fnmatch(name, p) or fnmatch.fnmatch(name, f"*{p}*"):
                return True
        return False

    out = [n for n in names if not only or match(n, only)]
    if exclude:
        out = [n for n in out if not match(n, exclude)]
    if tags:
        from workloads import WORKLOADS

        wanted = {t.strip() for t in tags.split(",")}
        out = [n for n in out if wanted & set(WORKLOADS[n].tags)]
    return out


def run(names: list, quick: bool, min_time: float, verbose: bool = True) -> dict:
    from harness import measure
    from workloads import WORKLOADS

    results: dict = {}
    for name in names:
        w = WORKLOADS[name]
        ok, why = w.available()
        if not ok:
            if verbose:
                print(f"  skip  {name:<40} ({why})", flush=True)
            continue
        entry = {"group": w.group, "description": w.description, "kind": w.kind}
        t0 = time.perf_counter()
        try:
            if w.kind == "timed":
                step = w.fn(quick)
                st = measure(step, warmup=2 if quick else 3, min_time=min_time, min_iters=3 if quick else 5)
                entry.update(st.to_dict())
                if w.items:
                    entry["items_per_s"] = w.items * 1e3 / st.median_ms
                    entry["item"] = w.item
                shown = f"{st.median_ms:9.3f} ms  ±{100 * st.rel_spread / 2:3.0f}%  (n={st.n})"
            else:
                metrics = w.fn(quick)
                entry["metrics"] = {k: float(v) for k, v in metrics.items()}
                shown = "  ".join(f"{k}={v:.4g}" for k, v in metrics.items())
        except Exception as e:  # noqa: BLE001 - keep going; report the failure and exit non-zero
            entry["error"] = f"{type(e).__name__}: {e}"
            entry["traceback"] = traceback.format_exc(limit=8)
            shown = f"FAILED  {entry['error']}"
        entry["wall_s"] = round(time.perf_counter() - t0, 3)
        results[name] = entry
        if verbose:
            print(f"  {name:<40} {shown}", flush=True)
    return results


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="smaller sizes and shorter timing (CI smoke test)")
    parser.add_argument("--only", default="", help="comma-separated groups, names or glob patterns")
    parser.add_argument("--exclude", default="", help="comma-separated groups, names or glob patterns to skip")
    parser.add_argument("--tags", default="", help="only workloads with one of these tags (e.g. core)")
    parser.add_argument("--min-time", type=float, default=None,
                        help="seconds to time each workload (default 1, 0.2 with --quick)")
    parser.add_argument("--json", help="write the results to this JSON file")
    parser.add_argument("--markdown", help="write a Markdown report to this file")
    parser.add_argument("--list", action="store_true", help="list the workloads and exit")
    parser.add_argument("--src", default=os.path.join(ROOT, "src"),
                        help="directory containing the axyvora package to benchmark (default: this checkout)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    sys.path.insert(0, os.path.abspath(args.src))
    sys.path.insert(0, HERE)
    import harness
    from workloads import WORKLOADS

    import axyvora

    names = _select(list(WORKLOADS), args.only, args.exclude, args.tags)
    if args.list:
        for n in names:
            w = WORKLOADS[n]
            ok, why = w.available()
            print(f"{n:<42} {w.description}" + ("" if ok else f"   [{why}]"))
        return 0
    if not names:
        print("no workload matches", file=sys.stderr)
        return 2
    env = harness.environment(repo=ROOT)
    env["axyvora"] = axyvora.__version__
    env["axyvora_path"] = os.path.dirname(axyvora.__file__)
    env["quick"] = args.quick
    if not args.quiet:
        print(f"axyvora {axyvora.__version__} from {env['axyvora_path']}; Python {env['python']}, NumPy {env['numpy']}"
              f"{' (' + env['blas'] + ')' if env.get('blas') else ''}, {env['cpu_count']} CPUs")
        for w in env["warnings"]:
            print(f"WARNING: {w}")
    min_time = args.min_time if args.min_time is not None else (0.2 if args.quick else 1.0)
    results = run(names, args.quick, min_time, verbose=not args.quiet)
    env_after = harness.environment()
    env["load_avg_1m_end"] = env_after.get("load_avg_1m")
    report = {"schema": 2, "env": env, "results": results}
    if args.json:
        harness.dump_json(report, args.json)
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as f:
            f.write(harness.results_markdown(report) + "\n")
    failed = [n for n, r in results.items() if "error" in r]
    if failed and not args.quiet:
        print(f"\n{len(failed)} workload(s) failed: {', '.join(failed)}")
        for n in failed:
            print(f"\n--- {n}\n{results[n]['traceback']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
