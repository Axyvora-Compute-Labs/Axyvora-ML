"""Command line: ``python -m axyvora.accel {bench,explain,backends,models}`` (also ``axyvora accel ...``).

Examples::

    python -m axyvora.accel backends
    python -m axyvora.accel bench --model mlp,cnn --backends eager,compile,onnxruntime,torch-compile \\
        --batch 1,8,32,128 --out results/accel
    python -m axyvora.accel bench --model transformer --backends compile --modes compile=default,reduce-overhead
    python -m axyvora.accel bench --config bench.json --precision fp32,fp16
    python -m axyvora.accel explain --model mypkg.models:make_model
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Optional, Sequence

__all__ = ["main", "build_parser"]


def _csv(s: Optional[str]) -> Optional[list]:
    return [x.strip() for x in s.split(",") if x.strip()] if s else None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m axyvora.accel",
                                description="Compiler-accelerated execution: backends, graph breaks, benchmarks.")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bench", help="benchmark models x backends x modes x precisions x batch sizes",
                       description="Settings come from the defaults, then --config, then the flags.")
    b.add_argument("--model", "--models", dest="models", help="comma-separated: mlp, cnn, transformer, or "
                   "package.module:factory (default: mlp)")
    b.add_argument("--backends", help="comma-separated backend names (see `backends`); aliases: inductor, onnxrt, "
                   "ort, trt, xla, ts (default: eager,compile)")
    b.add_argument("--modes", action="append", metavar="BACKEND=MODE[,MODE]",
                   help="modes for one backend, e.g. compile=default,reduce-overhead (repeatable)")
    b.add_argument("--batch", help="comma-separated batch sizes (default: 1,8,32,128)")
    b.add_argument("--precision", help="comma-separated: fp32, fp16, bf16 (default: fp32)")
    b.add_argument("--rounds", type=int, help="timing rounds per cell (default 5)")
    b.add_argument("--min-time", type=float, help="seconds of timed calls per cell (default 0.5)")
    b.add_argument("--warmup", type=int, help="warm-up calls before timing (default 3)")
    b.add_argument("--max-iters", type=int, help="cap on timed calls per cell (default 10000)")
    b.add_argument("--seed", type=int, help="seed for weights and inputs (default 0)")
    b.add_argument("--device", help="cpu (default) or cuda")
    b.add_argument("--static", action="store_true", help="one graph per input shape instead of a dynamic batch")
    b.add_argument("--memory-limit", help="run NumPy-backed backends under this limit, e.g. 256MB (micro-batching)")
    b.add_argument("--no-memory", action="store_true", help="skip the peak-memory measurement")
    b.add_argument("--no-explain", action="store_true", help="skip graph-break analysis")
    b.add_argument("--threads", type=int, help="BLAS / torch threads")
    b.add_argument("--out", help="directory for results.json, results.csv, summary.md (and plots)")
    b.add_argument("--plot", action="store_true", help="also write latency plots (needs matplotlib)")
    b.add_argument("--config", help="JSON file with BenchConfig fields")
    b.add_argument("--quick", action="store_true", help="smoke run: 2 rounds, 0.1 s per cell, batches 1,8")
    b.add_argument("--quiet", action="store_true", help="no progress output")

    e = sub.add_parser("explain", help="report graph breaks of a model, with suggested fixes")
    e.add_argument("--model", required=True, help="mlp, cnn, transformer or package.module:factory")
    e.add_argument("--framework", choices=["axyvora", "torch"], default="axyvora",
                   help="explain the Axyvora model or its PyTorch twin")
    e.add_argument("--batch", type=int, default=2)
    e.add_argument("--json", action="store_true", help="print the report as JSON")

    k = sub.add_parser("backends", help="list backends and whether they can run here")
    k.add_argument("--device", default="cpu")
    k.add_argument("--json", action="store_true")

    sub.add_parser("models", help="list the built-in benchmark models")
    return p


def _bench(args: argparse.Namespace) -> int:
    from .bench import BenchConfig, config_from_file, run_benchmark

    settings: dict = {}
    if args.quick:
        settings.update(rounds=2, min_time=0.1, warmup=1, batch_sizes=[1, 8])
    if args.config:
        settings.update(config_from_file(args.config))
    flags = {"models": _csv(args.models), "backends": _csv(args.backends),
             "batch_sizes": [int(x) for x in _csv(args.batch)] if args.batch else None,
             "precisions": _csv(args.precision), "rounds": args.rounds, "min_time": args.min_time,
             "warmup": args.warmup, "max_iters": args.max_iters, "seed": args.seed, "device": args.device,
             "memory_limit": args.memory_limit, "threads": args.threads, "out_dir": args.out}
    settings.update({k: v for k, v in flags.items() if v is not None})
    if args.modes:
        modes = dict(settings.get("modes") or {})
        for item in args.modes:
            name, _, ms = item.partition("=")
            if not ms:
                raise SystemExit(f"--modes expects BACKEND=MODE[,MODE], got {item!r}")
            modes[name.strip()] = _csv(ms)
        settings["modes"] = modes
    if args.static:
        settings["dynamic"] = False
    if args.no_memory:
        settings["memory"] = False
    if args.no_explain:
        settings["explain"] = False
    if args.plot:
        settings["plot"] = True
    cfg = BenchConfig.from_dict(settings)
    say = (lambda msg: None) if args.quiet else (lambda msg: print(msg, file=sys.stderr, flush=True))
    report = run_benchmark(cfg, progress=say)
    if not args.quiet:
        print(report.to_markdown())
    if cfg.out_dir:
        print(f"results written to {cfg.out_dir}/ (results.json, results.csv, summary.md)", file=sys.stderr)
    return 1 if report.summary["errors"] else 0


def _explain(args: argparse.Namespace) -> int:
    from .explain import explain
    from .models import get_model

    spec = get_model(args.model)
    model = spec.build()
    if args.framework == "torch":
        if spec.torch_twin is None:
            raise SystemExit(f"model {args.model!r} has no PyTorch twin")
        model = spec.torch_twin(model)
    report = explain(model, *spec.make_inputs(args.batch, 0))
    print(json.dumps(report.to_dict(), indent=2) if args.json else report.format())
    return 0


def _backends(args: argparse.Namespace) -> int:
    from .base import backends

    rows = backends(args.device)
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    width = max(len(r["name"]) for r in rows)
    for r in rows:
        state = "available" if r["available"] else f"unavailable: {r['reason']}"
        print(f"{r['name']:<{width}}  {r['framework']:<10}  modes={','.join(r['modes'])}  "
              f"precisions={','.join(r['precisions'])}  {state}")
    return 0


def _models(args: argparse.Namespace) -> int:
    from .models import ALIASES, MODELS

    for name, spec in MODELS.items():
        aliases = [a for a, t in ALIASES.items() if t == name]
        print(f"{name:<12} {spec.description}" + (f"  (aliases: {', '.join(aliases)})" if aliases else ""))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    return {"bench": _bench, "explain": _explain, "backends": _backends, "models": _models}[args.cmd](args)
