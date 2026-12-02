"""Command line interface: ``axyvora {info,serve,inspect,predict,benchmark}``."""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import signal
import sys
import threading
import time
from typing import Optional, Sequence

import numpy as np


def _cmd_info(args: argparse.Namespace) -> int:
    import axyvora as ax

    from .backend import is_cuda_available
    from .ops.elementwise import _scipy_erf

    info = {
        "axyvora": ax.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "scipy_erf": _scipy_erf is not None,
        "cuda_backend": is_cuda_available(),
        "default_dtype": str(ax.get_default_dtype()),
    }
    print(json.dumps(info, indent=2))
    return 0


def _parse_models(specs: Sequence[str]) -> dict:
    models = {}
    for spec in specs:
        if "=" in spec:
            name, path = spec.split("=", 1)
        else:
            path = spec
            name = os.path.splitext(os.path.basename(spec))[0]
        models[name] = path
    return models


def _cmd_serve(args: argparse.Namespace) -> int:
    from .serving import ModelServer

    logging.basicConfig(level=getattr(logging, args.log_level.upper()),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    server = ModelServer(_parse_models(args.models), host=args.host, port=args.port,
                         max_batch_size=args.max_batch_size, batch_timeout_ms=args.batch_timeout_ms,
                         max_body_bytes=args.max_body_mb * 1024 * 1024)

    def stop(signum: int, frame: object) -> None:
        logging.getLogger("axyvora.serving").info("received signal %s, shutting down", signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    print(f"Axyvora model server listening on {server.url} (models: {', '.join(server.models)})", flush=True)
    server.serve_forever()
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    from .deploy import InferenceSession

    sess = InferenceSession(args.model, precompute=False)
    print(f"file:      {args.model} ({os.path.getsize(args.model) / 1e6:.2f} MB)")
    print(f"producer:  {sess.manifest.get('producer')}  created: {sess.manifest.get('created')}")
    print("inputs:")
    for s in sess.inputs:
        print(f"  {s}")
    print("outputs:")
    for s in sess.outputs:
        print(f"  {s}")
    if sess.metadata:
        print("metadata:  " + json.dumps(sess.metadata)[:500])
    counts = sess.graph.op_counts()
    print(f"nodes:     {len(sess.graph.nodes)}")
    for op, n in counts.items():
        print(f"  {op:<24}{n}")
    if args.graph:
        print(sess.graph.pretty())
    return 0


def _load_input(path: str) -> np.ndarray:
    if path.endswith(".npy"):
        return np.load(path, allow_pickle=False)
    with open(path, encoding="utf-8") if path != "-" else sys.stdin as f:
        data = json.load(f)
    if isinstance(data, dict) and "inputs" in data:
        data = data["inputs"]
    return np.asarray(data)


def _cmd_predict(args: argparse.Namespace) -> int:
    from .deploy import InferenceSession

    sess = InferenceSession(args.model)
    x = _load_input(args.input)
    outs = sess.run_flat([x])
    result = {name: o for name, o in zip(sess.output_names, outs)}
    if args.output:
        if args.output.endswith(".npy") and len(result) == 1:
            np.save(args.output, next(iter(result.values())))
        else:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump({k: v.tolist() for k, v in result.items()}, f)
    else:
        print(json.dumps({k: v.tolist() for k, v in result.items()}))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from .deploy import InferenceSession

    sess = InferenceSession(args.model)
    dims = {"batch": args.batch_size}
    for d in args.dim or []:
        k, v = d.split("=")
        dims[k] = int(v)
    rng = np.random.default_rng(0)
    feeds = []
    for s in sess.inputs:
        shape = [dims.get(d, 1) if isinstance(d, str) else d for d in s.shape]
        if s.dtype.kind in "iu":
            feeds.append(rng.integers(0, args.int_high, size=shape).astype(s.dtype))
        else:
            feeds.append(rng.standard_normal(shape).astype(s.dtype))
    for _ in range(args.warmup):
        sess.run_flat(feeds)
    times = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        sess.run_flat(feeds)
        times.append(time.perf_counter() - t0)
    t = np.array(times) * 1000
    rows = feeds[0].shape[0] if feeds and feeds[0].ndim else 1
    print(json.dumps({
        "batch_size": rows, "iters": args.iters, "mean_ms": round(float(t.mean()), 3),
        "p50_ms": round(float(np.percentile(t, 50)), 3), "p95_ms": round(float(np.percentile(t, 95)), 3),
        "p99_ms": round(float(np.percentile(t, 99)), 3),
        "throughput_rows_per_s": round(rows / (t.mean() / 1000), 1),
    }, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="axyvora", description="Axyvora ML command line tools")
    p.add_argument("--version", action="store_true", help="print the version and exit")
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("info", help="print environment information")

    s = sub.add_parser("serve", help="serve exported .axm models over HTTP")
    s.add_argument("models", nargs="+", help="model files, optionally as name=path.axm")
    s.add_argument("--host", default="127.0.0.1", help="bind address (use 0.0.0.0 in containers)")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--max-batch-size", type=int, default=32)
    s.add_argument("--batch-timeout-ms", type=float, default=2.0)
    s.add_argument("--max-body-mb", type=int, default=16)
    s.add_argument("--log-level", default="info")

    i = sub.add_parser("inspect", help="describe an exported model")
    i.add_argument("model")
    i.add_argument("--graph", action="store_true", help="print the full graph")

    r = sub.add_parser("predict", help="run a model on a .npy / JSON input")
    r.add_argument("model")
    r.add_argument("--input", required=True, help=".npy or .json file ('-' for stdin)")
    r.add_argument("--output", help="write outputs to .npy / .json instead of stdout")

    b = sub.add_parser("benchmark", help="measure inference latency")
    b.add_argument("model")
    b.add_argument("--batch-size", type=int, default=1)
    b.add_argument("--dim", action="append", help="size for other dynamic dims, e.g. --dim seq=128")
    b.add_argument("--iters", type=int, default=100)
    b.add_argument("--warmup", type=int, default=10)
    b.add_argument("--int-high", type=int, default=2, help="exclusive upper bound for random integer inputs")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        from ._version import __version__

        print(__version__)
        return 0
    handlers = {"info": _cmd_info, "serve": _cmd_serve, "inspect": _cmd_inspect, "predict": _cmd_predict,
                "benchmark": _cmd_benchmark}
    if args.cmd not in handlers:
        parser.print_help()
        return 1
    return handlers[args.cmd](args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
