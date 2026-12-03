"""Command line interface: ``axyvora {info,init,serve,inspect,view,predict,benchmark,convert}``.

Every command that reads a model accepts ``.axm`` and ``.onnx`` files. Installed packages can add
commands through the ``axyvora.cli`` entry-point group (see :mod:`axyvora.plugins`).
"""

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
        "flavor": ax.FLAVOR,
    }
    if getattr(args, "facets", False):
        print(_facets_report(info))
        return 0
    print(json.dumps(info, indent=2))
    return 0


def _facets_report(info: dict) -> str:
    """The capability map: every facet by area, whether it is installed, and its optional extras."""
    import importlib.util

    import axyvora as ax

    from . import _facets, plugins

    found: dict = {}

    def have(module: str) -> bool:
        if module not in found:
            try:
                found[module] = importlib.util.find_spec(module) is not None
            except (ImportError, ValueError):
                found[module] = False
        return found[module]

    lines = [f"Axyvora ML {info['axyvora']} ({info['flavor']} package) on Python {info['python']}, "
             f"NumPy {info['numpy']}", ""]
    for title, facets in _facets.by_area().items():
        lines.append(title)
        for f in facets:
            available = not (ax.FLAVOR == "runtime" and f.name in ax.RUNTIME_EXCLUDED)
            extras = ", ".join(f"{mod} {'yes' if have(mod) else 'no'} ({why})" for mod, why in f.optional)
            mark = "  " if available else "- "
            lines.append(f"  {mark}{f.name:14s} {f.summary}" + (f"\n{'':19s}optional: {extras}" if extras else ""))
        lines.append("")
    if ax.FLAVOR == "runtime":
        lines.append("'-': not in the runtime package (pip install axyvora-ml for training APIs)")
    found_plugins = [(g, p) for g, ps in plugins.discover().items() for p in ps]
    lines.append("Plugins: " + (", ".join(f"{p['name']} ({g}, {p['package'] or p['value']})"
                                          for g, p in found_plugins) if found_plugins else "none installed"))
    return "\n".join(lines)


def _cmd_init(args: argparse.Namespace) -> int:
    from . import scaffold

    if args.list or not args.path:
        width = max(map(len, scaffold.TEMPLATES))
        print("Templates (axyvora init PATH --template NAME):")
        for name, about in scaffold.templates().items():
            default = " (default)" if name == scaffold.DEFAULT_TEMPLATE else ""
            print(f"  {name:{width}s}  {about}{default}")
        return 0 if args.list else 2
    try:
        written = scaffold.create(args.template, args.path, name=args.name, force=args.force)
    except scaffold.ScaffoldError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    names = scaffold.project_names(args.name or os.path.basename(os.path.abspath(args.path).rstrip(os.sep)))
    print(f"Created {names['project']} ({args.template} template) in {args.path}: {len(written)} files")
    print(f"\n  cd {args.path}\n  python -m venv .venv && source .venv/bin/activate\n"
          f"  pip install -e \".[dev]\"\n  pytest -q\n\nThen read README.md.")
    return 0


def _parse_models(specs: Sequence[str]) -> dict:
    """``path``, ``name=path`` or ``name:version=path`` -> ``{name: {version: path}}``."""
    models: dict = {}
    for spec in specs:
        if "=" in spec:
            name, path = spec.split("=", 1)
        else:
            path = spec
            name = os.path.splitext(os.path.basename(spec))[0]
        version = "1"
        if ":" in name:
            name, version = name.split(":", 1)
        models.setdefault(name, {})[version] = path
    return models


def _load_keys(env_var: str, file_arg: Optional[str]) -> list:
    """API keys from an environment variable (comma-separated) or a file (one per line)."""
    keys = [k.strip() for k in os.environ.get(env_var, "").split(",") if k.strip()]
    if file_arg:
        with open(file_arg, encoding="utf-8") as f:
            keys += [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    return keys


def _cmd_serve(args: argparse.Namespace) -> int:
    from .serving import ModelServer

    logging.basicConfig(level=getattr(logging, args.log_level.upper()),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from .serving import APIKeyAuth

    keys = {k: ["predict"] for k in _load_keys("AXYVORA_API_KEYS", args.api_keys_file)}
    keys.update({k: ["predict", "admin"] for k in _load_keys("AXYVORA_ADMIN_KEYS", args.admin_keys_file)})
    auth = APIKeyAuth(keys) if keys else None
    if auth is None and args.host not in ("127.0.0.1", "localhost", "::1"):
        logging.getLogger("axyvora.serving").warning(
            "serving on %s without authentication; set AXYVORA_API_KEYS / AXYVORA_ADMIN_KEYS", args.host)
    if not args.models and not args.repository:
        print("error: give model files and/or --repository", file=sys.stderr)
        return 2
    server = ModelServer(_parse_models(args.models), host=args.host, port=args.port,
                         max_batch_size=args.max_batch_size, batch_timeout_ms=args.batch_timeout_ms,
                         max_body_bytes=args.max_body_mb * 1024 * 1024, repository=args.repository,
                         poll_interval=args.poll_interval if args.repository else None, auth=auth,
                         grpc_port=args.grpc_port, access_log=not args.no_access_log)

    def stop(signum: int, frame: object) -> None:
        logging.getLogger("axyvora.serving").info("received signal %s, shutting down", signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    grpc_note = f", gRPC on {server.grpc.address}" if server.grpc is not None else ""
    print(f"Axyvora model server listening on {server.url}{grpc_note} (models: {', '.join(server.models)})",
          flush=True)
    server.serve_forever()
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    from .deploy import load_model

    sess = load_model(args.model, precompute=False)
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


def _cmd_view(args: argparse.Namespace) -> int:
    from .viewer import load_graph, save_html, serve

    dims = {k: int(v) for k, v in (d.split("=") for d in args.dim or [])}
    try:
        graph = load_graph(args.model, optimize=args.optimize, profile=args.profile or 0, dims=dims or None)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.output:
        save_html(graph, args.output)
        print(f"wrote {args.output} ({os.path.getsize(args.output) / 1e6:.2f} MB): open it in a browser")
        return 0
    try:
        srv = serve(graph, host=args.host, port=args.port, browse=not args.no_browser, block=False)
    except OSError as e:
        print(f"error: cannot listen on {args.host}:{args.port} ({e}); try --port", file=sys.stderr)
        return 2
    print(f"Axyvora model viewer: {srv.url}  (Ctrl+C to stop)", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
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
    from .deploy import load_model

    sess = load_model(args.model)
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
    from .deploy import load_model

    sess = load_model(args.model)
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


def _cmd_convert(args: argparse.Namespace) -> int:
    from .deploy import ExportedProgram

    src, dst = args.source, args.dest
    s_ext, d_ext = os.path.splitext(src)[1].lower(), os.path.splitext(dst)[1].lower()
    if (s_ext, d_ext) == (".axm", ".onnx"):
        from .onnx import export as onnx_export

        onnx_export(ExportedProgram.load(src), path=dst)
    elif (s_ext, d_ext) == (".onnx", ".axm"):
        from .onnx import load_program

        dims = {k: int(v) for k, v in (d.split("=") for d in args.dim or [])}
        load_program(src, dim_sizes=dims).save(dst)
    else:
        print(f"error: can convert .axm -> .onnx or .onnx -> .axm, not {s_ext} -> {d_ext}", file=sys.stderr)
        return 2
    print(f"wrote {dst} ({os.path.getsize(dst) / 1e6:.2f} MB)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="axyvora", description="Axyvora ML command line tools")
    p.add_argument("--version", action="store_true", help="print the version and exit")
    sub = p.add_subparsers(dest="cmd")

    info = sub.add_parser("info", help="print environment information")
    info.add_argument("--facets", action="store_true",
                      help="list every subpackage by area, its optional dependencies, and installed plugins")

    from . import FLAVOR

    if FLAVOR != "runtime":  # templates are training projects: not part of the runtime package
        from .scaffold import DEFAULT_TEMPLATE, TEMPLATES

        init = sub.add_parser("init", help="create a new project from a template (--list shows them)",
                              description="Create a project with tests, CI and a README from a template.")
        init.add_argument("path", nargs="?", help="directory to create (must be new or empty)")
        init.add_argument("--template", "-t", default=DEFAULT_TEMPLATE, choices=sorted(TEMPLATES),
                          help=f"project template (default: {DEFAULT_TEMPLATE})")
        init.add_argument("--name", help="project name (default: the directory name)")
        init.add_argument("--force", action="store_true", help="write into a non-empty directory")
        init.add_argument("--list", action="store_true", help="list the templates and exit")

    s = sub.add_parser("serve", help="serve .axm / .onnx models over HTTP (and gRPC)",
                       description="API keys are read from $AXYVORA_API_KEYS / $AXYVORA_ADMIN_KEYS "
                                   "(comma-separated) or from key files, never from the command line.")
    s.add_argument("models", nargs="*", help="model files: path, name=path or name:version=path (.axm/.onnx)")
    s.add_argument("--repository", help="model directory <name>/<version>/model.{axm,onnx} to serve")
    s.add_argument("--poll-interval", type=float, default=10.0,
                   help="seconds between repository scans for hot reload (0 disables)")
    s.add_argument("--grpc-port", type=int, help="also serve the KServe v2 gRPC protocol (needs grpcio)")
    s.add_argument("--api-keys-file", help="file with predict-role API keys, one per line")
    s.add_argument("--admin-keys-file", help="file with admin-role API keys, one per line")
    s.add_argument("--no-access-log", action="store_true", help="disable JSON access logs")
    s.add_argument("--host", default="127.0.0.1", help="bind address (use 0.0.0.0 in containers)")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--max-batch-size", type=int, default=32)
    s.add_argument("--batch-timeout-ms", type=float, default=2.0)
    s.add_argument("--max-body-mb", type=int, default=16)
    s.add_argument("--log-level", default="info")

    i = sub.add_parser("inspect", help="describe an exported model")
    i.add_argument("model")
    i.add_argument("--graph", action="store_true", help="print the full graph")

    v = sub.add_parser("view", help="interactive graph viewer for .axm / .onnx models (in the browser)",
                       description="Serves the viewer on http://127.0.0.1:8090 and opens a browser; other models "
                                   "can then be opened from the page. -o writes a standalone HTML file instead.")
    v.add_argument("model", help=".axm or .onnx file")
    v.add_argument("-o", "--output", help="write a self-contained .html file instead of serving")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8090)
    v.add_argument("--no-browser", action="store_true", help="do not open a browser")
    v.add_argument("--optimize", action="store_true", help="show the graph after the compiler's fusion passes (.axm)")
    v.add_argument("--profile", type=int, nargs="?", const=20, metavar="RUNS",
                   help="time every node (mean of RUNS runs, default 20) and overlay the timings (.axm)")
    v.add_argument("--dim", action="append",
                   help="size of a dynamic dimension for shapes/profiling, e.g. --dim batch=8")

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

    c = sub.add_parser("convert", help="convert between .axm and .onnx")
    c.add_argument("source", help="input model (.axm or .onnx)")
    c.add_argument("dest", help="output model (.onnx or .axm)")
    c.add_argument("--dim", action="append", help="tracing size for a dynamic ONNX dimension, e.g. --dim seq=16")
    p.set_defaults(_plugin_handlers=_add_plugin_commands(sub))
    return p


_BUILTIN = {"info": _cmd_info, "init": _cmd_init, "serve": _cmd_serve, "inspect": _cmd_inspect, "view": _cmd_view,
            "predict": _cmd_predict, "benchmark": _cmd_benchmark, "convert": _cmd_convert}


def _add_plugin_commands(sub: argparse._SubParsersAction) -> dict:
    """Add the subcommands of ``axyvora.cli`` entry-point plugins; returns ``{name: handler}``.

    A plugin that fails to load or configure is reported on stderr and left out: it never breaks
    the built-in commands."""
    from . import plugins

    handlers = {}
    for name, configure in plugins.cli_commands().items():
        if name in _BUILTIN:
            print(f"warning: plugin command {name!r} ignored: it would replace a built-in command", file=sys.stderr)
            continue
        parser = sub.add_parser(name, help=plugins._help_line(configure) or f"(plugin) {name}")
        try:
            handler = configure(parser)
        except Exception as e:  # noqa: BLE001 - a broken plugin must not break the CLI
            print(f"warning: plugin command {name!r} could not be configured: {e}", file=sys.stderr)
            continue
        if callable(handler):
            handlers[name] = handler
        else:
            print(f"warning: plugin command {name!r}: configure() must return a handler", file=sys.stderr)
    return handlers


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        from ._version import __version__

        print(__version__)
        return 0
    handler = _BUILTIN.get(args.cmd) or args._plugin_handlers.get(args.cmd)
    if handler is None:
        parser.print_help()
        return 1
    result = handler(args)
    return int(result or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
