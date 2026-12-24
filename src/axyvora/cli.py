"""Command line interface: ``axyvora <command>`` (``axyvora -h`` lists them).

Every command that reads a model accepts ``.axm`` and ``.onnx`` files. Installed packages can add
commands through the ``axyvora.cli`` entry-point group (see :mod:`axyvora.plugins`).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import shlex
import signal
import sys
import threading
import time
import zipfile
from typing import Any, Optional, Sequence

import numpy as np


def _cmd_info(args: argparse.Namespace) -> int:
    import axyvora as ax

    from .backend import is_cuda_available
    from .ops.elementwise import _get_scipy_erf

    info = {
        "axyvora": ax.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "scipy_erf": _get_scipy_erf() is not None,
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
        lines.append("'-': not in the runtime package (the axyvora-ml wheel has the training APIs)")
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


def _parse_dims(specs: Optional[Sequence[str]]) -> dict:
    """``["seq=128", ...]`` -> ``{"seq": 128}``."""
    dims = {}
    for spec in specs or []:
        name, _, size = spec.partition("=")
        if not name or not size.isdecimal() or int(size) < 1:
            raise ValueError(f"--dim takes NAME=SIZE with a size of at least 1, got {spec!r}")
        dims[name] = int(size)
    return dims


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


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
        if version in models.setdefault(name, {}):
            raise ValueError(f"{models[name][version]} and {path} would both be model {name!r} version {version!r}; "
                             "name them: name=path or name:version=path")
        models[name][version] = path
    return models


def _load_keys(env_var: str, file_arg: Optional[str]) -> list:
    """API keys from an environment variable (comma-separated) or a file (one per line).

    A source that was given but holds no key is an error: going on would serve without authentication."""
    value = os.environ.get(env_var, "")
    keys = [k.strip() for k in value.split(",") if k.strip()]
    if value and not keys:
        raise ValueError(f"${env_var} is set but contains no API key")
    if file_arg:
        with open(file_arg, encoding="utf-8") as f:
            found = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
        if not found:
            raise ValueError(f"{file_arg} contains no API key")
        keys += found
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
                         grpc_port=args.grpc_port, access_log=not args.no_access_log, cors_origins=args.cors_origin,
                         max_queue=args.max_queue, max_connections=args.max_connections)

    signals: list = []

    def stop(signum: int, frame: object) -> None:
        if signals:  # asked twice: don't wait for requests in flight
            os._exit(128 + signum)
        signals.append(signum)
        logging.getLogger("axyvora.serving").info("received signal %s, shutting down", signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    grpc_note = f", gRPC on {server.grpc.address}" if server.grpc is not None else ""
    print(f"Axyvora model server listening on {server.url}{grpc_note} (models: {', '.join(server.models)})",
          flush=True)
    server.serve_forever()
    return 0


def _cmd_js_client(args: argparse.Namespace) -> int:
    from .serving import javascript_client

    module = args.module or ("cjs" if args.out and args.out.endswith(".cjs") else "esm")
    out = args.out or ("axyvora-client.cjs" if module == "cjs" else "axyvora-client.mjs")
    if out == "-":
        sys.stdout.write(javascript_client(module=module))
        return 0
    src = javascript_client(out, module=module)
    print(f"wrote {out} ({len(src.encode()):,} bytes, {'CommonJS' if module == 'cjs' else 'ES module'})")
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

    dims = _parse_dims(args.dim)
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


def _load_input(path: str) -> Any:
    """An array, or ``{input name: array}`` when the JSON holds an object."""
    if path.endswith(".npy"):
        return np.load(path, allow_pickle=False)
    with open(path, encoding="utf-8") if path != "-" else sys.stdin as f:
        data = json.load(f)
    if isinstance(data, dict) and "inputs" in data:
        data = data["inputs"]
    return {k: np.asarray(v) for k, v in data.items()} if isinstance(data, dict) else np.asarray(data)


def _cmd_predict(args: argparse.Namespace) -> int:
    from .deploy import load_model
    from .serialization import finite_json

    sess = load_model(args.model)
    x = _load_input(args.input)
    result = sess.run_dict(x) if isinstance(x, dict) else dict(zip(sess.output_names, sess.run_flat([x])))
    if args.output and args.output.endswith(".npy"):
        if len(result) != 1:
            raise ValueError(f"a .npy file holds one array but the model has the outputs {list(result)}; "
                             "write to a .json file")
        np.save(args.output, next(iter(result.values())))
        return 0
    text = json.dumps(finite_json({k: v.tolist() for k, v in result.items()}), allow_nan=False)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text)
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from .deploy import load_model

    sess = load_model(args.model)
    dims = {"batch": args.batch_size, **_parse_dims(args.dim)}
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

        dims = _parse_dims(args.dim)
        load_program(src, dim_sizes=dims).save(dst)
    else:
        print(f"error: can convert .axm -> .onnx or .onnx -> .axm, not {s_ext} -> {d_ext}", file=sys.stderr)
        return 2
    print(f"wrote {dst} ({os.path.getsize(dst) / 1e6:.2f} MB)")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    from . import audit
    from .serialization import finite_json

    try:
        rep = audit.stats(args.model)
        change = audit.diff(args.model, args.diff) if args.diff else None
    except (OSError, ValueError, TypeError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(rep.summary(top=args.top))
    if change is not None:
        print()
        print(change.summary(top=args.top))
    if args.json:
        doc = {"report": rep.to_dict(), **({"diff": change.to_dict()} if change is not None else {})}
        text = json.dumps(finite_json(doc), indent=1, allow_nan=False, default=lambda v: None)
        with open(args.json, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(f"wrote {args.json}")
    if args.html:
        audit.to_html(rep, args.html, diff=change)
        print(f"wrote {args.html}: open it in a browser")
    levels = {"critical": ("critical",), "warning": ("critical", "warning")}.get(args.fail_on, ())
    bad = [f for f in rep.findings if f.severity in levels]
    if bad:
        print(f"{len(bad)} findings at or above {args.fail_on!r}: failing (--fail-on)", file=sys.stderr)
        return 1
    return 0


def _cmd_decompile(args: argparse.Namespace) -> int:
    from . import audit

    try:
        d = audit.decompile(args.model, args.output, check=not args.no_check)
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    n = len(d.program.graph.nodes)
    print(f"wrote {d.path} ({n} operations) and {d.weights}")
    if not args.no_check:
        print("checked: it computes exactly what the exported model computes on example inputs")
    print(f"run it: python {d.path}   compile it again: axyvora compile {d.path} -o model.axm")
    return 0


def _cmd_compile(args: argparse.Namespace) -> int:
    from . import audit

    try:
        prog = audit.compile_model(args.source, args.output, onnx=args.onnx)
    except (OSError, ValueError, AttributeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"wrote {args.output} ({os.path.getsize(args.output) / 1e6:.2f} MB; inputs: "
          f"{', '.join(repr(s) for s in prog.inputs)})" + (f" and {args.onnx}" if args.onnx else ""))
    return 0


def _cmd_installers(args: argparse.Namespace) -> int:
    from . import supplychain

    try:
        paths = supplychain.installers(args.output, repo=args.repo, version=args.release)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for path in paths:
        print(f"wrote {path}")
    return 0


def _cmd_bundle(args: argparse.Namespace) -> int:
    from . import supplychain

    if args.action == "verify":
        problems = supplychain.verify_bundle(args.dir)
        for p in problems:
            print(f"  {p}")
        if problems:
            print(f"{args.dir}: {len(problems)} problems: do not install this bundle", file=sys.stderr)
            return 1
        n = len(supplychain.read_sha256sums(os.path.join(args.dir, "SHA256SUMS")))
        print(f"{args.dir}: ok ({n} files match SHA256SUMS; every wheel is pinned by its hash)")
        return 0
    try:
        bundle = supplychain.create_bundle(
            args.dir, python=args.python, target=args.platform, runtime=args.runtime, small=args.small,
            extras=args.extra or (), jupyter=args.jupyter, wheel=args.wheel, version=args.release,
            base_url=args.base_url, repo=args.repo, force=args.force)
    except (supplychain.BundleError, ValueError, OSError) as e:  # OSError: no permission, a full disk
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(bundle)
    folder = shlex.quote(args.dir)
    print(f"check it:   axyvora bundle verify {folder}")
    print(f"install it: bash {shlex.quote(os.path.join(args.dir, 'install.sh'))} --offline {folder}   "
          f'(Windows: install.ps1 -Offline "{args.dir}")')
    return 0


def _cmd_sbom(args: argparse.Namespace) -> int:
    from . import supplychain

    try:
        doc = supplychain.sbom(bundle=args.bundle)
    except supplychain.BundleError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    text = json.dumps(doc, indent=1)
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")
        print(f"wrote {args.output}: {len(doc['components'])} components (CycloneDX {doc['specVersion']})")
    else:
        print(text)
    return 0


def _cmd_suite(args: argparse.Namespace) -> int:
    from . import suite

    if args.action == "list" or args.action is None:
        for s in suite.suites():
            print(f"{s.name:<11} {s.title}: {s.audience}")
        print("\naxyvora suite show NAME | doctor [NAME] | env NAME [--format conda|requirements|pip]")
        return 0
    if args.action == "doctor":
        rows = suite.doctor(args.name)
        print(suite.report(args.name, rows))
        return 1 if any(r.status == "error" for r in rows) else 0
    if not args.name:
        print(f"error: axyvora suite {args.action} needs a suite name ({', '.join(suite.SUITES)})", file=sys.stderr)
        return 2
    try:
        s = suite.get(args.name)
    except KeyError as e:
        print(f"error: {e.args[0]}", file=sys.stderr)
        return 2
    if args.action == "show":
        from . import _facets

        print(f"{s.title} suite ({s.name}): for {s.audience}\n")
        for f in s.facets:
            print(f"  ax.{f:<14} {_facets.get(f).summary}")
        if s.templates:
            print(f"\nstart a project:  axyvora init my-project --template {s.templates[0]}"
                  + (f"   (also: {', '.join(s.templates[1:])})" if len(s.templates) > 1 else ""))
        print("install:          " + suite.environment(s.name, "pip").strip())
        for tool, why in s.tools:
            print(f"tool:             {tool}: {why}")
        print(f"guide:            docs/{s.guide}")
        return 0
    text = suite.environment(s.name, args.format, package=args.package, python=args.python)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {args.output}")
    else:
        print(text, end="")
    return 0


def _cmd_firmware(args: argparse.Namespace) -> int:
    from . import firmware

    try:
        if args.action == "targets":
            for t in firmware.targets():
                def kb(v):
                    return "-" if v is None else f"{v // 1024} KB"
                print(f"{t.name:<14} flash {kb(t.flash_bytes):>8}  ram {kb(t.ram_bytes):>7}  "
                      f"{'fpu   ' if t.fpu else 'no fpu'}  {t.description}")
            return 0
        if args.action == "build":
            fw = firmware.build(args.model, args.output, target=args.target, quantize=args.quantize, name=args.name,
                                strict=not args.no_strict)
            print(fw.summary())
            print(f"wrote {', '.join(fw.files)} to {fw.directory}")
            if args.verify:
                print(json.dumps(firmware.verify(fw)))
            return 0
        if args.action == "verify":
            print(json.dumps(firmware.verify(args.path)))
            return 0
        key = os.environ.get("AXYVORA_FIRMWARE_KEY")
        key_bytes = key.encode() if key else None
        if args.action == "bundle":
            print(firmware.bundle(args.path, args.output, key=key_bytes, version=args.release))
            print("signed with $AXYVORA_FIRMWARE_KEY" if key else "unsigned (set $AXYVORA_FIRMWARE_KEY to sign)")
            return 0
        if args.action == "check":
            m = firmware.verify_bundle(args.path, key=key_bytes)
            print(f"{m['name']} {m['version']} for {m['target']}: {len(m['files'])} files, hashes ok"
                  + (", signature ok" if key else " (signature not checked: $AXYVORA_FIRMWARE_KEY is not set)"))
            return 0
    except firmware.FirmwareError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 2


def _cmd_dashboard(args: argparse.Namespace) -> int:
    from .tracking import serve_dashboard

    srv = serve_dashboard(args.root, host=args.host, port=args.port, browse=not args.no_browser, block=False)
    root = os.path.abspath(args.root)
    print(f"Axyvora dashboard: {srv.url}  (runs in {root}; Ctrl+C stops it)", flush=True)
    if not os.path.isdir(root):
        print("  no runs there yet: the page fills in when a Tracker starts writing", flush=True)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"  warning: no authentication; anyone who can reach {args.host}:{args.port} can read these runs",
              file=sys.stderr, flush=True)
    try:
        srv.wait()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
    return 0


def _cmd_accel(args: argparse.Namespace) -> int:
    from .accel.cli import main as accel_main

    return accel_main(args.accel_args or ["-h"])


def _cmd_quantum(args: argparse.Namespace) -> int:
    from . import quantum

    try:
        with open(args.circuit, encoding="utf-8") as f:
            qc = quantum.qasm.loads(f.read())
        if args.action == "draw":
            text = qc.draw()
            try:
                text.encode(sys.stdout.encoding or "utf-8")
            except UnicodeEncodeError:
                from .quantum._draw import ASCII

                text = text.translate(ASCII)
            print(text)
            return 0
        if args.error:
            qc = quantum.NoiseModel(one_qubit=args.error / 10, two_qubit=args.error).apply(qc)
        counts = qc.counts(args.shots, args.seed)
    except (OSError, UnicodeDecodeError, ValueError, MemoryError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(counts))
    else:
        for bits, n in counts.items():
            print(f"{bits}  {n:6d}  {n / args.shots:.3f}")
    return 0


def _cmd_hft(args: argparse.Namespace) -> int:
    from . import hft

    if args.action == "latency":
        fp = hft.FastPredictor(args.model)
        rng = np.random.default_rng(0)
        xs = list(rng.standard_normal((64, fp.input_size)).astype(np.float32))
        out = np.zeros(fp.output_size, dtype=np.float32)
        stats = hft.measure_latency(lambda x: fp.predict_into(x, out), xs, n=args.iters, warmup=args.warmup)
        print(f"FastPredictor  {stats}")
        from .deploy import load_model

        sess = load_model(args.model)
        batch = [[x.reshape((1,) + fp.chain.input_shape)] for x in xs]
        stats = hft.measure_latency(sess.run_flat, batch, n=args.iters, warmup=args.warmup)
        print(f"InferenceSession {stats}")
        print("measured in this process on this machine; compile with `axyvora firmware build` for C latency")
        return 0
    md = hft.simulate(args.steps, seed=args.seed, signal=args.signal)
    x, names = hft.feature_matrix(md)
    m = hft.mid(md)
    fwd = hft.forward_return(m, args.horizon)
    valid = ~np.isnan(fwd)
    print(f"simulated {len(md)} snapshots (signal={args.signal}); {len(names)} causal features")
    for j, n in enumerate(names):
        c = np.corrcoef(x[valid, j], fwd[valid])[0, 1]
        print(f"  corr({n:<24}, {args.horizon}-step forward mid move) = {c:+.3f}")
    res = hft.backtest(x[:, 0], md, latency=1, threshold=args.threshold)
    print(f"imbalance, flat below |{args.threshold}|:  {res.summary()}")
    held = hft.backtest(x[:, 0], md, latency=1, threshold=args.threshold, exit_threshold=0.0)
    print(f"imbalance, held until it flips:   {held.summary()}")
    print("both pay the spread and a 1-step latency; fills assume no queue or impact (an upper bound)")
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

        st = sub.add_parser("suite", help="curated toolkits: research, production, enterprise, hft, edge, genai",
                            description="List the suites, show what one contains, check this machine is ready "
                                        "for it, or write an environment file for it.")
        st.add_argument("action", nargs="?", choices=["list", "show", "doctor", "env"], default="list")
        st.add_argument("name", nargs="?", help="suite name")
        st.add_argument("--format", default="conda", choices=["conda", "requirements", "pip"],
                        help="env: file format (default: conda environment.yml)")
        st.add_argument("--package", default=None,
                        help="env: where to install Axyvora from (default: this version's release wheel on GitHub; "
                             "'.' for a checkout)")
        st.add_argument("--python", default="3.12", help="env: Python version for conda (default: 3.12)")
        st.add_argument("-o", "--output", help="env: write to this file instead of stdout")

        fw = sub.add_parser("firmware", help="compile models to C99 firmware for microcontrollers",
                            description="Bundles are signed with HMAC-SHA256 when $AXYVORA_FIRMWARE_KEY is set "
                                        "(the key is never read from the command line).")
        fws = fw.add_subparsers(dest="action", required=True)
        fws.add_parser("targets", help="list the device targets and their budgets")
        fb = fws.add_parser("build", help="compile an .axm model (an MLP) to C")
        fb.add_argument("model", help=".axm file")
        fb.add_argument("-o", "--output", required=True, help="output directory")
        fb.add_argument("--target", default="cortex-m4f", help="device target (axyvora firmware targets)")
        fb.add_argument("--quantize", choices=["int8"], help="store weights as int8 (per-row scales)")
        fb.add_argument("--name", default="model", help="C symbol prefix (default: model)")
        fb.add_argument("--no-strict", action="store_true", help="write the files even if they exceed the budget")
        fb.add_argument("--verify", action="store_true", help="compile and run the host test afterwards")
        fv = fws.add_parser("verify", help="compile and run a build's host test with the local C compiler")
        fv.add_argument("path", help="build directory")
        fbn = fws.add_parser("bundle", help="pack a build into a .axfw file for OTA updates")
        fbn.add_argument("path", help="build directory")
        fbn.add_argument("-o", "--output", required=True, help=".axfw file to write")
        fbn.add_argument("--release", default="1.0.0", help="firmware version recorded in the bundle")
        fc = fws.add_parser("check", help="check a .axfw bundle's hashes (and signature)")
        fc.add_argument("path", help=".axfw file")

        db = sub.add_parser("dashboard", help="live training dashboard for tracked runs (in the browser)",
                            description="Serve a page with metric charts, weight/gradient histograms and machine "
                                        "load for the runs axyvora.tracking.Tracker writes under --root. It has no "
                                        "authentication: keep the default 127.0.0.1 unless the network is trusted.")
        db.add_argument("--root", default="experiments", help="tracking directory (default: experiments)")
        db.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
        db.add_argument("--port", type=int, default=6006, help="port (default: 6006; 0 picks a free one)")
        db.add_argument("--no-browser", action="store_true", help="do not open a browser tab")

        au = sub.add_parser("audit", help="parameter statistics, findings and diffs of a model (text, JSON, HTML)",
                            description="Statistics of every parameter tensor (exact moments, histograms, int8 "
                                        "error), findings (NaN/Inf, dead units, extreme values, tied weights), "
                                        "and with --diff what changed between two versions.")
        au.add_argument("model", help=".axm, .onnx, .safetensors or .npz")
        au.add_argument("--diff", metavar="OTHER", help="compare with another version of the model")
        au.add_argument("--html", help="write an interactive report to this file")
        au.add_argument("--json", help="write everything as JSON to this file")
        au.add_argument("--top", type=int, default=20, help="tensors and findings to list (default: 20)")
        au.add_argument("--fail-on", choices=["critical", "warning"],
                        help="exit with status 1 when a finding is this severe (for CI and release gates)")
        dc = sub.add_parser("decompile", help="turn an .axm or .onnx model into readable, trainable Python",
                            description="Writes DIR/model.py (an nn.Module: one line per operation of the exported "
                                        "graph, with its shape) and DIR/weights.safetensors, and checks that it "
                                        "computes exactly what the exported model computes.")
        dc.add_argument("model", help=".axm or .onnx file")
        dc.add_argument("-o", "--output", required=True, help="folder for model.py and weights.safetensors")
        dc.add_argument("--no-check", action="store_true", help="do not run the generated model against the original")
        cp = sub.add_parser("compile", help="export a Python model file (build() -> model, inputs) to .axm (and .onnx)",
                            description="Runs the file's build() and exports the model with its EXPORT settings, "
                                        "as `axyvora decompile` writes them. Compiling a file runs its code.")
        cp.add_argument("source", help="a .py file with build() returning (model, example_inputs)")
        cp.add_argument("-o", "--output", required=True, help="the .axm file to write")
        cp.add_argument("--onnx", help="also write this .onnx file")

        ac = sub.add_parser("accel", add_help=False,
                            help="optimize/benchmark models across backends: bench, explain, backends, models "
                                 "(`axyvora accel -h`)")
        ac.add_argument("accel_args", nargs=argparse.REMAINDER, help="arguments for `python -m axyvora.accel`")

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
    s.add_argument("--cors-origin", action="append", metavar="ORIGIN",
                   help="let browser pages from ORIGIN (e.g. https://app.example.com) call the API; repeatable, "
                        "'*' allows any origin. CORS is not authentication: combine it with API keys")
    s.add_argument("--host", default="127.0.0.1", help="bind address (use 0.0.0.0 in containers)")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--max-batch-size", type=int, default=32)
    s.add_argument("--batch-timeout-ms", type=float, default=2.0)
    s.add_argument("--max-body-mb", type=int, default=16)
    s.add_argument("--max-queue", type=int, default=1024,
                   help="requests that may wait per model version; more get HTTP 503 (default: 1024)")
    s.add_argument("--max-connections", type=int, default=2048, help="open HTTP connections (default: 2048)")
    s.add_argument("--log-level", default="info", type=str.lower,
                   choices=("debug", "info", "warning", "error", "critical"))

    j = sub.add_parser("js-client", help="write the JavaScript client for `axyvora serve` (browsers, Node, Deno, Bun)")
    j.add_argument("out", nargs="?", help="output file (default axyvora-client.mjs; '-' prints it)")
    j.add_argument("--module", choices=("esm", "cjs"), help="ES module (default) or CommonJS (default for .cjs files)")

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
    b.add_argument("--batch-size", type=_positive, default=1)
    b.add_argument("--dim", action="append", help="size for other dynamic dims, e.g. --dim seq=128")
    b.add_argument("--iters", type=_positive, default=100)
    b.add_argument("--warmup", type=int, default=10)
    b.add_argument("--int-high", type=int, default=2, help="exclusive upper bound for random integer inputs")

    ins = sub.add_parser("installers", help="write install.sh and install.ps1 (verified installs of a release)")
    ins.add_argument("-o", "--output", default=".", help="folder to write them to (default: here)")
    ins.add_argument("--repo", help="GitHub repository OWNER/NAME (default: from this package's metadata)")
    ins.add_argument("--release", help="release version (default: this one)")

    bd = sub.add_parser("bundle", help="offline (air-gapped) bundles: create one, or verify one before installing",
                        description="A bundle holds the Axyvora wheel and every dependency as wheels, pinned by "
                                    "SHA-256 in requirements.lock, with SHA256SUMS, a CycloneDX SBOM and the "
                                    "installers. Install it with install.sh --offline DIR (install.ps1 -Offline DIR).")
    bd.add_argument("action", choices=["create", "verify"])
    bd.add_argument("dir", help="the bundle folder")
    bd.add_argument("--python", help="create: target Python, e.g. 3.12 (default: this one)")
    bd.add_argument("--platform", help="create: target platform, one of " + ", ".join(
        ["linux-x86_64", "linux-aarch64", "macos-arm64", "macos-x86_64", "windows-amd64", "windows-arm64"])
        + " (default: this machine; another one needs uv)")
    bd.add_argument("--runtime", action="store_true", help="create: the inference-only axyvora-runtime")
    bd.add_argument("--small", action="store_true", help="create: without the optional dependencies")
    bd.add_argument("--extra", action="append", help="create: also an extra, e.g. gpu (repeatable)")
    bd.add_argument("--jupyter", action="store_true", help="create: also ipykernel")
    bd.add_argument("--wheel", help="create: a local Axyvora wheel instead of the release's")
    bd.add_argument("--release", help="create: release version (default: this one)")
    bd.add_argument("--base-url", help="create: a mirror of the release files (URL or folder)")
    bd.add_argument("--repo", help="create: GitHub repository OWNER/NAME (default: from this package's metadata)")
    bd.add_argument("--force", action="store_true", help="create: write into a folder that is not empty")

    sb = sub.add_parser("sbom", help="CycloneDX SBOM of this environment or of a bundle")
    sb.add_argument("-o", "--output", help="write it here instead of printing it")
    sb.add_argument("--bundle", help="the SBOM of this bundle's wheels instead of this environment")

    c = sub.add_parser("convert", help="convert between .axm and .onnx")
    c.add_argument("source", help="input model (.axm or .onnx)")
    c.add_argument("dest", help="output model (.onnx or .axm)")
    c.add_argument("--dim", action="append", help="tracing size for a dynamic ONNX dimension, e.g. --dim seq=16")
    h = sub.add_parser("hft", help="high-frequency trading tools: latency of a model, a synthetic market demo")
    hs = h.add_subparsers(dest="action", required=True)
    hl = hs.add_parser("latency", help="per-call latency percentiles of an .axm MLP (FastPredictor vs session)")
    hl.add_argument("model", help=".axm file")
    hl.add_argument("--iters", type=_positive, default=5000)
    hl.add_argument("--warmup", type=int, default=500)
    hd = hs.add_parser("demo", help="simulate an order book, compute features and backtest a simple signal")
    hd.add_argument("--steps", type=int, default=20000)
    hd.add_argument("--signal", type=float, default=0.6, help="strength of the simulated signal (0: none)")
    hd.add_argument("--horizon", type=int, default=10)
    hd.add_argument("--threshold", type=float, default=0.5)
    hd.add_argument("--seed", type=int, default=0)

    qu = sub.add_parser("quantum", help="draw an OpenQASM 2.0 circuit, or simulate it and print the counts")
    qu.add_argument("action", choices=("draw", "run"))
    qu.add_argument("circuit", help=".qasm file (OpenQASM 2.0)")
    qu.add_argument("--shots", type=int, default=1024)
    qu.add_argument("--seed", type=int, default=None)
    qu.add_argument("--error", type=float, default=0.0,
                    help="depolarizing probability of two-qubit gates (one-qubit gates: a tenth)")
    qu.add_argument("--json", action="store_true", help="counts as JSON")

    p.set_defaults(_plugin_handlers=_add_plugin_commands(sub))
    return p


_BUILTIN = {"info": _cmd_info, "init": _cmd_init, "serve": _cmd_serve, "js-client": _cmd_js_client,
            "inspect": _cmd_inspect, "view": _cmd_view,
            "predict": _cmd_predict, "benchmark": _cmd_benchmark, "convert": _cmd_convert, "suite": _cmd_suite,
            "firmware": _cmd_firmware, "hft": _cmd_hft, "accel": _cmd_accel, "dashboard": _cmd_dashboard,
            "installers": _cmd_installers, "bundle": _cmd_bundle, "sbom": _cmd_sbom, "audit": _cmd_audit,
            "decompile": _cmd_decompile, "compile": _cmd_compile, "quantum": _cmd_quantum}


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
    """Run the command line; returns the exit code. Problems with files, options or the network are one
    line on stderr and exit code 2 (``AXYVORA_TRACEBACK=1`` shows where they came from)."""
    try:
        code = _main(argv)
        sys.stdout.flush()  # a closed pipe shows here rather than at interpreter exit
        return code
    except BrokenPipeError:  # e.g. `axyvora inspect m.axm | head`
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())  # nothing more to flush at exit
        except (OSError, ValueError):  # stdout is not a file (tests, notebooks)
            pass
        return 141
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, ImportError, RuntimeError, OverflowError, EOFError, zipfile.BadZipFile,
            LookupError) as e:
        text = str(e.args[0]) if isinstance(e, KeyError) and e.args else str(e)
        if os.environ.get("AXYVORA_TRACEBACK") or (isinstance(e, KeyError) and " " not in text):
            raise  # a bare key is a bug, not a message
        print(f"error: {text or type(e).__name__}", file=sys.stderr)
        return 2


def _main(argv: Optional[Sequence[str]] = None) -> int:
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
