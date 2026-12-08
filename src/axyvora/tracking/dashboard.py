"""A live training dashboard for :class:`~axyvora.tracking.Tracker` runs, using only the standard library.

::

    axyvora dashboard --root experiments            # http://127.0.0.1:6006

    from axyvora.tracking import serve_dashboard
    dash = serve_dashboard("experiments", block=False)   # in a notebook or next to training
    print(dash.url)
    ...
    dash.shutdown()

The page polls the server every two seconds. A run being trained in another process shows up
and updates while it logs. The page has:

* one line chart per metric, with the selected runs overlaid (up to 8, one colour per run);
* weight and gradient histograms over time, as a heat map of counts per step (logged with
  ``Run.log_histogram`` or ``TrackingCallback(run, histograms=True)``);
* machine tiles: CPU load, memory, and GPU utilisation through NVML when ``pynvml`` and an
  NVIDIA GPU are present;
* a table of runs with their parameters and last metric values.

Metrics and histograms are read incrementally: the browser asks for the bytes of
``metrics.jsonl`` / ``histograms.jsonl`` past the offset it has, so a long run costs only its new
lines per poll. A NaN or infinite value (a diverged loss) is sent as a string and shown as such.
The server only reads run directories under ``root``, and it binds to ``127.0.0.1`` unless told
otherwise.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

__all__ = ["DashboardServer", "serve_dashboard", "system_snapshot"]

_MAX_CHUNK = 4 << 20  # bytes of metrics returned per request (the page keeps polling for the rest)


def _runs(root: str) -> dict:
    """``{"<experiment>/<run_id>": run directory}`` for every run under ``root``."""
    out: dict = {}
    if not os.path.isdir(root):
        return out
    for exp in sorted(os.listdir(root)):
        edir = os.path.join(root, exp)
        if not os.path.isdir(edir):
            continue
        for rid in sorted(os.listdir(edir)):
            path = os.path.join(edir, rid)
            if os.path.isfile(os.path.join(path, "meta.json")):
                out[f"{exp}/{rid}"] = path
    return out


def _read_lines(fpath: str, offset: int) -> tuple:
    """Complete lines of ``fpath`` after byte ``offset``: ``(lines, new_offset, more, reset)``.

    At most ``_MAX_CHUNK`` bytes are read per call (``more`` says there is more to read). A line
    still being written is left for the next call; a line longer than a whole chunk is skipped
    instead of blocking the reader. A file shorter than ``offset`` was replaced: reading restarts
    at 0 and ``reset`` is true.
    """
    try:
        size = os.path.getsize(fpath)
    except OSError:
        return [], 0, False, int(offset) > 0
    offset, reset = max(0, int(offset)), False
    if offset > size:
        offset, reset = 0, True
    with open(fpath, "rb") as f:
        f.seek(offset)
        data = f.read(_MAX_CHUNK)
        full = len(data) == _MAX_CHUNK
        end = data.rfind(b"\n") + 1
        if end == 0 and full:  # one line longer than a chunk: skip past it
            skipped = len(data)
            while True:
                tail = f.read(1 << 20)
                if not tail:
                    return [], offset, False, reset  # still being written
                i = tail.find(b"\n")
                if i >= 0:
                    return [], offset + skipped + i + 1, True, reset
                skipped += len(tail)
    return data[:end].splitlines(), offset + end, full, reset


def _read_metrics(path: str, offset: int) -> dict:
    """``metrics.jsonl`` records after byte ``offset``: ``[[key, step, value, time], ...]``."""
    lines, offset, more, reset = _read_lines(os.path.join(path, "metrics.jsonl"), offset)
    records = []
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        records.append([r.get("key"), r.get("step"), r.get("value"), r.get("time")])
    return {"records": records, "offset": offset, "more": more, "reset": reset}


def _read_histograms(path: str, key: str, offset: int) -> dict:
    """The ``key`` histograms of ``histograms.jsonl`` after byte ``offset``."""
    lines, offset, more, reset = _read_lines(os.path.join(path, "histograms.jsonl"), offset)
    needle = json.dumps(key).encode("utf-8")  # the key as written: other keys' lines are not parsed
    records = []
    for line in lines:
        if needle not in line:
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("key") == key:
            records.append({"step": r.get("step"), "edges": r.get("edges"), "counts": r.get("counts")})
    return {"records": records, "offset": offset, "more": more, "reset": reset}


class _HistogramKeys:
    """The histogram keys of each run, read incrementally (``/api/runs`` asks on every poll)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seen: dict = {}  # run path -> (byte offset, {key: None} in first-logged order)

    def __call__(self, path: str) -> list:
        fpath = os.path.join(path, "histograms.jsonl")
        with self._lock:
            offset, keys = self._seen.get(path, (0, {}))
            more = True
            while more:
                lines, offset, more, reset = _read_lines(fpath, offset)
                if reset:
                    keys = {}
                for line in lines:
                    try:
                        keys.setdefault(json.loads(line).get("key"), None)
                    except ValueError:
                        continue
            self._seen[path] = (offset, keys)
            return list(keys)


def _run_summary(rid: str, path: str, hist_keys: _HistogramKeys) -> Optional[dict]:
    try:
        with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):  # removed or unreadable right now: listed again on the next poll
        return None
    return {"id": rid, "experiment": meta.get("experiment"), "name": meta.get("name") or meta.get("run_id"),
            "status": meta.get("status"), "start_time": meta.get("start_time"), "end_time": meta.get("end_time"),
            "params": meta.get("params", {}), "tags": meta.get("tags", {}), "histograms": hist_keys(path)}


def _finite_json(obj: Any) -> Any:
    """``obj`` with NaN and infinities as the strings ``"NaN"``, ``"Infinity"``, ``"-Infinity"``.

    ``metrics.jsonl`` stores a diverged loss as a bare ``NaN``, which Python reads but browsers
    reject as JSON; the page turns these strings back into numbers.
    """
    if isinstance(obj, float) and not math.isfinite(obj):
        return "NaN" if obj != obj else ("Infinity" if obj > 0 else "-Infinity")
    if isinstance(obj, dict):
        return {k: _finite_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite_json(v) for v in obj]
    return obj


def system_snapshot() -> dict:
    """Machine load right now: CPU load averages, memory and (with NVML) GPU utilisation."""
    from .. import gpu, hardware

    snap: dict = {"time": time.time(), "cpus": os.cpu_count()}
    try:
        snap["load"] = list(os.getloadavg())
    except (AttributeError, OSError):
        snap["load"] = None
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        snap["memory_total"], snap["memory_used"] = int(vm.total), int(vm.total - vm.available)
    except ImportError:
        snap["memory_total"], snap["memory_used"] = hardware.inventory().get("memory_bytes"), None
    snap["gpus"] = gpu.utilization()
    return snap


class _Handler(BaseHTTPRequestHandler):
    server_version = "AxyvoraDashboard/1"

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet: the page polls every 2 s
        pass

    def _send(self, body: bytes, ctype: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: Any, status: int = 200) -> None:
        try:
            body = json.dumps(obj, allow_nan=False)
        except ValueError:  # NaN / inf somewhere (a diverged loss): send them as strings
            body = json.dumps(_finite_json(obj), allow_nan=False)
        self._send(body.encode("utf-8"), "application/json", status)

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        root = self.server.root  # type: ignore[attr-defined]
        try:
            if url.path in ("/", "/index.html"):
                from ._dashboard_page import PAGE

                self._send(PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif url.path == "/api/runs":
                keys = self.server.histogram_keys  # type: ignore[attr-defined]
                runs = [_run_summary(r, p, keys) for r, p in _runs(root).items()]
                self._json({"root": root, "runs": [r for r in runs if r is not None]})
            elif url.path in ("/api/metrics", "/api/histograms"):
                path = _runs(root).get(q.get("run", ""))
                offset = int(q.get("offset", 0) or 0)
                if path is None:  # only directories found under root are ever opened
                    self._json({"error": "unknown run"}, 404)
                elif url.path == "/api/metrics":
                    self._json(_read_metrics(path, offset))
                else:
                    self._json(_read_histograms(path, q.get("key", ""), offset))
            elif url.path == "/api/system":
                self._json(system_snapshot())
            else:
                self._json({"error": "not found"}, 404)
        except ValueError as e:  # a malformed query (offset=abc)
            self._json({"error": str(e)}, 400)
        except OSError as e:
            self._json({"error": str(e)}, 500)


class DashboardServer:
    """The HTTP server behind the dashboard (``serve_forever``/``start``/``shutdown``)."""

    def __init__(self, root: str = "experiments", host: str = "127.0.0.1", port: int = 6006) -> None:
        self.httpd = ThreadingHTTPServer((host, int(port)), _Handler)
        self.httpd.daemon_threads = True
        self.httpd.root = os.path.abspath(root)  # type: ignore[attr-defined]
        self.httpd.histogram_keys = _HistogramKeys()  # type: ignore[attr-defined]
        self._thread: Optional[threading.Thread] = None
        self._serving = threading.Event()

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}/"

    def serve_forever(self) -> None:
        self._serving.set()
        try:
            self.httpd.serve_forever()
        finally:
            self._serving.clear()

    def start(self) -> "DashboardServer":
        """Serve in a background thread."""
        self._serving.set()  # already, so a shutdown() right after start() still stops the thread
        self._thread = threading.Thread(target=self.serve_forever, name="axyvora-dashboard", daemon=True)
        self._thread.start()
        return self

    def wait(self) -> None:
        """Block until a server started with :meth:`start` stops (Ctrl+C still interrupts)."""
        while self._thread is not None and self._thread.is_alive():
            self._thread.join(0.5)

    def shutdown(self) -> None:
        if self._serving.is_set():  # httpd.shutdown() waits for serve_forever: call it only while that runs
            self.httpd.shutdown()
        if self._thread is not None:
            self._thread.join()
        self.httpd.server_close()

    def __enter__(self) -> "DashboardServer":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.shutdown()


def serve_dashboard(root: str = "experiments", *, host: str = "127.0.0.1", port: int = 6006, browse: bool = False,
                    block: bool = True) -> DashboardServer:
    """Serve the dashboard for the runs under ``root`` on ``http://host:port/``.

    ``port=0`` picks a free port (read it from ``.url``). With ``block=False`` the server runs
    in a background thread; call ``.shutdown()`` to stop it.
    """
    srv = DashboardServer(root, host, port)
    if browse:
        threading.Timer(0.3, webbrowser.open, args=(srv.url,)).start()
    if block:
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.shutdown()
    else:
        srv.start()
    return srv
