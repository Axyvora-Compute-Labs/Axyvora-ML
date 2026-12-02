"""Production HTTP model server (standard library only).

Features: multiple models per server, dynamic micro-batching of concurrent
requests, JSON REST API (named inputs, single input, or TF-Serving style
``instances``), liveness/readiness probes, Prometheus metrics, request-size
limits, request IDs, structured error responses and graceful shutdown.

Endpoints::

    GET  /healthz                      liveness
    GET  /readyz                       readiness
    GET  /metrics                      Prometheus text format
    GET  /v1/models                    list models + signatures
    GET  /v1/models/<name>             one model's signature + metadata
    POST /v1/models/<name>:predict     inference  (also /v1/models/<name>/predict)

Put a reverse proxy (nginx, Envoy, a cloud load balancer) in front for TLS and
authentication when exposing the server beyond localhost.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
import uuid
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional, Union

import numpy as np

from .._version import __version__
from ..deploy import InferenceSession

__all__ = ["ModelServer", "ServedModel", "serve"]

logger = logging.getLogger("axyvora.serving")

_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


class _Histogram:
    def __init__(self, buckets: tuple) -> None:
        self.buckets = buckets
        self.counts = [0] * (len(buckets) + 1)
        self.total = 0.0
        self.n = 0

    def observe(self, v: float) -> None:
        for i, b in enumerate(self.buckets):
            if v <= b:
                self.counts[i] += 1
                break
        else:
            self.counts[-1] += 1
        self.total += v
        self.n += 1

    def render(self, name: str, labels: str) -> list[str]:
        out, cum = [], 0
        for b, c in zip(self.buckets, self.counts):
            cum += c
            out.append(f'{name}_bucket{{{labels}le="{b}"}} {cum}')
        cum += self.counts[-1]
        out.append(f'{name}_bucket{{{labels}le="+Inf"}} {cum}')
        out.append(f"{name}_sum{{{labels.rstrip(',')}}} {self.total:.6f}")
        out.append(f"{name}_count{{{labels.rstrip(',')}}} {self.n}")
        return out


class _Metrics:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: dict[tuple[str, int], int] = {}
        self.latency: dict[str, _Histogram] = {}
        self.batch: dict[str, _Histogram] = {}
        self.inflight = 0
        self.started = time.time()

    def record(self, model: str, code: int, seconds: float) -> None:
        with self.lock:
            self.requests[(model, code)] = self.requests.get((model, code), 0) + 1
            self.latency.setdefault(model, _Histogram(_BUCKETS)).observe(seconds)

    def record_batch(self, model: str, rows: int) -> None:
        with self.lock:
            self.batch.setdefault(model, _Histogram((1, 2, 4, 8, 16, 32, 64, 128, 256))).observe(rows)

    def render(self) -> str:
        with self.lock:
            lines = ["# HELP axyvora_requests_total Inference requests by model and HTTP status.",
                     "# TYPE axyvora_requests_total counter"]
            for (m, c), n in sorted(self.requests.items()):
                lines.append(f'axyvora_requests_total{{model="{m}",code="{c}"}} {n}')
            lines += ["# HELP axyvora_request_latency_seconds End-to-end request latency.",
                      "# TYPE axyvora_request_latency_seconds histogram"]
            for m, h in sorted(self.latency.items()):
                lines += h.render("axyvora_request_latency_seconds", f'model="{m}",')
            lines += ["# HELP axyvora_batch_size Rows per executed batch.", "# TYPE axyvora_batch_size histogram"]
            for m, h in sorted(self.batch.items()):
                lines += h.render("axyvora_batch_size", f'model="{m}",')
            lines += ["# HELP axyvora_inflight_requests Requests being processed.",
                      "# TYPE axyvora_inflight_requests gauge", f"axyvora_inflight_requests {self.inflight}",
                      "# HELP axyvora_uptime_seconds Server uptime.", "# TYPE axyvora_uptime_seconds gauge",
                      f"axyvora_uptime_seconds {time.time() - self.started:.1f}"]
            return "\n".join(lines) + "\n"


class ClientError(ValueError):
    """Invalid request (HTTP 400)."""


class ServedModel:
    """A model plus its micro-batching worker.

    ``model`` is an :class:`InferenceSession` (or a path to an ``.axm`` file) or a
    Python callable ``f(feed: dict[str, ndarray]) -> dict[str, ndarray]``.
    """

    def __init__(self, name: str, model: Union[str, InferenceSession, Callable], max_batch_size: int = 32,
                 batch_timeout_ms: float = 2.0, metrics: Optional[_Metrics] = None,
                 input_names: Optional[list] = None, request_timeout_s: float = 300.0) -> None:
        self.name = name
        self.request_timeout_s = request_timeout_s
        if isinstance(model, str):
            model = InferenceSession(model)
        self.model = model
        self.metrics = metrics or _Metrics()
        if isinstance(model, InferenceSession):
            self.input_names = model.input_names
            self.signature = {
                "inputs": [{"name": s.name, "dtype": s.dtype.name, "shape": list(s.shape)} for s in model.inputs],
                "outputs": [{"name": s.name, "dtype": s.dtype.name, "shape": list(s.shape)} for s in model.outputs],
                "metadata": model.metadata,
            }
            self._run = model.run_dict
            can_batch = model.dynamic_batch
        else:
            self.input_names = list(input_names or ["input"])
            self.signature = {"inputs": [{"name": n} for n in self.input_names], "outputs": [], "metadata": {}}
            self._run = model
            can_batch = True
        self.max_batch_size = max(1, int(max_batch_size)) if can_batch else 1
        self.timeout = batch_timeout_ms / 1000.0
        self._queue: "queue.Queue" = queue.Queue()
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._loop, name=f"axyvora-batcher-{name}", daemon=True)
        self._worker.start()

    # -- batching --------------------------------------------------------- #
    def predict(self, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        fut: Future = Future()
        self._queue.put((feed, fut))
        return fut.result(timeout=self.request_timeout_s)

    @staticmethod
    def _rows(feed: dict[str, np.ndarray]) -> int:
        first = next(iter(feed.values()))
        return int(first.shape[0]) if first.ndim else 1

    @staticmethod
    def _key(feed: dict[str, np.ndarray]) -> tuple:
        return tuple((k, v.dtype.str, v.shape[1:]) for k, v in sorted(feed.items()))

    def _loop(self) -> None:
        pending: list = []
        while not self._stop.is_set():
            if not pending:
                item = self._queue.get()
                if item is None:
                    break
                pending.append(item)
            batch = [pending.pop(0)]
            key = self._key(batch[0][0])
            rows = self._rows(batch[0][0])
            deadline = time.monotonic() + self.timeout
            while rows < self.max_batch_size:
                compatible = [p for p in pending if self._key(p[0]) == key]
                if compatible:
                    nxt = compatible[0]
                    pending.remove(nxt)
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        nxt = self._queue.get(timeout=remaining)
                    except queue.Empty:
                        break
                    if nxt is None:
                        self._stop.set()
                        break
                    if self._key(nxt[0]) != key:
                        pending.append(nxt)
                        continue
                if rows + self._rows(nxt[0]) > self.max_batch_size:
                    pending.insert(0, nxt)
                    break
                batch.append(nxt)
                rows += self._rows(nxt[0])
            self._execute(batch, rows)
        for _feed, fut in pending:
            fut.set_exception(RuntimeError("server shutting down"))

    def _execute(self, batch: list, rows: int) -> None:
        self.metrics.record_batch(self.name, rows)
        try:
            if len(batch) == 1:
                batch[0][1].set_result(self._run(batch[0][0]))
                return
            names = list(batch[0][0])
            merged = {n: np.concatenate([b[0][n] for b in batch], axis=0) for n in names}
            out = self._run(merged)
            start = 0
            for feed, fut in batch:
                n = self._rows(feed)
                fut.set_result({k: v[start:start + n] for k, v in out.items()})
                start += n
        except Exception as e:  # noqa: BLE001 - propagate to every waiting request
            for _, fut in batch:
                if not fut.done():
                    fut.set_exception(e)

    def close(self) -> None:
        self._stop.set()
        self._queue.put(None)
        self._worker.join(timeout=5)


def _to_jsonable(v: np.ndarray) -> Any:
    if v.dtype.kind == "f":
        return np.where(np.isfinite(v), v, None).tolist() if not np.all(np.isfinite(v)) else v.tolist()
    return v.tolist()


def _parse_inputs(body: Any, model: ServedModel) -> tuple[dict[str, np.ndarray], bool]:
    if not isinstance(body, dict):
        raise ClientError("request body must be a JSON object")
    names = model.input_names
    if "instances" in body:
        inst = body["instances"]
        if not isinstance(inst, list) or not inst:
            raise ClientError("'instances' must be a non-empty list")
        if isinstance(inst[0], dict):
            feed = {n: np.asarray([row[n] for row in inst]) for n in names}
        elif len(names) == 1:
            feed = {names[0]: np.asarray(inst)}
        else:
            raise ClientError(f"model has inputs {names}; send instances as objects")
        return feed, True
    if "inputs" not in body:
        raise ClientError("request must contain 'inputs' or 'instances'")
    inputs = body["inputs"]
    if isinstance(inputs, dict):
        missing = [n for n in names if n not in inputs]
        if missing:
            raise ClientError(f"missing inputs: {missing}")
        return {n: np.asarray(inputs[n]) for n in names}, False
    if len(names) != 1:
        raise ClientError(f"model has inputs {names}; send 'inputs' as an object")
    return {names[0]: np.asarray(inputs)}, False


class _Handler(BaseHTTPRequestHandler):
    server_version = f"axyvora-serving/{__version__}"
    protocol_version = "HTTP/1.1"
    timeout = 60

    @property
    def app(self) -> "ModelServer":
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:
        logger.debug("%s - " + fmt, self.address_string(), *args)

    def _send(self, code: int, payload: Any, content_type: str = "application/json") -> None:
        body = payload if isinstance(payload, bytes) else (
            payload.encode() if isinstance(payload, str) else json.dumps(payload).encode())
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Request-ID", getattr(self, "_rid", ""))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, code: int, message: str) -> None:
        self._send(code, {"error": {"code": code, "message": message, "request_id": getattr(self, "_rid", "")}})

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        self._rid = self.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        app = self.app
        if path in ("/healthz", "/livez"):
            return self._send(200, {"status": "ok"})
        if path == "/readyz":
            return self._send(200 if app.ready else 503, {"status": "ready" if app.ready else "starting"})
        if path == "/metrics":
            return self._send(200, app.metrics.render(), "text/plain; version=0.0.4")
        if path == "/v1/models":
            return self._send(200, {"models": [{"name": n, **m.signature} for n, m in app.models.items()]})
        if path.startswith("/v1/models/"):
            name = path[len("/v1/models/"):]
            if name in app.models:
                return self._send(200, {"name": name, **app.models[name].signature})
            return self._error(404, f"model {name!r} not found")
        if path == "/":
            return self._send(200, {"service": "axyvora-serving", "version": __version__,
                                    "models": list(app.models)})
        return self._error(404, "not found")

    def do_POST(self) -> None:  # noqa: N802
        self._rid = self.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        t0 = time.perf_counter()
        path = self.path.split("?", 1)[0].rstrip("/")
        app = self.app
        name = None
        if path.startswith("/v1/models/"):
            rest = path[len("/v1/models/"):]
            for suffix in (":predict", "/predict"):
                if rest.endswith(suffix):
                    name = rest[: -len(suffix)]
        if name is None:
            return self._error(404, "not found")
        model = app.models.get(name)
        if model is None:
            return self._error(404, f"model {name!r} not found")
        code = 200
        with app.metrics.lock:
            app.metrics.inflight += 1
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > app.max_body_bytes:
                code = 413
                self.close_connection = True
                return self._error(413, f"request body exceeds {app.max_body_bytes} bytes")
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except (ValueError, UnicodeDecodeError):
                code = 400
                return self._error(400, "invalid JSON body")
            try:
                feed, row_format = _parse_inputs(body, model)
                out = model.predict(feed)
            except (ClientError, ValueError, TypeError, KeyError) as e:
                code = 400
                return self._error(400, str(e))
            outputs = {k: _to_jsonable(np.asarray(v)) for k, v in out.items()}
            latency = (time.perf_counter() - t0) * 1000.0
            if row_format:
                keys = list(outputs)
                if len(keys) == 1:
                    preds: Any = outputs[keys[0]]
                else:
                    preds = [{k: outputs[k][i] for k in keys} for i in range(len(outputs[keys[0]]))]
                return self._send(200, {"predictions": preds, "model": name, "latency_ms": round(latency, 3)})
            return self._send(200, {"outputs": outputs, "model": name, "latency_ms": round(latency, 3)})
        except Exception:  # noqa: BLE001 - never leak internals to clients
            code = 500
            logger.exception("request %s failed", self._rid)
            return self._error(500, "internal server error")
        finally:
            with app.metrics.lock:
                app.metrics.inflight -= 1
            app.metrics.record(name, code, time.perf_counter() - t0)


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 1024  # listen() backlog; socketserver's default of 5 drops bursts


class ModelServer:
    """Serve one or more models over HTTP.

    Example::

        server = ModelServer({"digits": "digits.axm"}, port=8080)
        server.serve_forever()          # or server.start() for a background thread
    """

    def __init__(self, models: Union[dict, str, InferenceSession, Callable], host: str = "127.0.0.1",
                 port: int = 8080, max_batch_size: int = 32, batch_timeout_ms: float = 2.0,
                 max_body_bytes: int = 16 * 1024 * 1024) -> None:
        if not isinstance(models, dict):
            models = {"model": models}
        self.metrics = _Metrics()
        self.models = {n: (m if isinstance(m, ServedModel) else
                           ServedModel(n, m, max_batch_size, batch_timeout_ms, self.metrics))
                       for n, m in models.items()}
        self.max_body_bytes = max_body_bytes
        self.httpd = _Server((host, port), _Handler)
        self.httpd.app = self  # type: ignore[attr-defined]
        self.ready = True
        self._thread: Optional[threading.Thread] = None

    @property
    def address(self) -> tuple[str, int]:
        return self.httpd.server_address[:2]  # type: ignore[return-value]

    @property
    def url(self) -> str:
        host, port = self.address
        return f"http://{host}:{port}"

    def serve_forever(self) -> None:
        logger.info("serving %s on %s", list(self.models), self.url)
        try:
            self.httpd.serve_forever(poll_interval=0.25)
        finally:
            self._close_models()

    def start(self) -> "ModelServer":
        """Serve in a background thread (returns immediately)."""
        self._thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.1},
                                        name="axyvora-http", daemon=True)
        self._thread.start()
        return self

    def _close_models(self) -> None:
        for m in self.models.values():
            m.close()

    def shutdown(self) -> None:
        """Stop accepting requests, finish in-flight batches and release the port."""
        self.ready = False
        self.httpd.shutdown()
        self.httpd.server_close()
        self._close_models()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def __enter__(self) -> "ModelServer":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.shutdown()


def serve(models: Any, host: str = "127.0.0.1", port: int = 8080, **kwargs: Any) -> None:
    """Blocking helper: ``ax.serving.serve("model.axm", port=8080)``."""
    ModelServer(models, host, port, **kwargs).serve_forever()
