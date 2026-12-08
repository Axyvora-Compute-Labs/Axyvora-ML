"""Production model server (HTTP: standard library only; gRPC: optional ``grpcio``).

Features: multiple models, several versions per model with weighted traffic
splitting (A/B tests, canaries) and sticky routing keys, hot reload from a model
repository without downtime, dynamic micro-batching of concurrent requests,
authentication hooks with roles, JSON REST API (named inputs, single input,
TF-Serving style ``instances``) and the KServe v2 / Triton protocol over REST and
gRPC, liveness/readiness probes, Prometheus metrics per model version, JSON
access logs, request-size limits, request IDs and graceful shutdown.

Endpoints::

    GET    /healthz  /readyz  /metrics                      probes, Prometheus (public by default)
    GET    /v1/models                                       models, versions, traffic split
    GET    /v1/models/<name>[/versions/<v>]                 signature + metadata
    POST   /v1/models/<name>[/versions/<v>]:predict         inference (routed / pinned version)
    PUT    /v1/models/<name>/traffic   {"1": 0.9, "2": 0.1} admin: traffic split
    PUT    /v1/models/<name>/default   {"version": "2"}     admin: default version
    DELETE /v1/models/<name>/versions/<v>                   admin: unload (drains in-flight requests)
    POST   /v1/models/<name>:reload, /v1/repository:reload  admin: re-scan the model repository
    GET    /v2  /v2/health/{live,ready}  /v2/models/<name>[/versions/<v>][/ready]   KServe v2
    POST   /v2/models/<name>[/versions/<v>]/infer                                  KServe v2 inference

Responses carry ``X-Request-ID`` and ``X-Model-Version``. Send ``X-Routing-Key``
to pin a caller to one side of a traffic split. Browser pages on other origins
may call the API when their origin is listed in ``cors_origins`` (CORS headers
and ``OPTIONS`` preflights; off by default). TLS is not terminated here: put
a reverse proxy or load balancer in front when exposing the server.
"""

from __future__ import annotations

import json
import logging
import queue
import re
import threading
import time
import uuid
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

from .._version import __version__
from ..deploy import InferenceSession, load_model
from .auth import Authenticator, AuthError, AuthRequest
from .kserve import ProtocolError, parse_rest_request, rest_response, split_binary_body, tensor_metadata
from .registry import ModelEndpoint, ModelRepository

__all__ = ["ModelServer", "ServedModel", "serve"]

logger = logging.getLogger("axyvora.serving")
access_logger = logging.getLogger("axyvora.serving.access")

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
        self.version_requests: dict[tuple[str, str, int], int] = {}
        self.version_latency: dict[tuple[str, str], _Histogram] = {}
        self.batch: dict[str, _Histogram] = {}
        self.auth_failures = 0
        self.reloads = 0
        self.inflight = 0
        self.started = time.time()
        self.versions_fn: Optional[Callable[[], dict]] = None
        self.extra_fn: Optional[Callable[[], list]] = None  # e.g. drift gauges from inference monitors

    def record(self, model: str, code: int, seconds: float, version: str = "-") -> None:
        with self.lock:
            self.requests[(model, code)] = self.requests.get((model, code), 0) + 1
            self.latency.setdefault(model, _Histogram(_BUCKETS)).observe(seconds)
            key = (model, str(version), code)
            self.version_requests[key] = self.version_requests.get(key, 0) + 1
            self.version_latency.setdefault((model, str(version)), _Histogram(_BUCKETS)).observe(seconds)

    def record_batch(self, model: str, rows: int, version: str = "-") -> None:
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
            lines += ["# HELP axyvora_version_requests_total Inference requests by model version and HTTP status.",
                      "# TYPE axyvora_version_requests_total counter"]
            for (m, v, c), n in sorted(self.version_requests.items()):
                lines.append(f'axyvora_version_requests_total{{model="{m}",version="{v}",code="{c}"}} {n}')
            lines += ["# HELP axyvora_version_request_latency_seconds Request latency by model version.",
                      "# TYPE axyvora_version_request_latency_seconds histogram"]
            for (m, v), h in sorted(self.version_latency.items()):
                lines += h.render("axyvora_version_request_latency_seconds", f'model="{m}",version="{v}",')
            lines += ["# HELP axyvora_batch_size Rows per executed batch.", "# TYPE axyvora_batch_size histogram"]
            for m, h in sorted(self.batch.items()):
                lines += h.render("axyvora_batch_size", f'model="{m}",')
            lines += ["# HELP axyvora_model_versions_loaded Loaded versions per model.",
                      "# TYPE axyvora_model_versions_loaded gauge"]
            for m, n in sorted((self.versions_fn() if self.versions_fn else {}).items()):
                lines.append(f'axyvora_model_versions_loaded{{model="{m}"}} {n}')
            lines += ["# HELP axyvora_auth_failures_total Rejected (401/403) requests.",
                      "# TYPE axyvora_auth_failures_total counter", f"axyvora_auth_failures_total {self.auth_failures}",
                      "# HELP axyvora_model_reloads_total Versions reloaded from the model repository.",
                      "# TYPE axyvora_model_reloads_total counter", f"axyvora_model_reloads_total {self.reloads}",
                      "# HELP axyvora_inflight_requests Requests being processed.",
                      "# TYPE axyvora_inflight_requests gauge", f"axyvora_inflight_requests {self.inflight}",
                      "# HELP axyvora_uptime_seconds Server uptime.", "# TYPE axyvora_uptime_seconds gauge",
                      f"axyvora_uptime_seconds {time.time() - self.started:.1f}"]
        if self.extra_fn is not None:  # computed outside the lock (drift reports can take a moment)
            lines += self.extra_fn()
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
                 input_names: Optional[list] = None, request_timeout_s: float = 300.0,
                 version: str = "1") -> None:
        self.name = name
        self.version = str(version)
        self.request_timeout_s = request_timeout_s
        if isinstance(model, str):
            model = load_model(model)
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
        self.metrics.record_batch(self.name, rows, self.version)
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


_V1_PREDICT = re.compile(r"^/v1/models/([^/:]+)(?:/versions/([^/:]+))?(?::predict|/predict)$")
_V1_MODEL = re.compile(r"^/v1/models/([^/:]+)(?:/versions/([^/:]+))?$")
_V2_INFER = re.compile(r"^/v2/models/([^/]+)(?:/versions/([^/]+))?/infer$")
_V2_MODEL = re.compile(r"^/v2/models/([^/]+)(?:/versions/([^/]+))?(/ready)?$")
_ADMIN = re.compile(r"^/v1/models/([^/:]+)(?::reload|/traffic|/default|/versions/([^/:]+))$")
_CORS_ALLOW_HEADERS = ("Authorization, Content-Type, X-API-Key, X-Request-ID, X-Routing-Key, "
                       "Inference-Header-Content-Length")
_CORS_EXPOSE_HEADERS = "X-Request-ID, X-Model-Version, Inference-Header-Content-Length"
_ORIGIN = re.compile(r"^[a-z][a-z0-9+.-]*://[^/?#\s]+$", re.IGNORECASE)


def _cors_origins(origins: Union[str, Sequence[str], None]) -> frozenset:
    """``None`` -> no CORS; ``"*"`` -> any origin; else exact ``scheme://host[:port]`` origins (case-insensitive)."""
    if origins is None:
        return frozenset()
    out = set()
    for o in [origins] if isinstance(origins, str) else origins:
        o = str(o).strip().rstrip("/")
        if o != "*" and not _ORIGIN.match(o):
            raise ValueError(f"CORS origin {o!r} must be '*' or scheme://host[:port], e.g. https://app.example.com")
        out.add(o.lower())
    return frozenset(out)


class _ClientGone(Exception):
    """Writing the response failed because the client closed the connection (its timeout, a cancel)."""


class _Reply(Exception):
    """Short-circuit a handler with an HTTP error response."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class _Handler(BaseHTTPRequestHandler):
    server_version = f"axyvora-serving/{__version__}"
    protocol_version = "HTTP/1.1"
    timeout = 60

    @property
    def app(self) -> "ModelServer":
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:
        logger.debug("%s - " + fmt, self.address_string(), *args)

    # -- plumbing ---------------------------------------------------------- #
    def _send(self, code: int, payload: Any, content_type: str = "application/json",
              headers: Optional[dict] = None) -> None:
        body = payload if isinstance(payload, bytes) else (
            payload.encode() if isinstance(payload, str) else json.dumps(payload).encode())
        self._respond(code, {"Content-Type": content_type, "Content-Length": str(len(body)),
                             "X-Request-ID": getattr(self, "_rid", ""), **self._cors(), **(headers or {})}, body)

    def _respond(self, code: int, headers: dict, body: bytes = b"") -> None:
        try:
            self._discard_body()
            self.send_response(code)
            for k, v in headers.items():
                self.send_header(k, v)
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            if body:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError) as e:
            raise _ClientGone() from e
        self._status = code

    def _error(self, code: int, message: str) -> None:
        if getattr(self, "_v2", False):  # KServe v2: {"error": "<message>"}
            return self._send(code, {"error": message})
        self._send(code, {"error": {"code": code, "message": message, "request_id": getattr(self, "_rid", "")}})

    def _begin(self) -> str:
        self._rid = self.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        self._t0 = time.perf_counter()
        self._status = 0
        self._principal = None
        self._log_extra: dict = {}
        self._body_read = False
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        self._v2 = path == "/v2" or path.startswith("/v2/")
        return path

    def _authorize(self, path: str, role: str) -> None:
        app = self.app
        if app.auth is None or path in app.public_paths:
            return
        try:
            req = AuthRequest("http", self.command, path, dict(self.headers.items()), self.client_address[0])
            principal = app.auth(req)
            principal.require(role)
        except AuthError as e:
            with app.metrics.lock:
                app.metrics.auth_failures += 1
            raise _Reply(e.status, str(e)) from None
        self._principal = principal

    def _raw_body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0:
            raise _Reply(400, "invalid Content-Length")
        if length > self.app.max_body_bytes:
            raise _Reply(413, f"request body exceeds {self.app.max_body_bytes} bytes")
        self._body_read = True
        return self.rfile.read(length)

    def _discard_body(self) -> None:
        """Consume a request body the handler did not read (an error or a body-less route), so the next
        request on this keep-alive connection starts at its request line, as nginx discards request bodies.
        Closing instead would reset a client that is still uploading, which then loses the response. Bodies
        over ``max_body_bytes`` (or with an invalid length) close the connection after the response."""
        if getattr(self, "_body_read", True):
            return
        self._body_read = True
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if 0 < length <= self.app.max_body_bytes:
            self.rfile.read(length)
        elif length != 0:
            self.close_connection = True

    def _cors(self) -> dict:
        """CORS response headers for the request's ``Origin`` (empty when CORS is off or the origin is not allowed)."""
        allowed = self.app.cors_origins
        origin = self.headers.get("Origin")
        if not allowed or not origin:
            return {}
        if "*" in allowed:
            return {"Access-Control-Allow-Origin": "*", "Access-Control-Expose-Headers": _CORS_EXPOSE_HEADERS}
        if origin.lower() in allowed:
            return {"Access-Control-Allow-Origin": origin, "Access-Control-Expose-Headers": _CORS_EXPOSE_HEADERS,
                    "Vary": "Origin"}
        return {"Vary": "Origin"}

    def _body(self) -> Any:
        try:
            return json.loads(self._raw_body() or b"{}")
        except (ValueError, UnicodeDecodeError):
            raise _Reply(400, "invalid JSON body") from None

    def _endpoint(self, name: str) -> ModelEndpoint:
        ep = self.app.models.get(name)
        if ep is None:
            raise _Reply(404, f"model {name!r} not found")
        return ep

    def _access_log(self, path: str) -> None:
        if not self.app.access_log:
            return
        rec = {"rid": self._rid, "method": self.command, "path": path, "status": self._status,
               "latency_ms": round((time.perf_counter() - self._t0) * 1e3, 3), "client": self.client_address[0],
               "principal": self._principal.name if self._principal else None, **self._log_extra}
        access_logger.info(json.dumps(rec))

    def _dispatch(self, fn: Callable[[str], None]) -> None:
        path = self._begin()
        try:
            try:
                fn(path)
            except _Reply as r:
                self._error(r.code, str(r))
            except _ClientGone:
                raise
            except Exception:  # noqa: BLE001 - never leak internals to clients
                logger.exception("request %s failed", self._rid)
                self._error(500, "internal server error")
        except _ClientGone:  # the client timed out or cancelled: nobody is left to answer
            self.close_connection = True
            self._status = 499
            logger.info("request %s: the client closed the connection before the response", self._rid)
        finally:
            self._access_log(path)

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        self._dispatch(self._get)

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch(self._post)

    def do_PUT(self) -> None:  # noqa: N802
        self._dispatch(self._put)

    def do_DELETE(self) -> None:  # noqa: N802
        self._dispatch(self._delete)

    def do_OPTIONS(self) -> None:  # noqa: N802 - CORS preflight
        if not self.app.cors_origins:  # unchanged behaviour without CORS: the stdlib's 501
            self.send_error(501, f"Unsupported method ({self.command!r})")
            return
        self._dispatch(self._options)

    def _options(self, path: str) -> None:
        # Browsers send preflights without credentials, so they are answered before any authentication.
        cors = self._cors()
        if "Access-Control-Allow-Origin" not in cors:
            raise _Reply(403, "origin not allowed by the server's CORS settings")
        self._respond(204, {**cors, "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
                            "Access-Control-Allow-Headers": _CORS_ALLOW_HEADERS, "Access-Control-Max-Age": "600",
                            "X-Request-ID": self._rid, "Content-Length": "0"})

    # -- GET --------------------------------------------------------------- #
    def _get(self, path: str) -> None:
        app = self.app
        if path in ("/healthz", "/livez"):
            self._authorize(path, "predict")
            return self._send(200, {"status": "ok"})
        if path == "/readyz":
            self._authorize(path, "predict")
            ready = app.is_ready()
            return self._send(200 if ready else 503, {"status": "ready" if ready else "starting"})
        if path == "/v2/health/live":
            self._authorize(path, "predict")
            return self._send(200, {"live": True})
        if path == "/v2/health/ready":
            self._authorize(path, "predict")
            ready = app.is_ready()
            return self._send(200 if ready else 400, {"ready": ready})
        if path == "/metrics":
            self._authorize(path, "predict")
            return self._send(200, app.metrics.render(), "text/plain; version=0.0.4")
        self._authorize(path, "predict")
        if path == "/v1/models":
            return self._send(200, {"models": [{"name": n, **m.signature} for n, m in app.models.items()]})
        if path.startswith("/v1/models/") and path.endswith("/monitoring"):
            name = path[len("/v1/models/"):-len("/monitoring")]
            self._endpoint(name)
            mon = app.monitors.get(name)
            if mon is None:
                raise _Reply(404, f"model {name!r} has no monitor")
            rep = mon.report()
            return self._send(200, {"name": name, "samples": mon.samples, "total": mon.total,
                                    "report": None if rep is None else rep.to_dict()})
        m = _V1_MODEL.match(path)
        if m:
            ep = self._endpoint(m.group(1))
            if m.group(2) is None:
                return self._send(200, {"name": ep.name, **ep.signature})
            info = ep.versions.get(m.group(2))
            if info is None:
                raise _Reply(404, f"model {ep.name!r} has no version {m.group(2)!r}")
            return self._send(200, {"name": ep.name, **info.worker.signature, **info.describe()})
        if path == "/v2":
            return self._send(200, {"name": "axyvora", "version": __version__,
                                    "extensions": ["model_repository"] if app.repository else []})
        m = _V2_MODEL.match(path)
        if m:
            name, version, ready = m.groups()
            ep = app.models.get(name)
            if ready:
                ok = ep is not None and ep.ready and (version is None or version in ep.versions)
                return self._send(200 if ok else 400, {"name": name, "ready": bool(ok)})
            if ep is None:
                raise _Reply(404, f"model {name!r} not found")
            sig = ep.signature
            return self._send(200, {"name": name, "versions": [v["version"] for v in sig["versions"]],
                                    "platform": "axyvora",
                                    "inputs": [tensor_metadata(s) for s in sig.get("inputs", []) if "dtype" in s],
                                    "outputs": [tensor_metadata(s) for s in sig.get("outputs", []) if "dtype" in s]})
        if path == "/":
            return self._send(200, {"service": "axyvora-serving", "version": __version__, "models": list(app.models)})
        raise _Reply(404, "not found")

    # -- POST -------------------------------------------------------------- #
    def _post(self, path: str) -> None:
        app = self.app
        m = _V1_PREDICT.match(path)
        if m:
            self._authorize(path, "predict")
            return self._predict_v1(*m.groups())
        m = _V2_INFER.match(path)
        if m:
            self._authorize(path, "predict")
            return self._infer_v2(*m.groups())
        if path == "/v1/repository:reload":
            self._authorize(path, "admin")
            if app.repository is None:
                raise _Reply(400, "the server has no model repository")
            return self._send(200, app.reload())
        m = _ADMIN.match(path)
        if m and path.endswith(":reload"):
            self._authorize(path, "admin")
            if app.repository is None:
                raise _Reply(400, "the server has no model repository")
            self._endpoint(m.group(1))
            return self._send(200, app.reload())
        raise _Reply(404, "not found")

    def _run(self, name: str, version: Optional[str], feed: dict) -> tuple[dict, str]:
        app = self.app
        ep = self._endpoint(name)
        key = self.headers.get("X-Routing-Key")
        with app.metrics.lock:
            app.metrics.inflight += 1
        code, used = 200, version or "-"
        try:
            try:
                out, used = ep.predict(feed, version=version, routing_key=key)
            except KeyError as e:
                code = 404
                raise _Reply(404, str(e.args[0] if e.args else e)) from None
            except LookupError as e:
                code = 503
                raise _Reply(503, str(e)) from None
            except (ClientError, ValueError, TypeError) as e:
                code = 400
                raise _Reply(400, str(e)) from None
            except Exception:
                code = 500
                raise
            self._log_extra = {"model": name, "version": used, "rows": ServedModel._rows(feed)}
            app.observe(name, feed, out)
            return out, used
        finally:
            with app.metrics.lock:
                app.metrics.inflight -= 1
            app.metrics.record(name, code, time.perf_counter() - self._t0, used)

    def _predict_v1(self, name: str, version: Optional[str]) -> None:
        ep = self._endpoint(name)
        body = self._body()
        try:
            feed, row_format = _parse_inputs(body, ep)
        except (ClientError, ValueError, TypeError, KeyError) as e:
            self.app.metrics.record(name, 400, time.perf_counter() - self._t0, version or "-")
            raise _Reply(400, str(e)) from None
        out, used = self._run(name, version, feed)
        outputs = {k: _to_jsonable(np.asarray(v)) for k, v in out.items()}
        latency = round((time.perf_counter() - self._t0) * 1000.0, 3)
        hdr = {"X-Model-Version": used}
        if row_format:
            keys = list(outputs)
            preds: Any = outputs[keys[0]] if len(keys) == 1 else \
                [{k: outputs[k][i] for k in keys} for i in range(len(outputs[keys[0]]))]
            return self._send(200, {"predictions": preds, "model": name, "model_version": used,
                                    "latency_ms": latency}, headers=hdr)
        return self._send(200, {"outputs": outputs, "model": name, "model_version": used, "latency_ms": latency},
                          headers=hdr)

    def _infer_v2(self, name: str, version: Optional[str]) -> None:
        self._endpoint(name)
        raw = self._raw_body()
        try:
            body, binary = split_binary_body(raw, self.headers.get("Inference-Header-Content-Length"))
            feed, wanted, rid = parse_rest_request(body, binary)
        except ProtocolError as e:
            raise _Reply(400, str(e)) from None
        out, used = self._run(name, version, feed)
        header, blob = rest_response(name, used, out, wanted, rid)
        hdr = {"X-Model-Version": used}
        if not blob:
            return self._send(200, header, headers=hdr)
        head = json.dumps(header).encode()
        hdr["Inference-Header-Content-Length"] = str(len(head))
        return self._send(200, head + blob, "application/octet-stream", headers=hdr)

    # -- admin: PUT / DELETE ------------------------------------------------ #
    def _put(self, path: str) -> None:
        m = _ADMIN.match(path)
        if not m or not (path.endswith("/traffic") or path.endswith("/default")):
            raise _Reply(404, "not found")
        self._authorize(path, "admin")
        ep = self._endpoint(m.group(1))
        body = self._body()
        try:
            if path.endswith("/traffic"):
                ep.set_traffic(body.get("traffic", body) if isinstance(body, dict) else None)
            else:
                ep.set_default(str(body["version"]))
        except (KeyError, ValueError, TypeError) as e:
            raise _Reply(400, str(e.args[0] if e.args else e)) from None
        logger.info("admin %s: model %s %s -> %s", self._principal.name if self._principal else "-", ep.name,
                    path.rsplit("/", 1)[-1], body)
        return self._send(200, {"name": ep.name, **ep.signature})

    def _delete(self, path: str) -> None:
        m = _ADMIN.match(path)
        if not m or m.group(2) is None:
            raise _Reply(404, "not found")
        self._authorize(path, "admin")
        ep = self._endpoint(m.group(1))
        try:
            ep.remove_version(m.group(2))
        except KeyError as e:
            raise _Reply(404, str(e.args[0])) from None
        return self._send(200, {"name": ep.name, **ep.signature})


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 1024  # listen() backlog; socketserver's default of 5 drops bursts


class ModelServer:
    """Serve one or more (versioned) models over HTTP and, optionally, gRPC.

    Args:
        models: ``{name: model}`` where a model is a path (``.axm``/``.onnx``), an
            ``InferenceSession``, a callable ``f(feed) -> outputs``, or ``{version: model}``
            for several versions. A single model is served as ``"model"``.
        repository: a model directory (``<name>/<version>/model.{axm,onnx}``) to serve
            and keep in sync (see :class:`ModelRepository`); combine with ``poll_interval``
            (seconds) for automatic hot reload.
        auth: an authenticator (e.g. :class:`APIKeyAuth`); ``None`` = no authentication.
        public_paths: paths reachable without credentials (probes and metrics by default).
        grpc_port: also serve the KServe v2 gRPC protocol on this port (needs ``grpcio``).
        access_log: emit one JSON line per request on the ``axyvora.serving.access`` logger.
        cors_origins: browser origins allowed to call the API from their pages (``"https://app.example.com"``,
            a list of them, or ``"*"`` for any). ``None`` (default) sends no CORS headers. CORS only lets
            browsers read responses; it is not authentication, so combine it with ``auth``.

    Example::

        server = ModelServer({"digits": {"1": "v1.axm", "2": "v2.onnx"}}, port=8080,
                             auth=APIKeyAuth({"secret-key-1": ["predict"], "ops-key-123": ["predict", "admin"]}))
        server.set_traffic("digits", {"1": 0.9, "2": 0.1})      # 10% canary
        server.serve_forever()          # or server.start() for a background thread
    """

    def __init__(self, models: Union[dict, str, InferenceSession, Callable, None] = None, host: str = "127.0.0.1",
                 port: int = 8080, max_batch_size: int = 32, batch_timeout_ms: float = 2.0,
                 max_body_bytes: int = 16 * 1024 * 1024, *, repository: Optional[str] = None,
                 poll_interval: Optional[float] = None, auth: Optional[Authenticator] = None,
                 public_paths: Optional[set] = None, grpc_port: Optional[int] = None,
                 access_log: bool = True, monitors: Optional[dict] = None,
                 cors_origins: Union[str, Sequence[str], None] = None) -> None:
        cors = _cors_origins(cors_origins)  # validated before any model is loaded
        if models is None:
            models = {}
        elif not isinstance(models, dict):
            models = {"model": models}
        self.metrics = _Metrics()
        self.max_batch_size, self.batch_timeout_ms = max_batch_size, batch_timeout_ms
        self.models: dict[str, ModelEndpoint] = {}
        for name, m in models.items():
            ep = self._make_endpoint(name)
            versions = m if isinstance(m, dict) else {"1": m}
            for version, model in versions.items():
                ep.add_version(version, model, source=model if isinstance(model, str) else None)
            self.models[name] = ep
        self.metrics.versions_fn = lambda: {n: len(ep.versions) for n, ep in self.models.items()}
        self.monitors = dict(monitors or {})
        self.metrics.extra_fn = self._monitor_lines
        self.repository = ModelRepository(repository) if repository else None
        self.poll_interval = poll_interval
        if self.repository is not None:
            self.reload()
        if not self.models:
            raise ValueError("no models to serve (pass models and/or a non-empty repository)")
        self.auth = auth
        self.public_paths = set(public_paths) if public_paths is not None else {
            "/healthz", "/livez", "/readyz", "/metrics", "/v2/health/live", "/v2/health/ready"}
        self.access_log = access_log
        self.cors_origins = cors
        self.max_body_bytes = max_body_bytes
        self.httpd = _Server((host, port), _Handler)
        self.httpd.app = self  # type: ignore[attr-defined]
        self.grpc = None
        if grpc_port is not None:
            from .grpc_server import GrpcServer

            self.grpc = GrpcServer(self, host, grpc_port)
        self.ready = True
        self._thread: Optional[threading.Thread] = None
        self._poller: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def _make_endpoint(self, name: str) -> ModelEndpoint:
        def make_worker(version: str, model: Any) -> ServedModel:
            if isinstance(model, ServedModel):
                return model
            return ServedModel(name, model, self.max_batch_size, self.batch_timeout_ms, self.metrics, version=version)

        return ModelEndpoint(name, make_worker)

    # -- management API ---------------------------------------------------- #
    def add_version(self, name: str, version: Union[str, int], model: Any, make_default: Optional[bool] = None) -> None:
        """Load another version of ``name`` (creating the model if needed) without interrupting traffic."""
        if isinstance(model, str):
            model = load_model(model)
        ep = self.models.get(name)
        if ep is None:
            ep = self.models[name] = self._make_endpoint(name)
        ep.add_version(version, model, make_default=make_default)

    def remove_version(self, name: str, version: Union[str, int]) -> None:
        self.models[name].remove_version(version)

    def set_traffic(self, name: str, weights: Optional[dict]) -> None:
        self.models[name].set_traffic(weights)

    def reload(self) -> dict:
        """Re-scan the model repository now (loads, reloads and unloads versions)."""
        if self.repository is None:
            raise RuntimeError("the server has no model repository")
        report = self.repository.poll(self.models, self._make_endpoint)
        with self.metrics.lock:
            self.metrics.reloads = self.repository.reloads
        return report

    def observe(self, name: str, feed: dict, outputs: dict) -> None:
        """Feed a served request to the model's monitor (never fails the request)."""
        mon = self.monitors.get(name)
        if mon is None:
            return
        try:
            mon.observe(feed, outputs)
        except Exception:  # noqa: BLE001 - monitoring must not break serving
            logger.exception("monitor for %s failed", name)

    def _monitor_lines(self) -> list:
        if not self.monitors:
            return []
        lines = ["# HELP axyvora_drift_psi Population stability index of a monitored feature vs. its reference.",
                 "# TYPE axyvora_drift_psi gauge"]
        for name, mon in sorted(self.monitors.items()):
            try:
                lines += mon.prometheus(name)
            except Exception:  # noqa: BLE001
                logger.exception("monitor report for %s failed", name)
        return lines

    def is_ready(self) -> bool:
        return self.ready and bool(self.models) and all(ep.ready for ep in self.models.values())

    @property
    def address(self) -> tuple[str, int]:
        return self.httpd.server_address[:2]  # type: ignore[return-value]

    @property
    def url(self) -> str:
        host, port = self.address
        return f"http://{host}:{port}"

    def _poll_loop(self) -> None:
        while not self._stop.wait(self.poll_interval):
            try:
                self.reload()
            except Exception:  # noqa: BLE001 - keep polling
                logger.exception("model repository poll failed")

    def _start_background(self) -> None:
        if self.grpc is not None:
            self.grpc.start()
        if self.repository is not None and self.poll_interval:
            self._poller = threading.Thread(target=self._poll_loop, name="axyvora-repo-poll", daemon=True)
            self._poller.start()

    def serve_forever(self) -> None:
        logger.info("serving %s on %s", list(self.models), self.url)
        self._start_background()
        try:
            self.httpd.serve_forever(poll_interval=0.25)
        finally:
            self._close_models()

    def start(self) -> "ModelServer":
        """Serve in a background thread (returns immediately)."""
        self._start_background()
        self._thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.1},
                                        name="axyvora-http", daemon=True)
        self._thread.start()
        return self

    def _close_models(self) -> None:
        self._stop.set()
        if self.grpc is not None:
            self.grpc.stop()
            self.grpc = None
        for m in list(self.models.values()):
            m.close()

    def shutdown(self) -> None:
        """Stop accepting requests, finish in-flight batches and release the ports."""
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
