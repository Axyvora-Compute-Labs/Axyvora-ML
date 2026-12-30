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

import collections
import contextlib
import io
import json
import logging
import re
import socket
import threading
import time
import uuid
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from http.server import BaseHTTPRequestHandler
from typing import Any, Callable, Iterator, Optional, Sequence, Union
from urllib.parse import quote, unquote

import numpy as np

from .._version import __version__
from ..deploy import InferenceSession, load_model
from ..serialization import finite_json
from ._http import (
    HEADER_TIMEOUT_S,
    IDLE,
    MIN_BODY_RATE,
    READING,
    WORKING,
    DeadlineReader,
    HTTPServer,
    content_length,
    format_host,
)
from .auth import Authenticator, AuthError, AuthRequest
from .kserve import ProtocolError, parse_rest_request, rest_response, split_binary_body, tensor_metadata
from .registry import ModelEndpoint, ModelRepository, NotFound, RequestTimeout, Unavailable

__all__ = ["ModelServer", "ServedModel", "serve"]

logger = logging.getLogger("axyvora.serving")
access_logger = logging.getLogger("axyvora.serving.access")

_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


def _label(value: Any) -> str:
    """Escape a Prometheus label value."""
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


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
                lines.append(f'axyvora_requests_total{{model="{_label(m)}",code="{c}"}} {n}')
            lines += ["# HELP axyvora_request_latency_seconds End-to-end request latency.",
                      "# TYPE axyvora_request_latency_seconds histogram"]
            for m, h in sorted(self.latency.items()):
                lines += h.render("axyvora_request_latency_seconds", f'model="{_label(m)}",')
            lines += ["# HELP axyvora_version_requests_total Inference requests by model version and HTTP status.",
                      "# TYPE axyvora_version_requests_total counter"]
            for (m, v, c), n in sorted(self.version_requests.items()):
                labels = f'model="{_label(m)}",version="{_label(v)}",code="{c}"'
                lines.append(f"axyvora_version_requests_total{{{labels}}} {n}")
            lines += ["# HELP axyvora_version_request_latency_seconds Request latency by model version.",
                      "# TYPE axyvora_version_request_latency_seconds histogram"]
            for (m, v), h in sorted(self.version_latency.items()):
                lines += h.render("axyvora_version_request_latency_seconds",
                                  f'model="{_label(m)}",version="{_label(v)}",')
            lines += ["# HELP axyvora_batch_size Rows per executed batch.", "# TYPE axyvora_batch_size histogram"]
            for m, h in sorted(self.batch.items()):
                lines += h.render("axyvora_batch_size", f'model="{_label(m)}",')
            lines += ["# HELP axyvora_model_versions_loaded Loaded versions per model.",
                      "# TYPE axyvora_model_versions_loaded gauge"]
            for m, n in sorted((self.versions_fn() if self.versions_fn else {}).items()):
                lines.append(f'axyvora_model_versions_loaded{{model="{_label(m)}"}} {n}')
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

    Requests are merged only when that cannot change an answer: exported models are checked for outputs
    that depend on other rows of the batch, and callables must return one row per input row (else their
    requests run one at a time). At most ``max_queue`` requests wait; more are refused (HTTP 503).
    """

    def __init__(self, name: str, model: Union[str, InferenceSession, Callable], max_batch_size: int = 32,
                 batch_timeout_ms: float = 2.0, metrics: Optional[_Metrics] = None,
                 input_names: Optional[list] = None, request_timeout_s: float = 300.0,
                 version: str = "1", max_queue: int = 1024) -> None:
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
            can_batch = max_batch_size > 1 and model.rows_independent()
            if max_batch_size > 1 and model.dynamic_batch and not can_batch:
                logger.info("model %s version %s: a row's result depends on the rows next to it, or could not be "
                            "shown not to; requests run one at a time", name, version)
        else:
            self.input_names = list(input_names or ["input"])
            self.signature = {"inputs": [{"name": n} for n in self.input_names], "outputs": [], "metadata": {}}
            self._run = model
            can_batch = True
        self.max_batch_size = max(1, int(max_batch_size)) if can_batch else 1
        self.max_queue = max(1, int(max_queue))
        self.timeout = batch_timeout_ms / 1000.0
        self._waiting: collections.deque = collections.deque()  # (feed, future, batching key, rows)
        self._cond = threading.Condition()
        self._closing = False
        self._worker = threading.Thread(target=self._loop, name=f"axyvora-batcher-{name}", daemon=True)
        self._worker.start()

    # -- batching --------------------------------------------------------- #
    def predict(self, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if isinstance(self.model, InferenceSession):  # a bad request must not reach the batch of others
            missing = [n for n in self.input_names if n not in feed]
            if missing:
                raise ClientError(f"missing inputs: {missing}")
            feed = dict(zip(self.input_names, self.model._prepare([feed[n] for n in self.input_names])[0]))
        fut: Future = Future()
        with self._cond:
            if self._closing:
                raise Unavailable(f"model {self.name!r} version {self.version} is being unloaded")
            if len(self._waiting) >= self.max_queue:
                raise Unavailable(f"model {self.name!r} is overloaded; retry later")
            self._waiting.append((feed, fut, self._key(feed), self._rows(feed)))
            self._cond.notify()
        try:
            return fut.result(timeout=self.request_timeout_s)
        except FutureTimeout:
            if fut.done() and not fut.cancelled():  # raised by the model itself
                raise
            fut.cancel()  # not started yet: don't run it for nobody
            raise RequestTimeout(f"no result within {self.request_timeout_s:g} s") from None

    @staticmethod
    def _rows(feed: dict[str, np.ndarray]) -> int:
        first = next(iter(feed.values()), None)
        return int(first.shape[0]) if first is not None and first.ndim else 1

    @staticmethod
    def _key(feed: dict[str, np.ndarray]) -> Optional[tuple]:
        """Requests with equal keys can be concatenated; None: this one has to run alone."""
        if not feed or any(v.ndim == 0 for v in feed.values()) or len({v.shape[0] for v in feed.values()}) != 1:
            return None
        return tuple((k, feed[k].dtype.str, feed[k].shape[1:]) for k in sorted(feed))

    def _next_batch(self) -> Optional[list]:
        """Wait for work; None once the model is closing and everything accepted has run."""
        with self._cond:
            while not self._waiting:
                if self._closing:
                    return None
                self._cond.wait()
            batch = [self._waiting.popleft()]
            key, rows = batch[0][2], batch[0][3]
            deadline = time.monotonic() + self.timeout
            while key is not None and rows < self.max_batch_size:
                found = next((item for item in self._waiting if item[2] == key), None)
                if found is not None:
                    if rows + found[3] > self.max_batch_size:
                        break
                    self._waiting.remove(found)
                    batch.append(found)
                    rows += found[3]
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self._closing:
                    break
                self._cond.wait(remaining)
            return batch

    def _loop(self) -> None:
        while True:
            batch = self._next_batch()
            if batch is None:
                return
            batch = [item for item in batch if item[1].set_running_or_notify_cancel()]
            if batch:
                self._execute(batch)

    def _execute(self, batch: list) -> None:
        if len(batch) > 1:
            try:
                results = self._run_merged(batch)
            except Exception:  # noqa: BLE001 - one request spoils it: run them alone, so only that one fails
                results = None
            if results is not None:
                for (_feed, fut, _key, _rows), out in zip(batch, results):
                    fut.set_result(out)
                return
        for feed, fut, _key, rows in batch:
            self.metrics.record_batch(self.name, rows, self.version)
            try:
                out = self._run(feed)
            except BaseException as e:  # noqa: BLE001 - goes to the waiting request; the worker lives on
                fut.set_exception(e)
            else:
                fut.set_result(out)

    def _run_merged(self, batch: list) -> Optional[list]:
        rows = sum(item[3] for item in batch)
        out = self._run({n: np.concatenate([item[0][n] for item in batch], axis=0) for n in batch[0][0]})
        if any(np.ndim(v) == 0 or np.shape(v)[0] != rows for v in out.values()):
            self.max_batch_size = 1
            logger.warning("model %s version %s: outputs do not have one row per input row; batching is off",
                           self.name, self.version)
            return None
        self.metrics.record_batch(self.name, rows, self.version)
        results, start = [], 0
        for item in batch:
            results.append({k: v[start:start + item[3]] for k, v in out.items()})
            start += item[3]
        return results

    def close(self, timeout: float = 30.0) -> None:
        """Refuse new requests, finish the accepted ones and stop the worker."""
        with self._cond:
            self._closing = True
            self._cond.notify_all()
        self._worker.join(timeout)
        with self._cond:
            left = list(self._waiting)
            self._waiting.clear()
        for item in left:
            if item[1].set_running_or_notify_cancel():
                item[1].set_exception(Unavailable("server shutting down"))


def _to_jsonable(v: np.ndarray) -> Any:
    if v.dtype.kind == "f":
        return np.where(np.isfinite(v), v, None).tolist() if not np.all(np.isfinite(v)) else v.tolist()
    return v.tolist()


def _dumps(payload: Any) -> bytes:
    try:
        return json.dumps(payload, allow_nan=False).encode()
    except ValueError:  # it holds a NaN or an infinity
        return json.dumps(finite_json(payload), allow_nan=False).encode()


def _parse_inputs(body: Any, model: ServedModel) -> tuple[dict[str, np.ndarray], bool]:
    if not isinstance(body, dict):
        raise ClientError("request body must be a JSON object")
    names = model.input_names
    if "instances" in body:
        inst = body["instances"]
        if not isinstance(inst, list) or not inst:
            raise ClientError("'instances' must be a non-empty list")
        if isinstance(inst[0], dict):
            if any(not isinstance(row, dict) or n not in row for row in inst for n in names):
                raise ClientError(f"every instance must be an object with the inputs {names}")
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


def _names(m: "re.Match") -> tuple:
    """The groups of a matched route, percent-decoded (model names may hold spaces or non-ASCII text)."""
    return tuple(g if g is None else unquote(g) for g in m.groups())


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
    timeout = 60  # seconds between requests on a kept-alive connection, and to send a response
    disable_nagle_algorithm = True  # headers and body are separate writes

    def setup(self) -> None:
        super().setup()
        self.rfile.close()
        self._conn = self.server.connections[self.request]  # type: ignore[attr-defined]
        self.rfile = io.BufferedReader(DeadlineReader(self._conn), 65536)

    def handle_one_request(self) -> None:
        if self._conn.enter(IDLE, self.timeout):
            super().handle_one_request()
        else:
            self.close_connection = True

    @property
    def app(self) -> "ModelServer":
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:
        logger.debug("%s - " + fmt, self.address_string(), *args)

    # -- plumbing ---------------------------------------------------------- #
    def _send(self, code: int, payload: Any, content_type: str = "application/json",
              headers: Optional[dict] = None) -> None:
        body = payload if isinstance(payload, bytes) else (
            payload.encode() if isinstance(payload, str) else _dumps(payload))
        self._respond(code, {"Content-Type": content_type, "Content-Length": str(len(body)),
                             "X-Request-ID": getattr(self, "_rid", ""), **self._cors(), **(headers or {})}, body)

    def _respond(self, code: int, headers: dict, body: bytes = b"") -> None:
        try:
            self._discard_body()
            if self.server.draining:  # type: ignore[attr-defined]
                self.close_connection = True
            self.connection.settimeout(self.timeout)
            self.send_response(code)
            for k, v in headers.items():
                self.send_header(k, v)
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            if body and self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, socket.timeout) as e:
            raise _ClientGone() from e
        self._status = code

    def _error(self, code: int, message: str) -> None:
        headers = {"Retry-After": "1"} if code == 503 else None
        if getattr(self, "_v2", False):  # KServe v2: {"error": "<message>"}
            return self._send(code, {"error": message}, headers=headers)
        self._send(code, {"error": {"code": code, "message": message, "request_id": getattr(self, "_rid", "")}},
                   headers=headers)

    def _begin(self) -> str:
        self._conn.enter(WORKING)
        rid = self.headers.get("X-Request-ID") or ""
        self._rid = rid if re.fullmatch(r"[ -~]{1,200}", rid) else uuid.uuid4().hex[:16]
        self._held = 0  # body bytes counted against the server's memory budget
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
        return b"".join(self._body_pieces())

    def _body_pieces(self) -> Iterator[bytes]:
        """The request body, however it is framed, within the size limit and the time a client may take."""
        limit = self.app.max_body_bytes
        self._body_read = True
        try:
            length = content_length(self.headers)
        except ValueError as e:
            self.close_connection = True
            raise _Reply(400, str(e)) from None
        if length is not None and length > limit:
            self.close_connection = True
            raise _Reply(413, f"request body exceeds {limit} bytes")
        if length == 0:
            return
        self._conn.enter(READING, HEADER_TIMEOUT_S + (limit if length is None else length) / MIN_BODY_RATE)
        try:
            if length is not None:
                yield from self._read_exactly(length)
            else:
                yield from self._chunks(limit)
        except socket.timeout:
            self.close_connection = True
            raise _Reply(408, "timed out reading the request body") from None
        except ConnectionError as e:
            raise _ClientGone() from e
        except _Reply:
            self.close_connection = True  # where the next request would start is unknown
            raise
        self._conn.enter(WORKING)

    def _read_exactly(self, n: int) -> Iterator[bytes]:
        while n:
            piece = self.rfile.read1(min(n, 65536))
            if not piece:
                raise _Reply(400, "the request body is shorter than announced")
            self._held += len(piece)
            if not self.app._hold(len(piece)):
                raise _Reply(503, "too many large requests; retry later")
            n -= len(piece)
            yield piece

    def _chunks(self, limit: int) -> Iterator[bytes]:
        total = 0
        while True:
            line = self.rfile.readline(1024)
            size = line.split(b";", 1)[0].strip()
            if not line.endswith(b"\r\n") or not re.fullmatch(rb"[0-9a-fA-F]{1,15}", size):
                raise _Reply(400, "malformed chunked body")
            n = int(size, 16)
            total += n
            if total > limit:
                raise _Reply(413, f"request body exceeds {limit} bytes")
            if n == 0:
                break
            yield from self._read_exactly(n)
            if self.rfile.read(2) != b"\r\n":  # a lone line feed would be read differently by some proxies
                raise _Reply(400, "malformed chunked body")
        for _ in range(100):  # trailers
            line = self.rfile.readline(65537)
            if line == b"\r\n":
                return
            if not line.endswith(b"\n"):
                break
        raise _Reply(400, "malformed chunked body")

    def _discard_body(self) -> None:
        """Consume a request body the handler did not read (an error or a body-less route), so the next
        request on this keep-alive connection starts at its request line, as nginx discards request bodies.
        Closing instead would reset a client that is still uploading, which then loses the response. Bodies
        over ``max_body_bytes`` (or that cannot be read) close the connection after the response."""
        if getattr(self, "_body_read", True):
            return
        try:
            for piece in self._body_pieces():
                self.app._hold(-len(piece))
                self._held -= len(piece)
        except _Reply:
            pass  # the connection closes after the response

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

    def _parsing(self, raw: bytes) -> Any:
        """Parse large bodies one at a time: as Python objects they take some ten times their size, and
        the interpreter lock would not let them be parsed any faster side by side."""
        return self.app._parse_lock if len(raw) > 1 << 20 else contextlib.nullcontext()

    def _body(self, raw: Optional[bytes] = None) -> Any:
        raw = self._raw_body() if raw is None else raw
        try:
            return json.loads(raw or b"{}")
        except (ValueError, UnicodeDecodeError):
            raise _Reply(400, "invalid JSON body") from None
        except RecursionError:
            raise _Reply(400, "the JSON body is nested too deeply") from None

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
            except NotFound as e:
                self._error(404, str(e))
            except Unavailable as e:
                self._error(503, str(e))
            except Exception:  # noqa: BLE001 - never leak internals to clients
                logger.exception("request %s failed", self._rid)
                self._error(500, "internal server error")
        except _ClientGone:  # the client timed out or cancelled: nobody is left to answer
            self.close_connection = True
            self._status = 499
            logger.info("request %s: the client closed the connection before the response", self._rid)
        finally:
            self.app._hold(-self._held)
            self._access_log(path)

    def do_HEAD(self) -> None:  # noqa: N802 - load balancers probe with it
        self._dispatch(self._get)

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
            return self._send(200, {"models": [{"name": n, **m.signature} for n, m in list(app.models.items())]})
        if path.startswith("/v1/models/") and path.endswith("/monitoring"):
            name = unquote(path[len("/v1/models/"):-len("/monitoring")])
            self._endpoint(name)
            mon = app.monitors.get(name)
            if mon is None:
                raise _Reply(404, f"model {name!r} has no monitor")
            rep = mon.report()
            return self._send(200, {"name": name, "samples": mon.samples, "total": mon.total,
                                    "report": None if rep is None else rep.to_dict()})
        m = _V1_MODEL.match(path)
        if m:
            ep = self._endpoint(unquote(m.group(1)))
            if m.group(2) is None:
                return self._send(200, {"name": ep.name, **ep.signature})
            info = ep.choose(unquote(m.group(2)))
            return self._send(200, {"name": ep.name, **info.worker.signature, **info.describe()})
        if path == "/v2":
            return self._send(200, {"name": "axyvora", "version": __version__,
                                    "extensions": ["model_repository"] if app.repository else []})
        m = _V2_MODEL.match(path)
        if m:
            name, version, ready = _names(m)[:3]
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
            return self._predict_v1(*_names(m))
        m = _V2_INFER.match(path)
        if m:
            self._authorize(path, "predict")
            return self._infer_v2(*_names(m))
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
            self._endpoint(unquote(m.group(1)))
            return self._send(200, app.reload())
        raise _Reply(404, "not found")

    def _run(self, name: str, version: Optional[str], feed: dict) -> tuple[dict, str]:
        app = self.app
        ep = self._endpoint(name)
        key = self.headers.get("X-Routing-Key")
        with app.metrics.lock:
            app.metrics.inflight += 1
        # Only versions that exist become metric labels: names made up by clients would grow them for ever.
        code, used = 500, version if version in ep.versions else "-"
        try:
            try:
                out, used = ep.predict(feed, version=version, routing_key=key)
                code = 200
            except NotFound as e:
                code = 404
                raise _Reply(404, str(e)) from None
            except Unavailable as e:
                code = 503
                raise _Reply(503, str(e)) from None
            except RequestTimeout as e:
                code = 504
                raise _Reply(504, str(e)) from None
            except (ValueError, TypeError, LookupError) as e:  # LookupError: e.g. a token id outside the vocabulary
                code = 400
                raise _Reply(400, str(e)) from None
            self._log_extra = {"model": name, "version": used, "rows": ServedModel._rows(feed)}
            app.observe(name, feed, out)
            return out, used
        finally:
            with app.metrics.lock:
                app.metrics.inflight -= 1
            app.metrics.record(name, code, time.perf_counter() - self._t0, used)

    def _reject(self, name: str, code: int, version: str = "-") -> None:
        self.app.metrics.record(name, code, time.perf_counter() - self._t0, version)

    def _predict_v1(self, name: str, version: Optional[str]) -> None:
        ep = self._endpoint(name)
        try:
            raw = self._raw_body()
            with self._parsing(raw):
                body = self._body(raw)
                feed, row_format = _parse_inputs(body, ep if version is None else ep.choose(version).worker)
                del body  # large: freed before the model runs
        except NotFound:
            self._reject(name, 404)
            raise
        except (ValueError, TypeError) as e:
            self._reject(name, 400, version if version in ep.versions else "-")
            raise _Reply(400, str(e)) from None
        out, used = self._run(name, version, feed)
        outputs = {k: _to_jsonable(np.asarray(v)) for k, v in out.items()}
        latency = round((time.perf_counter() - self._t0) * 1000.0, 3)
        hdr = {"X-Model-Version": _header(used)}
        if row_format:
            keys, rows = list(outputs), ServedModel._rows(feed)
            if len(keys) == 1:
                preds: Any = outputs[keys[0]]
            else:
                whole = [k for k in keys if not isinstance(outputs[k], list) or len(outputs[k]) != rows]
                if whole:
                    raise _Reply(400, f"outputs {whole} do not have one entry per instance; send 'inputs' instead")
                preds = [{k: outputs[k][i] for k in keys} for i in range(rows)]
            return self._send(200, {"predictions": preds, "model": name, "model_version": used,
                                    "latency_ms": latency}, headers=hdr)
        return self._send(200, {"outputs": outputs, "model": name, "model_version": used, "latency_ms": latency},
                          headers=hdr)

    def _infer_v2(self, name: str, version: Optional[str]) -> None:
        self._endpoint(name)
        try:
            raw = self._raw_body()
            with self._parsing(raw):
                body, binary = split_binary_body(raw, self.headers.get("Inference-Header-Content-Length"))
                feed, wanted, rid = parse_rest_request(body, binary)
                del body, binary
        except ProtocolError as e:
            self._reject(name, 400)
            raise _Reply(400, str(e)) from None
        out, used = self._run(name, version, feed)
        try:
            header, blob = rest_response(name, used, out, wanted, rid)
        except ProtocolError as e:
            raise _Reply(400, str(e)) from None
        hdr = {"X-Model-Version": _header(used)}
        if not blob:
            return self._send(200, header, headers=hdr)
        head = _dumps(header)
        hdr["Inference-Header-Content-Length"] = str(len(head))
        return self._send(200, head + blob, "application/octet-stream", headers=hdr)

    # -- admin: PUT / DELETE ------------------------------------------------ #
    def _put(self, path: str) -> None:
        m = _ADMIN.match(path)
        if not m or not (path.endswith("/traffic") or path.endswith("/default")):
            raise _Reply(404, "not found")
        self._authorize(path, "admin")
        ep = self._endpoint(unquote(m.group(1)))
        body = self._body()
        try:
            if not isinstance(body, dict):
                raise ClientError("the body must be a JSON object")
            if path.endswith("/traffic"):
                ep.set_traffic(body.get("traffic", body))
            else:
                if "version" not in body:
                    raise ClientError('the body must be {"version": "<version>"}')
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
        ep = self._endpoint(unquote(m.group(1)))
        try:
            ep.remove_version(unquote(m.group(2)))
        except KeyError as e:
            raise _Reply(404, str(e.args[0])) from None
        return self._send(200, {"name": ep.name, **ep.signature})


def _header(value: str) -> str:
    """A version name as a header value (percent-encoded if it is not plain ASCII)."""
    return value if re.fullmatch(r"[!-~]([ -~]*[!-~])?", value) else quote(value)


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
        max_queue: requests that may wait for one model version; further ones get HTTP 503 with ``Retry-After``.
        max_connections: open HTTP connections (lowered to fit the process's file descriptor limit). When
            it is reached, idle connections are closed first, then clients that are slow to send.
        drain_timeout_s: how long :meth:`shutdown` waits for accepted requests to finish.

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
                 cors_origins: Union[str, Sequence[str], None] = None, max_queue: int = 1024,
                 max_connections: int = 2048, drain_timeout_s: float = 25.0) -> None:
        cors = _cors_origins(cors_origins)  # validated before any model is loaded
        if models is None:
            models = {}
        elif not isinstance(models, dict):
            models = {"model": models}
        self.metrics = _Metrics()
        self.max_batch_size, self.batch_timeout_ms = max_batch_size, batch_timeout_ms
        self.max_queue, self.drain_timeout_s = max_queue, drain_timeout_s
        self._parse_lock = threading.Lock()
        self._body_bytes, self._body_lock = 0, threading.Lock()
        self._max_held = max(256 << 20, 4 * max_body_bytes)  # memory for the bodies of all requests together
        self._finish_lock, self._started, self._stop = threading.Lock(), False, threading.Event()
        self.models: dict[str, ModelEndpoint] = {}
        for name, m in models.items():
            ep = self._make_endpoint(name)
            versions = m if isinstance(m, dict) else {"1": m}
            for version, model in versions.items():
                ep.add_version(version, model, source=model if isinstance(model, str) else None)
            self.models[name] = ep
        self.metrics.versions_fn = lambda: {n: len(ep.versions) for n, ep in list(self.models.items())}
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
        self.httpd = HTTPServer((host, port), _Handler, max_connections)
        self.httpd.app = self  # type: ignore[attr-defined]
        self.grpc = None
        if grpc_port is not None:
            from .grpc_server import GrpcServer

            try:
                self.grpc = GrpcServer(self, host, grpc_port)
            except BaseException:
                self.httpd.server_close()
                raise
        self.ready = True
        self._thread: Optional[threading.Thread] = None
        self._poller: Optional[threading.Thread] = None

    def _make_endpoint(self, name: str) -> ModelEndpoint:
        def make_worker(version: str, model: Any) -> ServedModel:
            if isinstance(model, ServedModel):
                return model
            return ServedModel(name, model, self.max_batch_size, self.batch_timeout_ms, self.metrics, version=version,
                               max_queue=self.max_queue)

        return ModelEndpoint(name, make_worker)

    def _hold(self, n: int) -> bool:
        """Count ``n`` request body bytes as held in memory; False when that is more than the server allows."""
        with self._body_lock:
            self._body_bytes += n
            return self._body_bytes <= self._max_held

    # -- management API ---------------------------------------------------- #
    def add_version(self, name: str, version: Union[str, int], model: Any, make_default: Optional[bool] = None) -> None:
        """Load another version of ``name`` (creating the model if needed) without interrupting traffic."""
        if isinstance(model, str):
            model = load_model(model)
        ep = self.models.get(name) or self._make_endpoint(name)
        ep.add_version(version, model, make_default=make_default)
        self.models[name] = ep  # visible to requests only once it can answer them

    def remove_version(self, name: str, version: Union[str, int]) -> None:
        self.models[name].remove_version(version)

    def set_traffic(self, name: str, weights: Optional[dict]) -> None:
        self.models[name].set_traffic(weights)

    def reload(self, retry_failed: bool = True) -> dict:
        """Re-scan the model repository now (loads, reloads and unloads versions). ``retry_failed=False``
        leaves out files that failed to load before and have not changed since."""
        if self.repository is None:
            raise RuntimeError("the server has no model repository")
        report = self.repository.poll(self.models, self._make_endpoint, retry_failed)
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
        return self.ready and bool(self.models) and all(ep.ready for ep in list(self.models.values()))

    @property
    def address(self) -> tuple[str, int]:
        return self.httpd.server_address[:2]  # type: ignore[return-value]

    @property
    def url(self) -> str:
        host, port = self.address
        return f"http://{format_host(host)}:{port}"

    def _poll_loop(self) -> None:
        while not self._stop.wait(self.poll_interval):
            try:
                self.reload(retry_failed=False)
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
        self._started = True
        try:
            if not self._stop.is_set():
                self._start_background()
                self.httpd.serve_forever(poll_interval=0.25)
        finally:
            self._finish()

    def start(self) -> "ModelServer":
        """Serve in a background thread (returns immediately)."""
        self._started = True
        self._start_background()
        self._thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.1},
                                        name="axyvora-http", daemon=True)
        self._thread.start()
        return self

    def _finish(self) -> None:
        """Close the port, answer what was accepted, then stop the models. Runs once; other callers wait for it."""
        with self._finish_lock:
            self.ready = False
            self._stop.set()
            self.httpd.server_close()
            deadline = time.monotonic() + self.drain_timeout_s  # for everything below together
            grpc, self.grpc = self.grpc, None
            stopped = grpc.server.stop(self.drain_timeout_s) if grpc is not None else None  # refuses new calls
            if not self.httpd.drain(self.drain_timeout_s):
                logger.warning("requests were still running after %g s; stopping anyway", self.drain_timeout_s)
            if stopped is not None:
                stopped.wait(max(0.1, deadline - time.monotonic()))
            for m in list(self.models.values()):  # idle by now, unless a model is stuck
                m.close(max(0.1, deadline - time.monotonic()))

    def shutdown(self) -> None:
        """Stop accepting requests, answer the accepted ones and release the ports."""
        self.ready = False
        self._stop.set()
        if self._started:
            self.httpd.shutdown()
        self._finish()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def __enter__(self) -> "ModelServer":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.shutdown()


def serve(models: Any, host: str = "127.0.0.1", port: int = 8080, **kwargs: Any) -> None:
    """Blocking helper: ``ax.serving.serve("model.axm", port=8080)``."""
    ModelServer(models, host, port, **kwargs).serve_forever()
