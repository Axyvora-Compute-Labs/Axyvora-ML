"""gRPC inference server (KServe v2 / Triton protocol).

Requires the optional ``grpcio`` package (``pip install "axyvora-ml[grpc]"``).
Requests share the HTTP server's endpoints, micro-batching, version routing,
authentication and metrics::

    server = ModelServer({"digits": "digits.axm"}, port=8080, grpc_port=8081)

Clients: ``tritonclient.grpc.InferenceServerClient("localhost:8081")``, any
KServe v2 client, or :class:`GrpcClient` below (no generated code needed).
"""

from __future__ import annotations

import logging
import time
import uuid
from concurrent import futures
from typing import Any, Optional

import numpy as np

from .._version import __version__
from ..onnx._proto import decode, encode
from ._http import format_host
from .auth import AuthError, AuthRequest
from .kserve import (
    DTYPE_TO_V2,
    SERVICE,
    V2_TO_DTYPE,
    ProtocolError,
    decode_infer_request,
    encode_infer_response,
    tensor_metadata,
)
from .registry import NotFound, RequestTimeout, Unavailable

__all__ = ["GrpcServer", "GrpcClient"]

logger = logging.getLogger("axyvora.serving")


def _require_grpc() -> Any:
    try:
        import grpc  # type: ignore
    except ImportError as e:  # pragma: no cover - exercised without grpcio
        raise ImportError("gRPC serving needs grpcio: pip install 'axyvora-ml[grpc]'") from e
    return grpc


class GrpcServer:
    """Serves ``app`` (a :class:`~axyvora.serving.ModelServer`) on ``host:port``."""

    def __init__(self, app: Any, host: str = "127.0.0.1", port: int = 8081, max_workers: int = 16,
                 max_message_mb: int = 64) -> None:
        grpc = _require_grpc()
        self.app = app
        self._grpc = grpc
        opts = [("grpc.max_receive_message_length", max_message_mb << 20),
                ("grpc.max_send_message_length", max_message_mb << 20)]
        # Calls beyond the workers wait; past the limit clients get RESOURCE_EXHAUSTED instead of an endless queue.
        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers), options=opts,
                                  maximum_concurrent_rpcs=max_workers + getattr(app, "max_queue", 1024))
        handlers = {
            "ServerLive": self._unary(self._live, "kserve.Empty"),
            "ServerReady": self._unary(self._ready, "kserve.Empty"),
            "ModelReady": self._unary(self._model_ready, "kserve.ModelRef"),
            "ServerMetadata": self._unary(self._server_metadata, "kserve.Empty"),
            "ModelMetadata": self._unary(self._model_metadata, "kserve.ModelRef"),
            "ModelInfer": self._unary(self._infer, "kserve.ModelInferRequest"),
        }
        self.server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(SERVICE, handlers),))
        host = format_host(host)
        try:
            self.port = self.server.add_insecure_port(f"{host}:{port}")
        except RuntimeError:  # what current grpcio raises
            self.port = 0
        if self.port == 0:
            raise OSError(f"could not bind gRPC server to {host}:{port}")
        self.address = f"{host}:{self.port}"

    def _unary(self, fn: Any, request_type: str) -> Any:
        grpc = self._grpc

        def handler(raw: bytes, context: Any) -> bytes:
            method = fn.__name__.lstrip("_")
            try:
                req = decode(request_type, raw)
                if method not in ("live", "ready"):
                    self._authenticate(context, method)
                resp_type, resp = fn(req, context)
                return encode(resp_type, {k: v for k, v in resp.items() if v is not None})
            except AuthError as e:
                context.abort(grpc.StatusCode.UNAUTHENTICATED if e.status == 401 else grpc.StatusCode.PERMISSION_DENIED,
                              str(e))
            except NotFound as e:
                context.abort(grpc.StatusCode.NOT_FOUND, str(e))
            except Unavailable as e:
                context.abort(grpc.StatusCode.UNAVAILABLE, str(e))
            except RequestTimeout as e:
                context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, str(e))
            except (ProtocolError, ValueError, TypeError, LookupError) as e:  # e.g. an id outside the vocabulary
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
            except Exception:  # noqa: BLE001 - never leak internals
                logger.exception("gRPC %s failed", method)
                context.abort(grpc.StatusCode.INTERNAL, "internal server error")

        return grpc.unary_unary_rpc_method_handler(handler, request_deserializer=None, response_serializer=None)

    def _authenticate(self, context: Any, method: str) -> None:
        if self.app.auth is None:
            return
        headers = {k: v for k, v in (context.invocation_metadata() or ())}
        principal = self.app.auth(AuthRequest("grpc", "POST", f"/{SERVICE}/{method}", headers, context.peer()))
        principal.require("predict")

    # -- handlers --------------------------------------------------------- #
    def _live(self, req: dict, ctx: Any) -> tuple:
        return "kserve.LiveResponse", {"live": 1}

    def _ready(self, req: dict, ctx: Any) -> tuple:
        return "kserve.ReadyResponse", {"ready": int(self.app.is_ready())}

    def _model_ready(self, req: dict, ctx: Any) -> tuple:
        ep = self.app.models.get(req.get("name", ""))
        ok = ep is not None and (not req.get("version") or req["version"] in ep.versions) and ep.ready
        return "kserve.ReadyResponse", {"ready": int(bool(ok))}

    def _server_metadata(self, req: dict, ctx: Any) -> tuple:
        return "kserve.ServerMetadataResponse", {"name": "axyvora", "version": __version__,
                                                 "extensions": ["model_repository"] if self.app.repository else []}

    def _model_metadata(self, req: dict, ctx: Any) -> tuple:
        name = req.get("name", "")
        ep = self.app.models.get(name)
        if ep is None:
            raise NotFound(f"model {name!r} not found")
        sig = ep.signature
        return "kserve.ModelMetadataResponse", {
            "name": name, "versions": [v["version"] for v in sig["versions"]], "platform": "axyvora",
            "inputs": [tensor_metadata(s) for s in sig.get("inputs", []) if "dtype" in s],
            "outputs": [tensor_metadata(s) for s in sig.get("outputs", []) if "dtype" in s],
        }

    def _infer(self, req: dict, ctx: Any) -> tuple:
        name = req.get("model_name", "")
        ep = self.app.models.get(name)
        if ep is None:
            raise NotFound(f"model {name!r} not found")
        t0 = time.perf_counter()
        feed, wanted = decode_infer_request(req)
        version = req.get("model_version") or None
        key = dict(ctx.invocation_metadata() or ()).get("x-routing-key")
        try:
            out, used = ep.predict(feed, version=version, routing_key=key)
        except Exception as e:
            code = (404 if isinstance(e, NotFound) else 503 if isinstance(e, Unavailable) else
                    504 if isinstance(e, RequestTimeout) else
                    400 if isinstance(e, (ValueError, TypeError, LookupError)) else 500)
            self.app.metrics.record(name, code, time.perf_counter() - t0, version if version in ep.versions else "-")
            raise
        self.app.metrics.record(name, 200, time.perf_counter() - t0, used)
        self.app.observe(name, feed, out)
        rid = req.get("id") or uuid.uuid4().hex[:16]
        return "kserve.ModelInferResponse", encode_infer_response(name, used, rid, out, wanted)

    # -- lifecycle -------------------------------------------------------- #
    def start(self) -> "GrpcServer":
        self.server.start()
        logger.info("gRPC (KServe v2) listening on %s", self.address)
        return self

    def stop(self, grace: float = 2.0) -> None:
        self.server.stop(grace).wait(grace + 1)


class GrpcClient:
    """Minimal KServe v2 gRPC client built on Axyvora's protobuf codec.

    ``GrpcClient("localhost:8081", api_key=...).infer("digits", {"input": x})`` -> ``{name: array}``.
    """

    def __init__(self, address: str, api_key: Optional[str] = None, timeout: float = 30.0) -> None:
        grpc = _require_grpc()
        self.channel = grpc.insecure_channel(address)
        self.timeout = timeout
        self.metadata = [("authorization", f"Bearer {api_key}")] if api_key else None

    def _call(self, method: str, req_type: str, req: dict, resp_type: str, metadata: Optional[list] = None) -> dict:
        fn = self.channel.unary_unary(f"/{SERVICE}/{method}")
        md = (self.metadata or []) + (metadata or [])
        raw = fn(encode(req_type, req), timeout=self.timeout, metadata=md or None)
        return decode(resp_type, raw)

    def is_server_live(self) -> bool:
        return bool(self._call("ServerLive", "kserve.Empty", {}, "kserve.LiveResponse").get("live"))

    def is_model_ready(self, name: str, version: str = "") -> bool:
        return bool(self._call("ModelReady", "kserve.ModelRef", {"name": name, "version": version or None},
                               "kserve.ReadyResponse").get("ready"))

    def model_metadata(self, name: str) -> dict:
        return self._call("ModelMetadata", "kserve.ModelRef", {"name": name}, "kserve.ModelMetadataResponse")

    def infer(self, model: str, inputs: dict, version: str = "", routing_key: Optional[str] = None,
              return_version: bool = False) -> Any:
        tensors, raw = [], []
        for name, value in inputs.items():
            arr = np.ascontiguousarray(np.asarray(value))
            tensors.append({"name": name, "datatype": DTYPE_TO_V2[arr.dtype], "shape": list(arr.shape)})
            raw.append(arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes())
        req = {"model_name": model, "model_version": version or None, "inputs": tensors, "raw_input_contents": raw}
        md = [("x-routing-key", routing_key)] if routing_key else None
        resp = self._call("ModelInfer", "kserve.ModelInferRequest", req, "kserve.ModelInferResponse", md)
        out = {}
        for t, data in zip(resp["outputs"], resp["raw_output_contents"]):
            dt = V2_TO_DTYPE[t["datatype"]]
            out[t["name"]] = np.frombuffer(data, dtype=dt.newbyteorder("<")).astype(dt).reshape(t["shape"])
        return (out, resp.get("model_version")) if return_version else out

    def close(self) -> None:
        self.channel.close()
