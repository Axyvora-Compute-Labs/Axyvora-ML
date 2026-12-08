"""Model serving (``axyvora.serving``).

HTTP (JSON REST and the KServe v2 protocol) and gRPC (KServe v2 / Triton protocol)
inference with micro-batching, model versions, weighted traffic splitting, hot
reload from a model repository, authentication hooks, CORS for browser clients,
Prometheus metrics and structured access logs. Clients: :class:`ModelClient`
(Python), :func:`javascript_client` (browsers, Node, Deno, Bun) and the gRPC
:class:`GrpcClient`.
"""

from ._js_client import javascript_client
from .auth import APIKeyAuth, AuthError, AuthRequest, Principal
from .client import ModelClient, ServerError
from .registry import ModelEndpoint, ModelRepository
from .server import ModelServer, ServedModel, serve

__all__ = ["ModelServer", "ServedModel", "serve", "ModelClient", "ServerError", "javascript_client", "ModelEndpoint",
           "ModelRepository", "APIKeyAuth", "AuthError", "AuthRequest", "Principal", "GrpcServer", "GrpcClient"]


def __getattr__(name: str):  # grpcio is optional: import the gRPC module only when used
    if name in ("GrpcServer", "GrpcClient"):
        from . import grpc_server

        return getattr(grpc_server, name)
    raise AttributeError(name)
