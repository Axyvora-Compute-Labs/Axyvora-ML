"""Authentication hooks for the HTTP and gRPC servers.

An *authenticator* is any callable ``auth(request: AuthRequest) -> Principal``
that raises :class:`AuthError` to reject a request. Every request is checked,
except the unauthenticated probes listed in ``public_paths`` (health/readiness
and metrics by default). The returned :class:`Principal` carries roles; the
server requires ``"predict"`` for inference and metadata and ``"admin"`` for
management endpoints (traffic changes, reloads).

:class:`APIKeyAuth` is a ready-made authenticator for static API keys sent as
``Authorization: Bearer <key>`` or ``X-API-Key: <key>`` (HTTP) or the
``authorization`` / ``x-api-key`` metadata keys (gRPC). Keys are compared in
constant time and only their SHA-256 digests are kept in memory.
"""

from __future__ import annotations

import hashlib
import hmac
from typing import Callable, Iterable, Mapping, Optional, Union

__all__ = ["AuthError", "AuthRequest", "Principal", "APIKeyAuth", "Authenticator", "ROLES"]

ROLES = ("predict", "admin")


class AuthError(Exception):
    """Reject a request. ``status`` is 401 (unauthenticated) or 403 (not allowed)."""

    def __init__(self, message: str = "unauthorized", status: int = 401) -> None:
        super().__init__(message)
        self.status = status


class AuthRequest:
    """What an authenticator sees: transport, path/method, lower-cased headers, client address."""

    __slots__ = ("transport", "method", "path", "headers", "client")

    def __init__(self, transport: str, method: str, path: str, headers: Mapping[str, str], client: str = "") -> None:
        self.transport, self.method, self.path, self.client = transport, method, path, client
        self.headers = {k.lower(): v for k, v in headers.items()}

    def credential(self) -> Optional[str]:
        auth = self.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        return self.headers.get("x-api-key")


class Principal:
    __slots__ = ("name", "roles")

    def __init__(self, name: str, roles: Iterable[str] = ROLES) -> None:
        self.name, self.roles = name, frozenset(roles)

    def require(self, role: str) -> None:
        if role not in self.roles:
            raise AuthError(f"{self.name!r} lacks the {role!r} role", status=403)

    def __repr__(self) -> str:
        return f"Principal({self.name!r}, roles={sorted(self.roles)})"


ANONYMOUS = Principal("anonymous")
Authenticator = Callable[[AuthRequest], Principal]


class APIKeyAuth:
    """Static API keys: ``APIKeyAuth({"key-1": ["predict"], "ops-key": ["predict", "admin"]})``.

    A plain list of keys grants the ``predict`` role only. Names default to
    ``key-<n>`` (used in access logs instead of the secret).
    """

    def __init__(self, keys: Union[Mapping[str, Iterable[str]], Iterable[str]],
                 names: Optional[Mapping[str, str]] = None) -> None:
        if not isinstance(keys, Mapping):
            keys = {k: ("predict",) for k in keys}
        if not keys:
            raise ValueError("APIKeyAuth needs at least one key")
        self._entries = []
        for i, (key, roles) in enumerate(keys.items()):
            if not key or len(key) < 8:
                raise ValueError("API keys must be at least 8 characters long")
            unknown = set(roles) - set(ROLES)
            if unknown:
                raise ValueError(f"unknown roles {sorted(unknown)}; valid roles: {ROLES}")
            name = (names or {}).get(key, f"key-{i + 1}")
            self._entries.append((hashlib.sha256(key.encode()).digest(), Principal(name, roles)))

    def __call__(self, request: AuthRequest) -> Principal:
        cred = request.credential()
        if not cred:
            raise AuthError("missing credentials (send 'Authorization: Bearer <key>' or 'X-API-Key')")
        digest = hashlib.sha256(cred.encode()).digest()
        found = None
        for d, principal in self._entries:  # constant time per key; no early exit on match
            if hmac.compare_digest(d, digest):
                found = principal
        if found is None:
            raise AuthError("invalid API key")
        return found
