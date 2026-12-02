"""Minimal Python client for :class:`~axyvora.serving.ModelServer`."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Optional

import numpy as np

__all__ = ["ModelClient", "ServerError"]


class ServerError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


class ModelClient:
    """``ModelClient("http://localhost:8080").predict("digits", x)`` -> dict of arrays."""

    def __init__(self, base_url: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, payload: Optional[dict] = None) -> Any:
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(self.base_url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310 - user-provided URL
                body = resp.read()
                ctype = resp.headers.get("Content-Type", "")
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read()).get("error", {}).get("message", e.reason)
            except Exception:  # noqa: BLE001
                msg = str(e.reason)
            raise ServerError(e.code, msg) from None
        return json.loads(body) if ctype.startswith("application/json") else body.decode()

    def health(self) -> bool:
        return self._request("GET", "/healthz").get("status") == "ok"

    def models(self) -> list:
        return self._request("GET", "/v1/models")["models"]

    def metadata(self, model: str) -> dict:
        return self._request("GET", f"/v1/models/{model}")

    def predict(self, model: str, inputs: Any) -> dict[str, np.ndarray]:
        """``inputs``: an array (single-input models) or ``{name: array}``."""
        if isinstance(inputs, dict):
            payload = {k: np.asarray(v).tolist() for k, v in inputs.items()}
        else:
            payload = np.asarray(inputs).tolist()
        res = self._request("POST", f"/v1/models/{model}:predict", {"inputs": payload})
        return {k: np.asarray(v) for k, v in res["outputs"].items()}

    def metrics(self) -> str:
        return self._request("GET", "/metrics")
