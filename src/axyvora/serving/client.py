"""Minimal Python client for :class:`~axyvora.serving.ModelServer`."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

import numpy as np

__all__ = ["ModelClient", "ServerError"]


def _seg(name: Any) -> str:
    """A model or version name as one URL path segment."""
    return urllib.parse.quote(str(name), safe="")


class ServerError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


class ModelClient:
    """``ModelClient("http://localhost:8080").predict("digits", x)`` -> dict of arrays."""

    def __init__(self, base_url: str, timeout: float = 30.0, api_key: Optional[str] = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.api_key = api_key
        self.last_model_version: Optional[str] = None

    def _request(self, method: str, path: str, payload: Optional[dict] = None,
                 headers: Optional[dict] = None) -> Any:
        data = None if payload is None else json.dumps(payload).encode()
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.base_url + path, data=data, method=method, headers=hdrs)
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
        """Signature of a model (``"name"``) or of one version (``"name/versions/2"``)."""
        return self._request("GET", "/v1/models/" + urllib.parse.quote(model))

    def predict(self, model: str, inputs: Any, version: Optional[str] = None,
                routing_key: Optional[str] = None) -> dict[str, np.ndarray]:
        """``inputs``: an array (single-input models) or ``{name: array}``.

        ``version`` pins a model version; ``routing_key`` makes traffic-split routing sticky.
        The version that answered is stored in :attr:`last_model_version`."""
        if isinstance(inputs, dict):
            payload = {k: np.asarray(v).tolist() for k, v in inputs.items()}
        else:
            payload = np.asarray(inputs).tolist()
        path = f"/v1/models/{_seg(model)}" + (f"/versions/{_seg(version)}" if version else "") + ":predict"
        res = self._request("POST", path, {"inputs": payload},
                            {"X-Routing-Key": routing_key} if routing_key else None)
        self.last_model_version = res.get("model_version")
        return {k: np.asarray(v) for k, v in res["outputs"].items()}

    def set_traffic(self, model: str, weights: dict) -> dict:
        """Admin: split traffic between versions, e.g. ``{"1": 0.9, "2": 0.1}``."""
        return self._request("PUT", f"/v1/models/{_seg(model)}/traffic", {str(k): v for k, v in weights.items()})

    def set_default_version(self, model: str, version: str) -> dict:
        return self._request("PUT", f"/v1/models/{_seg(model)}/default", {"version": str(version)})

    def unload_version(self, model: str, version: str) -> dict:
        return self._request("DELETE", f"/v1/models/{_seg(model)}/versions/{_seg(version)}")

    def reload(self) -> dict:
        """Admin: re-scan the server's model repository."""
        return self._request("POST", "/v1/repository:reload", {})

    def metrics(self) -> str:
        return self._request("GET", "/metrics")
