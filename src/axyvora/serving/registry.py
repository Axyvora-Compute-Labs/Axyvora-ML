"""Model versions, traffic splitting and hot reload.

* :class:`ModelEndpoint` — one model name served by one or more loaded
  versions, a default version and an optional weighted traffic split (A/B tests,
  canaries). Requests may pin a version, or carry a routing key (e.g. a user id)
  so that the same key always reaches the same version.
* :class:`ModelRepository` — a directory laid out like Triton / TF-Serving::

      models/
        digits/
          1/model.axm
          2/model.onnx
        ranker/
          3/model.axm
          traffic.json        # optional: {"2": 0.9, "3": 0.1}

  :meth:`ModelRepository.poll` (called periodically by the server) loads new
  versions in the background and swaps them in only once they are ready,
  reloads versions whose file changed, and drains removed versions (in-flight
  requests finish) before closing them — the endpoint never goes down.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import threading
import time
from typing import Any, Callable, Optional, Union

import numpy as np

__all__ = ["ModelEndpoint", "ModelRepository", "VersionInfo", "NotFound", "Unavailable"]

logger = logging.getLogger("axyvora.serving")

MODEL_FILES = ("model.axm", "model.onnx")


class NotFound(KeyError):
    """The model has no such version (HTTP 404)."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


class Unavailable(LookupError):
    """The model cannot answer now: overloaded, unloading or without versions (HTTP 503)."""


class RequestTimeout(Exception):
    """The model did not answer within ``request_timeout_s`` (HTTP 504)."""


def _version_key(v: str) -> tuple:
    return (0, int(v), v) if v.isdecimal() else (1, 0, v)


class VersionInfo:
    __slots__ = ("version", "worker", "source", "mtime", "loaded_at", "inflight", "lock")

    def __init__(self, version: str, worker: Any, source: Optional[str] = None, mtime: float = 0.0) -> None:
        self.version, self.worker, self.source, self.mtime = version, worker, source, mtime
        self.loaded_at = time.time()
        self.inflight = 0
        self.lock = threading.Lock()

    def describe(self) -> dict:
        return {"version": self.version, "state": "READY", "source": self.source,
                "loaded_at": round(self.loaded_at, 3), "inflight": self.inflight}


class ModelEndpoint:
    """All versions of one model name, with routing (see module docstring).

    ``make_worker(version, model)`` builds the batching worker for a loaded model
    (the server passes a factory that creates a :class:`~axyvora.serving.server.ServedModel`).
    """

    def __init__(self, name: str, make_worker: Callable[[str, Any], Any]) -> None:
        self.name = name
        self._make_worker = make_worker
        self._lock = threading.RLock()
        self.versions: dict[str, VersionInfo] = {}
        self.default_version: Optional[str] = None
        self._pinned_default = False
        self.traffic: dict[str, float] = {}
        self._rng = random.Random()

    # -- version management ---------------------------------------------- #
    def add_version(self, version: Union[str, int], model: Any, source: Optional[str] = None, mtime: float = 0.0,
                    make_default: Optional[bool] = None) -> None:
        version = str(version)
        info = VersionInfo(version, self._make_worker(version, model), source, mtime)
        with self._lock:
            old = self.versions.get(version)
            self.versions[version] = info
            if make_default or (make_default is None and not self._pinned_default):
                self.default_version = max(self.versions, key=_version_key)
            if make_default:
                self.default_version, self._pinned_default = version, True
        if old is not None:
            self._drain_and_close(old)
        logger.info("model %s: version %s ready%s", self.name, version, " (replaced)" if old else "")

    def remove_version(self, version: Union[str, int], drain_timeout: float = 30.0) -> None:
        version = str(version)
        with self._lock:
            info = self.versions.pop(version, None)
            if info is None:
                raise NotFound(f"model {self.name!r} has no version {version!r}")
            self.traffic.pop(version, None)
            if self.default_version == version:
                self._pinned_default = False
                self.default_version = max(self.versions, key=_version_key) if self.versions else None
        self._drain_and_close(info, drain_timeout)
        logger.info("model %s: version %s unloaded", self.name, version)

    @staticmethod
    def _drain_and_close(info: VersionInfo, timeout: float = 30.0) -> None:
        deadline = time.monotonic() + timeout
        while info.inflight > 0 and time.monotonic() < deadline:
            time.sleep(0.005)
        info.worker.close()

    def set_default(self, version: Union[str, int]) -> None:
        version = str(version)
        with self._lock:
            if version not in self.versions:
                raise NotFound(f"model {self.name!r} has no version {version!r}")
            self.default_version, self._pinned_default = version, True

    def set_traffic(self, weights: Optional[dict]) -> None:
        """Split un-pinned requests between versions, e.g. ``{"1": 0.9, "2": 0.1}`` (``None``/``{}`` = default)."""
        if weights is not None and not isinstance(weights, dict):
            raise ValueError(f'traffic must map versions to weights, e.g. {{"1": 0.9, "2": 0.1}}; got {weights!r}')
        weights = {str(k): float(v) for k, v in (weights or {}).items()}
        if any(not 0 <= v < math.inf for v in weights.values()):
            raise ValueError("traffic weights must be finite and >= 0")
        if weights and sum(weights.values()) <= 0:
            raise ValueError("traffic weights must not all be zero")
        with self._lock:
            unknown = [v for v in weights if v not in self.versions]
            if unknown:
                raise KeyError(f"model {self.name!r} has no versions {unknown}")
            self.traffic = {k: v for k, v in weights.items() if v > 0}

    # -- routing ------------------------------------------------------------ #
    def choose(self, version: Optional[str] = None, routing_key: Optional[str] = None) -> VersionInfo:
        with self._lock:
            if not self.versions:
                raise Unavailable(f"model {self.name!r} has no loaded versions")
            if version is not None:
                info = self.versions.get(str(version))
                if info is None:
                    raise NotFound(f"model {self.name!r} has no version {version!r}")
                return info
            if self.traffic:
                items = sorted(self.traffic.items(), key=lambda kv: _version_key(kv[0]))
                total = sum(w for _, w in items)
                if routing_key is not None:  # sticky: same key -> same version
                    digest = hashlib.sha256(f"{self.name}:{routing_key}".encode()).digest()
                    u = int.from_bytes(digest[:8], "big") / 2.0 ** 64 * total
                else:
                    u = self._rng.random() * total
                acc = 0.0
                for v, w in items:
                    acc += w
                    if u < acc:
                        return self.versions[v]
                return self.versions[items[-1][0]]
            return self.versions[self.default_version]  # type: ignore[index]

    def predict(self, feed: dict[str, np.ndarray], version: Optional[str] = None,
                routing_key: Optional[str] = None) -> tuple[dict[str, np.ndarray], str]:
        with self._lock:  # counted before it can be unloaded: unloading waits for requests in flight
            info = self.choose(version, routing_key)
            with info.lock:
                info.inflight += 1
        try:
            return info.worker.predict(feed), info.version
        finally:
            with info.lock:
                info.inflight -= 1

    # -- compatibility with the single-version API ------------------------ #
    def _default_worker(self) -> Any:
        with self._lock:
            return self.choose(self.default_version).worker

    @property
    def input_names(self) -> list[str]:
        return self._default_worker().input_names

    @property
    def signature(self) -> dict:
        with self._lock:
            sig = dict(self._default_worker().signature) if self.versions else {"inputs": [], "outputs": []}
            sig.update({"versions": [self.versions[v].describe() for v in sorted(self.versions, key=_version_key)],
                        "default_version": self.default_version, "traffic": dict(self.traffic)})
            return sig

    @property
    def ready(self) -> bool:
        return bool(self.versions)

    def close(self, timeout: float = 30.0) -> None:
        with self._lock:
            infos = list(self.versions.values())
            self.versions.clear()
        for info in infos:
            info.worker.close(timeout)


class ModelRepository:
    """Watch a model directory and keep a server's endpoints in sync with it."""

    def __init__(self, root: str, loader: Optional[Callable[[str], Any]] = None) -> None:
        self.root = os.path.abspath(root)
        if not os.path.isdir(self.root):
            raise FileNotFoundError(f"model repository {self.root} does not exist")
        if loader is None:
            from ..deploy import load_model

            loader = load_model
        self.loader = loader
        self.reloads = 0
        self.failures: dict[str, str] = {}
        self._traffic_applied: dict[str, float] = {}
        self._traffic_errors: dict[str, str] = {}
        self._failed_stat: dict[str, tuple] = {}  # files that did not load, retried when they change
        self._lock = threading.Lock()

    def scan(self) -> dict[str, dict[str, tuple[str, float]]]:
        """``{model: {version: (path, mtime)}}`` currently on disk."""
        found: dict[str, dict[str, tuple[str, float]]] = {}
        for name in sorted(os.listdir(self.root)):
            mdir = os.path.join(self.root, name)
            if not os.path.isdir(mdir) or name.startswith("."):
                continue
            for ver in os.listdir(mdir):
                vdir = os.path.join(mdir, ver)
                if not os.path.isdir(vdir) or ver.startswith("."):
                    continue
                for fname in MODEL_FILES:
                    path = os.path.join(vdir, fname)
                    if os.path.isfile(path):
                        found.setdefault(name, {})[ver] = (path, os.path.getmtime(path))
                        break
        return found

    def traffic_for(self, name: str) -> Optional[dict]:
        path = os.path.join(self.root, name, "traffic.json")
        if not os.path.isfile(path):
            return None
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def _apply_traffic(self, name: str, ep: ModelEndpoint) -> None:
        """Apply ``traffic.json`` only when it changed, so splits set through the API are not overwritten."""
        path = os.path.join(self.root, name, "traffic.json")
        if not os.path.isfile(path):
            self._traffic_applied.pop(name, None)
            return
        mtime = os.path.getmtime(path)
        if self._traffic_applied.get(name) == mtime:
            return
        try:
            ep.set_traffic(self.traffic_for(name))
            self._traffic_applied[name] = mtime
            self._traffic_errors.pop(name, None)
        except (KeyError, ValueError, TypeError, OSError, RecursionError) as e:  # may name a version still to come
            if self._traffic_errors.get(name) != str(e):  # polled again and again: log it once
                self._traffic_errors[name] = str(e)
                logger.error("model %s: invalid traffic.json ignored: %s", name, e)

    def poll(self, endpoints: dict[str, ModelEndpoint], make_endpoint: Callable[[str], ModelEndpoint],
             retry_failed: bool = True) -> dict:
        """Synchronise ``endpoints`` with the directory; returns ``{"loaded": [...], "unloaded": [...], ...}``.

        ``retry_failed=False`` skips files that did not load before and have not changed since."""
        report: dict[str, list] = {"loaded": [], "reloaded": [], "unloaded": [], "failed": []}
        with self._lock:
            disk = self.scan()
            for name, versions in disk.items():
                ep = endpoints.get(name)
                for ver, (path, mtime) in sorted(versions.items(), key=lambda kv: _version_key(kv[0])):
                    current = ep.versions.get(ver) if ep is not None else None
                    if current is not None and current.mtime == mtime and current.source == path:
                        continue
                    key = f"{name}/{ver}"
                    try:
                        st = os.stat(path)
                        stat = (st.st_mtime_ns, st.st_ctime_ns, st.st_size)
                        if not retry_failed and key in self.failures and self._failed_stat.get(key) == stat:
                            report["failed"].append(key)
                            continue
                        self._failed_stat[key] = stat
                        model = self.loader(path)  # loaded off the request path; the old version keeps serving
                    except Exception as e:  # noqa: BLE001 - a broken file must not take the endpoint down
                        self.failures[f"{name}/{ver}"] = str(e)
                        report["failed"].append(f"{name}/{ver}")
                        logger.error("model %s version %s failed to load from %s: %s", name, ver, path, e)
                        continue
                    fresh = make_endpoint(name) if ep is None else ep
                    fresh.add_version(ver, model, source=path, mtime=mtime)
                    if ep is None:  # visible to requests only once it can answer them
                        ep = endpoints[name] = fresh
                    self.failures.pop(f"{name}/{ver}", None)
                    report["reloaded" if current is not None else "loaded"].append(f"{name}/{ver}")
                    if current is not None:
                        self.reloads += 1
                if ep is not None:
                    self._apply_traffic(name, ep)
            for name, ep in list(endpoints.items()):
                on_disk = disk.get(name, {})
                for ver in list(ep.versions):
                    info = ep.versions[ver]
                    if info.source is not None and info.source.startswith(self.root + os.sep) and ver not in on_disk:
                        ep.remove_version(ver)
                        report["unloaded"].append(f"{name}/{ver}")
                if not ep.versions and name not in disk:
                    endpoints.pop(name).close()
        return report
