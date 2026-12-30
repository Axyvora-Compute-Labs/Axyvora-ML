"""Model registry: versioned model artifacts with metadata, stages and an audit history.

Layout — the same as a serving model repository, so ``axyvora serve --repository``
can serve the registry directly (with hot reload when versions are added)::

    registry/
      <name>/
        history.jsonl          every registration / stage change / deletion
        <version>/
          model.axm | model.onnx
          meta.json            metrics, params, run id, stage, sha256, size, description, tags

Example::

    reg = ModelRegistry("registry")
    v = reg.register("digits", model, example_inputs=x[:1], metrics={"accuracy": 0.97}, run_id=run.run_id)
    reg.transition("digits", v, "production")      # archives the previous production version
    session = reg.load("digits", stage="production")
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import shutil
import threading
import uuid
from typing import Any, Optional

from .experiment import _jsonable, _read_jsonl

__all__ = ["ModelRegistry", "STAGES"]

STAGES = ("none", "staging", "production", "archived")


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelRegistry:
    def __init__(self, root: str = "registry") -> None:
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)
        self._lock = threading.Lock()

    # -- helpers ---------------------------------------------------------- #
    def _mdir(self, name: str) -> str:
        if not name or name.startswith(".") or os.sep in name or "/" in name:
            raise ValueError(f"invalid model name {name!r}")
        return os.path.join(self.root, name)

    def _meta_path(self, name: str, version: int) -> str:
        return os.path.join(self._mdir(name), str(int(version)), "meta.json")

    def _read_meta(self, name: str, version: int) -> dict:
        path = self._meta_path(name, version)
        if not os.path.exists(path):
            raise KeyError(f"model {name!r} has no version {version}")
        with open(path, encoding="utf-8") as f:
            try:
                return json.load(f)
            except ValueError as e:
                raise RuntimeError(f"{path} is damaged ({e}): restore it, or remove that version's folder") from e

    def _write_meta(self, name: str, version: int, meta: dict) -> None:
        path = self._meta_path(name, version)
        tmp = f"{path}.{uuid.uuid4().hex}.part"  # its own name: another process may write the same file
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        os.replace(tmp, path)

    def _log(self, name: str, event: dict) -> None:
        with open(os.path.join(self._mdir(name), "history.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": _now(), **event}) + "\n")

    # -- queries ---------------------------------------------------------- #
    def list_models(self) -> list[str]:
        return sorted(d for d in os.listdir(self.root)
                      if not d.startswith(".") and os.path.isdir(os.path.join(self.root, d)))

    def list_versions(self, name: str) -> list[dict]:
        mdir = self._mdir(name)
        if not os.path.isdir(mdir):
            raise KeyError(f"model {name!r} is not registered")
        out = []
        for d in os.listdir(mdir):
            if d.isdigit() and os.path.exists(os.path.join(mdir, d, "meta.json")):
                out.append(self._read_meta(name, int(d)))
        return sorted(out, key=lambda m: m["version"])

    def get(self, name: str, version: Optional[int] = None, stage: Optional[str] = None) -> dict:
        """Metadata of a version (``version``), the newest version in ``stage``, or the latest version."""
        if version is not None:
            return self._read_meta(name, version)
        versions = self.list_versions(name)
        if stage is not None:
            if stage not in STAGES:
                raise ValueError(f"stage must be one of {STAGES}")
            versions = [v for v in versions if v["stage"] == stage]
            if not versions:
                raise KeyError(f"model {name!r} has no version in stage {stage!r}")
        if not versions:
            raise KeyError(f"model {name!r} has no versions")
        return versions[-1]

    def model_path(self, name: str, version: Optional[int] = None, stage: Optional[str] = None) -> str:
        meta = self.get(name, version, stage)
        return os.path.join(self._mdir(name), str(meta["version"]), meta["artifact"])

    def load(self, name: str, version: Optional[int] = None, stage: Optional[str] = None,
             verify: bool = True, **load_kw: Any) -> Any:
        """An :class:`~axyvora.deploy.InferenceSession` for the chosen version (checksum-verified)."""
        from ..deploy import load_model

        meta = self.get(name, version, stage)
        path = os.path.join(self._mdir(name), str(meta["version"]), meta["artifact"])
        if verify and _sha256(path) != meta["sha256"]:
            raise RuntimeError(f"{path} does not match its registered SHA-256 (corrupted or modified)")
        return load_model(path, **load_kw)

    def history(self, name: str) -> list[dict]:
        return _read_jsonl(os.path.join(self._mdir(name), "history.jsonl"))

    # -- mutations -------------------------------------------------------- #
    def register(self, name: str, model: Any, example_inputs: Any = None, metrics: Optional[dict] = None,
                 params: Optional[dict] = None, run_id: Optional[str] = None, description: str = "",
                 tags: Optional[dict] = None, stage: str = "none", **export_kw: Any) -> int:
        """Store a new version; returns its number (1, 2, ...).

        ``model``: a path to an ``.axm`` / ``.onnx`` file (copied), an
        :class:`~axyvora.deploy.ExportedProgram`, or a Module / function exported
        with ``example_inputs`` (``export_kw`` such as ``dynamic_batch`` are forwarded).
        """
        from ..deploy import ExportedProgram, export

        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}")
        mdir = self._mdir(name)
        os.makedirs(mdir, exist_ok=True)
        # A plain mkdir, not tempfile.mkdtemp: this folder becomes the version, and mkdtemp's owner-only mode would
        # keep every other account (a model server) from reading it.
        staging = os.path.join(mdir, ".incoming-" + uuid.uuid4().hex)
        os.mkdir(staging)
        try:
            if isinstance(model, (str, os.PathLike)):
                src = os.fspath(model)
                ext = os.path.splitext(src)[1].lower()
                if ext not in (".axm", ".onnx"):
                    raise ValueError("model files must be .axm or .onnx")
                artifact = "model" + ext
                shutil.copyfile(src, os.path.join(staging, artifact))
            elif isinstance(model, ExportedProgram):
                artifact = "model.axm"
                model.save(os.path.join(staging, artifact))
            else:
                if example_inputs is None:
                    raise ValueError("example_inputs are required to register a Module or function")
                artifact = "model.axm"
                export_kw.setdefault("dynamic_batch", True)
                export(model, example_inputs, os.path.join(staging, artifact), **export_kw)
            path = os.path.join(staging, artifact)
            with self._lock:
                meta = {"name": name, "version": 0, "artifact": artifact, "stage": stage,
                        "created": _now(), "sha256": _sha256(path), "size_bytes": os.path.getsize(path),
                        "metrics": {k: float(v) for k, v in (metrics or {}).items()},
                        "params": {k: _jsonable(v) for k, v in (params or {}).items()}, "run_id": run_id,
                        "description": description, "tags": {k: _jsonable(v) for k, v in (tags or {}).items()}}
                while True:
                    existing = [int(d) for d in os.listdir(mdir) if d.isdigit()]
                    meta["version"] = version = max(existing, default=0) + 1
                    with open(os.path.join(staging, "meta.json"), "w", encoding="utf-8") as f:
                        json.dump(meta, f, indent=2)
                    final = os.path.join(mdir, str(version))
                    try:
                        os.rename(staging, final)  # atomic publish of the whole version
                        break
                    except OSError:
                        if not os.path.isdir(final):
                            raise
                        # another process published this number since the listing: take the next one
                self._log(name, {"event": "registered", "version": version, "run_id": run_id,
                                 "metrics": meta["metrics"]})
            if stage != "none":
                self.transition(name, version, stage)
            return version
        finally:
            if os.path.isdir(staging):
                shutil.rmtree(staging, ignore_errors=True)

    def transition(self, name: str, version: int, stage: str, archive_existing: bool = True) -> dict:
        """Move a version to ``stage``; with ``archive_existing`` other production/staging holders are archived."""
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}")
        with self._lock:
            meta = self._read_meta(name, version)
            old = meta["stage"]
            if archive_existing and stage in ("production", "staging"):
                for other in self.list_versions(name):
                    if other["version"] != version and other["stage"] == stage:
                        other["stage"] = "archived"
                        self._write_meta(name, other["version"], other)
                        self._log(name, {"event": "stage", "version": other["version"], "from": stage,
                                         "to": "archived", "reason": f"version {version} promoted"})
            meta["stage"] = stage
            self._write_meta(name, version, meta)
            self._log(name, {"event": "stage", "version": version, "from": old, "to": stage})
            return meta

    def update_metadata(self, name: str, version: int, metrics: Optional[dict] = None,
                        description: Optional[str] = None, tags: Optional[dict] = None) -> dict:
        with self._lock:
            meta = self._read_meta(name, version)
            if metrics:
                meta["metrics"].update({k: float(v) for k, v in metrics.items()})
            if description is not None:
                meta["description"] = description
            if tags:
                meta["tags"].update(tags)
            self._write_meta(name, version, meta)
            self._log(name, {"event": "updated", "version": version})
            return meta

    def delete_version(self, name: str, version: int) -> None:
        with self._lock:
            meta = self._read_meta(name, version)
            if meta["stage"] == "production":
                raise RuntimeError("refusing to delete a production version; transition it first")
            shutil.rmtree(os.path.join(self._mdir(name), str(int(version))))
            self._log(name, {"event": "deleted", "version": int(version)})

    def best_version(self, name: str, metric: str, mode: str = "max") -> dict:
        """The version with the highest (``"max"``) or lowest (``"min"``) ``metric``; NaN values do not count."""
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        versions = [v for v in self.list_versions(name) if not math.isnan(v["metrics"].get(metric, math.nan))]
        if not versions:
            raise KeyError(f"no version of {name!r} has a value for metric {metric!r}")
        return (max if mode == "max" else min)(versions, key=lambda v: v["metrics"][metric])

    def export_serving_repository(self, target: str, stages: tuple = ("production",)) -> str:
        """Mirror the versions in ``stages`` into a directory for ``ModelServer(repository=target)``."""
        os.makedirs(target, exist_ok=True)
        for name in self.list_models():
            for meta in self.list_versions(name):
                dest = os.path.join(target, name, str(meta["version"]))
                if meta["stage"] in stages:
                    os.makedirs(dest, exist_ok=True)
                    tmp = os.path.join(dest, meta["artifact"] + ".part")
                    shutil.copyfile(os.path.join(self._mdir(name), str(meta["version"]), meta["artifact"]), tmp)
                    os.replace(tmp, os.path.join(dest, meta["artifact"]))
                elif os.path.isdir(dest):
                    shutil.rmtree(dest)
        return target
